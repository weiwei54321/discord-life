"""關係數值（角色 × 使用者）（module B）。

每日上限做法：用 kv 表（CONTRACT 既有）存 `relcap:<char>:<user>` =
{"date","aff","aff_neg","trust","trust_neg","fam","fam_neg"}，記錄當天（角色時區）已累積的正向、負向實際變化量
（乘過邊際遞減之後的量），各自超過上限的部分截掉；日期變了就重置。不需額外資料表。

像人一點的地方：
- 熟悉度、信任、好感的成長都看互動深度（訊息長度、有沒有在講自己的事、是不是來回聊了好幾輪），
  「嗯」「哈哈」這種短句幾乎不加，認真聊、互相分享才加得多（好感的負向變化不打折）。
- 久未聯絡（超過 DECAY_AFTER_DAYS 天）好感/熟悉每天微幅下降，但不低於歷史最高值的 DECAY_FLOOR_RATIO；
  信任降得更慢，底線也更高（歷史最高的 DECAY_FLOOR_BY_KEY["trust"]）；
  歷史最高與「已經衰減到哪天」存在 kv `relpeak:<char>:<user>`。
- 關係階段有遲滯：升階用原本門檻，降階要掉到門檻的 STAGE_DOWN_RATIO 以下才降，免得在門檻邊來回跳。
- 和好後信任暫時打折（`trust_dip`），存在 kv `trustdip:<char>:<user>`，隨時間線性恢復。
dm_channel_id 不在 Relationship dataclass，users_with_dm 回傳的物件會動態附上 `.dm_channel_id`。
同理，get/on_interaction/update_longing 回傳的物件會動態附上 `.trust_dip`（當下剩多少信任折扣），
讓同步的 describe() 不必再查資料庫也能用打折後的信任。

一年後還像人（長期曲線）：
- 邊際遞減：正向變化先乘 (1 − 值/100)^GROW_K（越高越難加），再用乘完的實際量扣每日上限；
  每天認真聊大約半年到九個月才接近 90，而且永遠不會真的「滿」。
- 淺互動有天花板：「嗯」「哈哈」、貼圖這種低深度訊息，熟悉度最多推到 LOW_CEIL["fam"] 左右，
  好感、信任也各有上限，所以只回短句的人不會變成很親近。
- 自然起伏：一陣子（DRIFT_GRACE_DAYS）沒有深聊，好感每天微降（不低於歷史最高的 DRIFT_FLOOR_RATIO）；
  隔好幾天才聊一次，信任/熟悉也會微微生疏（FADE_*），所以聊得勤才累積得上去；
  數值高於 SOFT_TOP 時也會慢慢回落（舊資料已經 100 的人不會被一次打下來，只是之後慢慢降）。
- 久別重逢：失聯超過 DECAY_AFTER_DAYS 天後回來，接下來 REUNION_DAYS 天的成長打折（REUNION_MULT），
  補回來的速度比當初累積還慢。
這些時間點（最近一次深聊、漂移算到哪、重逢期到哪天）都存在同一個 `relpeak:<char>:<user>` kv 裡。

close 之後的質變里程碑（不加新數值，只看「發生過什麼」）：
- 互動時累計幾個計數存在 kv `relms:<char>:<user>`：認真聊的天數（當天至少 MS_DEEP_PER_DAY 則深聊）、
  帶笑的非敷衍訊息數、講自己糗事/不順的訊息數、吵架（tension 高過 MS_FIGHT_MARK）與之後和好的紀錄、第一次互動時間。
- 條件見 MILESTONES；解鎖時必須在 close 階段，解鎖後記下時間，之後數值回落也不會消失。
- 每天認真聊的人大約第 70–250 天陸續解鎖；斷斷續續聊的人天數累積得慢；只回「嗯」的人沒有深聊天數，永遠不會解鎖。
- 失聯 MS_COOL_GAP_DAYS 天以上：「說我們」「共同的梗」這種親密行為的提示先收起來，
  回來後再過 MS_COOL_DAYS 天才恢復；吵架張力高時也先收起來。
- 舊資料沒有 `relms` 紀錄：第一次讀到時用 messages 表的歷史訊息重算計數（查不到就用 msg_count 粗估），再照條件判斷。
- describe() 依已解鎖的里程碑加最多 MS_MAX_HINTS 句短提示，剛解鎖 MS_FRESH_DAYS 天內用比較明顯的說法。
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from datetime import datetime

from companion.types import Appraisal, Relationship

from .schedule import _raw, _tz

SAME_DAY_HALF = 15.0    # 當天第 15 則互動時正向效果剩一半（洗訊息不會加速）
CAPS = {"aff": 4.0, "trust": 3.0, "fam": 4.0}      # 每日「正向」實際變化加總上限（乘過邊際遞減之後）
NEG_CAPS = {"aff": 3.0, "trust": 1.5, "fam": 2.0}  # 每日「負向」實際變化加總上限
ATTACH_FACTOR = {"anxious": 1.6, "avoidant": 0.5, "secure": 1.0}
LONGING_RATE = 0.03                                  # 每小時基礎速率
AFFECTION_FLOOR = 15.0   # 對方的敵意訊息最多把好感壓到這裡（吵架再兇也不會變成冷酷無情）
TRUST_FLOOR = 10.0
COLD_WORDS = ("冷淡", "高冷", "疏離", "保守", "戒備", "reserved", "cold", "guarded")
WARM_WORDS = ("熱情", "親切", "外向", "友善", "自來熟", "warm", "friendly", "outgoing")

# ---- 熟悉度依互動深度 ----
FAM_MIN, FAM_MAX = 0.03, 0.45        # 一則訊息最少/最多加多少熟悉度（舊版固定 0.12；之後還有每日上限與邊際遞減）
_PERSONAL_RE = re.compile(r"我(?:家|媽|爸|哥|姊|姐|弟|妹|男友|女友|老公|老婆|室友|同事|老闆|朋友|小時候|以前|其實|覺得|"
                          r"最近|今天|昨天|一直|好像|真的|超|很|有點|不太|討厭|喜歡|害怕|擔心|想要|打算|夢想|工作|公司|學校)|"
                          r"跟你說|老實說|說真的|心事|秘密|壓力|煩惱|難過|開心")
_SHORT_RE = re.compile(r"^(?:[嗯恩喔哦噢歐好對啊阿呀欸耶哈呵嘿ok]+|笑死|真假|是喔|好喔|還好|沒事|晚安|早安|掰掰?)"
                       r"[\s。．.、，,～~！!？?…]*$", re.I)
TURN_WINDOW_S = 30 * 60              # 「來回多輪」看最近這段時間

# ---- 信任/好感依互動深度 ----
TRUST_MIN, TRUST_MAX = 0.003, 0.4    # 一則訊息最少/最多加多少信任（舊版固定 0.05）
AFF_BASE = 0.15                      # 好感的基礎加分（乘上深度；舊版固定 0.03）

# ---- 長期曲線：邊際遞減、淺互動天花板、自然起伏、久別重逢 ----
GROW_K = {"aff": 2.0, "trust": 2.0, "fam": 2.0}    # 正向增量 ×(1 − 值/100)^k
LOW_DEPTH, FULL_DEPTH = 0.3, 0.55    # 深度 ≤ LOW_DEPTH 只能推到 LOW_CEIL；到 FULL_DEPTH 才沒有天花板（中間線性）
LOW_CEIL = {"aff": 40.0, "trust": 30.0, "fam": 45.0}
CEIL_SOFT = 8.0                      # 離天花板這麼近時開始放慢（不會一下子撞牆）
DEEP_MARK = 0.5                      # 深度到這裡算「有深聊」
DRIFT_GRACE_DAYS = 3.0               # 這麼多天沒深聊後，好感開始微降
DRIFT_PER_DAY = 0.3
DRIFT_FLOOR_RATIO = 0.85             # 微降不低於歷史最高好感的這個比例
DRIFT_MIN = 35.0                     # 好感本來就不高時不再往下飄
FADE_GRACE_DAYS = 2.0                # 兩次聊天隔超過這麼多天，信任/熟悉會有一點點生疏（聊得勤的人才累積得上去）
FADE_PER_DAY = {"trust": 0.2, "familiarity": 0.2}
FADE_FLOOR_RATIO = 0.9               # 生疏不低於歷史最高的這個比例（更久沒聊交給久未聯絡的衰減）
SOFT_TOP = 95.0                      # 高於這裡每天慢慢回落（舊資料的 100 也是這樣慢慢降下來）
SOFT_TOP_PER_DAY = 0.1
REUNION_DAYS = 30.0                  # 久別重逢後這段時間成長打折
REUNION_MULT = 0.5

# ---- 久未聯絡的衰減 ----
DECAY_AFTER_DAYS = 14.0
DECAY_PER_DAY = {"affection": 0.3, "familiarity": 0.25, "trust": 0.05}
DECAY_FLOOR_RATIO = 0.7              # 不低於歷史最高值的這個比例
DECAY_FLOOR_BY_KEY = {"trust": 0.8}  # 信任的底線比較高：很久沒聊會生疏，但不會因此就不信任
_PEAK_KEYS = ("affection", "familiarity", "trust")

# ---- 階段遲滯 ----
STAGE_DOWN_RATIO = 0.85
_STAGE_RANK = {"stranger": 0, "acquaintance": 1, "close": 2}

# ---- 和好後的信任折扣 ----
TRUST_DIP_RECOVER_H = 72.0           # 折扣在這段時間內線性恢復

# ---- close 之後的質變里程碑 ----
MS_DEEP_PER_DAY = 2                  # 當天至少這麼多則深聊，才算「認真聊的一天」
MS_FUN_DEPTH = 0.3                   # 帶笑的訊息要有這個深度才算（單獨一句「哈哈」不算）
MS_FIGHT_MARK = 0.35                 # tension 到這裡算真的吵過
MS_MAKEUP_AT = 0.1                   # 吵過之後 tension 降到這以下、而且是正向互動，算和好
MS_MAKEUP_WINDOW_DAYS = 10.0         # 吵完這麼多天內和好才算（拖太久只是淡掉）
MS_COOL_GAP_DAYS = 60.0              # 失聯這麼久，親密提示先收起來
MS_COOL_DAYS = 14.0                  # 回來後再過這麼多天才恢復
MS_FRESH_DAYS = 5.0                  # 剛解鎖這幾天提示明顯一點
MS_MAX_HINTS = 2
_FUN_RE = re.compile(r"哈哈|笑死|好好笑|XD|xd|lol|ww|😂|🤣|笑爛|噗")
_VULN_RE = re.compile(r"糗|丟臉|搞砸|出包|被罵|被唸|被念|失敗|好蠢|白癡|社死|尷尬|後悔|做錯|難過|好煩|崩潰|慘")
# 解鎖條件：deep_days 認真聊的天數、days_known 認識天數、fun/vuln 計數、made_up 和好次數、
# trust 是打折後的信任；全部都要在 close 階段才會解鎖。
MILESTONES = {
    "joke": {"deep_days": 70, "fun": 10, "msg_count": 500},
    "honest": {"deep_days": 100, "trust": 65},
    "we": {"deep_days": 150, "familiarity": 75},
    "anniversary": {"deep_days": 100, "days_known": 180},
    "vulnerable": {"deep_days": 240, "trust": 75, "vuln": 15},
    "steady": {"deep_days": 60, "made_up": 1},      # 另外要和好後 14 天內沒再吵
}
MS_STEADY_AFTER_DAYS = 14.0
MS_INTIMATE = ("we", "joke")         # 失聯或正在吵時先收起來的
MS_HINTS = {   # (平常, 剛解鎖)
    "joke": ("你們有些只有彼此懂的梗，偶爾自然帶出來（別每次用）", "你們最近有了自己的梗，可以試著拿出來玩"),
    "honest": ("意見不同時你會直接說，不必硬附和", "你最近開始敢直說不同意見了，不必硬附和"),
    "we": ("聊到你們倆時會自然說「我們」", "你最近開始會說「我們」了，自然帶到就好"),
    "anniversary": ("你記得你們認識多久，碰到紀念日會想提", "你們認識滿半年了，你記得，可以順口提"),
    "vulnerable": ("你也會主動講自己的糗事和不順", "你最近開始會主動跟對方講自己的糗事"),
    "steady": ("你們吵過也和好過，小摩擦不會讓你慌", "你們吵過又和好，感覺反而更穩了"),
}


def milestone_ready(name: str, c: dict) -> bool:
    """c：目前的計數與數值（deep_days, days_known, fun, vuln, made_up, msg_count, trust, familiarity, stage …）。"""
    if c.get("stage") != "close":
        return False
    for k, need in MILESTONES[name].items():
        if float(c.get(k, 0) or 0) < need:
            return False
    if name == "steady":
        if float(c.get("fight_at", 0) or 0) > float(c.get("made_up_at", 0) or 0):
            return False          # 和好之後又吵了，等這次過去
        if float(c.get("now", 0)) - float(c.get("made_up_at", 0) or 0) < MS_STEADY_AFTER_DAYS * 86400.0:
            return False
    return True


def milestone_hints(unlocked: dict, now: float, *, last_at: float = 0.0, cool_until: float = 0.0,
                    tension: float = 0.0) -> list[str]:
    """依已解鎖的里程碑挑最多 MS_MAX_HINTS 句提示：剛解鎖的優先；其餘每天輪替。
    失聯很久（或剛回來）、正在吵架時，親密的那幾個先收起來。"""
    if not unlocked:
        return []
    cool = now < cool_until or (last_at > 0 and now - last_at >= MS_COOL_GAP_DAYS * 86400.0) or tension >= 0.3
    names = [n for n in MS_HINTS if n in unlocked and not (cool and n in MS_INTIMATE)]
    if not names:
        return []
    fresh = [n for n in names if now - float(unlocked[n] or 0) < MS_FRESH_DAYS * 86400.0]
    out = [MS_HINTS[n][1] for n in fresh[:MS_MAX_HINTS]]
    rest = [n for n in names if n not in fresh]
    if rest and len(out) < MS_MAX_HINTS:
        start = int(now // 86400) % len(rest)
        for n in (rest[start:] + rest[:start])[:MS_MAX_HINTS - len(out)]:
            out.append(MS_HINTS[n][0])
    return out


def interaction_depth(text: str, appraisal=None, turns: int = 0) -> float:
    """這輪互動有多「深」（0..1）：訊息長度、有沒有在講自己的事、是不是來回聊了好幾輪、情緒強度。"""
    t = (text or "").strip()
    if not t:     # 沒有文字可看（舊呼叫端）：當一般互動
        base = 0.4
    elif _SHORT_RE.match(t) or len(t) <= 3:
        base = 0.05
    else:
        n = len(t)
        base = 0.15 if n < 8 else 0.3 if n < 20 else 0.45 if n < 50 else 0.6
        if _PERSONAL_RE.search(t):
            base += 0.25
    if turns >= 3:
        base += 0.15
    elif turns >= 2:
        base += 0.08
    if appraisal is not None:
        base += 0.15 * min(1.0, max(0.0, float(getattr(appraisal, "intensity", 0.0) or 0.0)))
        if getattr(appraisal, "reply_need", "") == "deep":
            base += 0.1
    return _clamp(base, 0.0, 1.0)


def familiarity_gain(depth: float) -> float:
    return min(FAM_MAX, FAM_MIN + (FAM_MAX - FAM_MIN) * _clamp(depth, 0.0, 1.0))


def trust_gain(depth: float) -> float:
    """信任：只回「嗯」幾乎不加；認真聊、講自己的事才慢慢累積。"""
    return TRUST_MIN + (TRUST_MAX - TRUST_MIN) * max(0.0, _clamp(depth, 0.0, 1.0) - 0.1) / 0.9


def affection_change(delta: float, depth: float) -> float:
    """好感：appraisal 的正向變化依深度打折（敷衍的一句「好喔」不會讓人多喜歡你），負向照舊；
    再加一點隨深度增加的基礎分。"""
    d = _clamp(float(delta), -2.0, 2.0) * 0.5
    depth = _clamp(depth, 0.0, 1.0)
    if d > 0:
        d *= 0.1 + 0.9 * depth
    return d + AFF_BASE * depth


def growth_factor(key: str, value: float) -> float:
    """邊際遞減：值越高，同樣的互動加得越少（100 時為 0）。key 為 aff / trust / fam。"""
    return max(0.0, 1.0 - _clamp(float(value), 0.0, 100.0) / 100.0) ** GROW_K[key]


def depth_ceiling(key: str, depth: float) -> float:
    """這種深度的互動最多能把數值推到哪：淺互動有天花板，夠深就沒有（100）。"""
    lo = LOW_CEIL[key]
    w = _clamp((float(depth) - LOW_DEPTH) / (FULL_DEPTH - LOW_DEPTH), 0.0, 1.0)
    return lo + (100.0 - lo) * w


def ceiling_room(key: str, value: float, depth: float) -> float:
    """離天花板還有多少空間（0..1），接近時漸漸放慢，到了就不加。"""
    return _clamp((depth_ceiling(key, depth) - float(value)) / CEIL_SOFT, 0.0, 1.0)


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def shown_trust(rel: Relationship) -> float:
    """打折後的信任（和好後的折扣已扣掉）。沒附折扣的物件就當沒有折扣。"""
    try:
        dip = float(getattr(rel, "trust_dip", 0.0) or 0.0)
    except (TypeError, ValueError):
        dip = 0.0
    return max(0.0, float(rel.trust) - max(0.0, dip))


def _from_row(r: dict) -> Relationship:
    return Relationship(
        character_id=r["character_id"], user_id=r["user_id"],
        affection=r["affection"] if r["affection"] is not None else 20.0,
        trust=r["trust"] if r["trust"] is not None else 20.0,
        familiarity=r["familiarity"] if r["familiarity"] is not None else 5.0,
        longing=r["longing"] or 0.0, stage=r["stage"] or "stranger",
        nickname=r["nickname"] or "", last_interaction_at=r["last_interaction_at"] or 0.0,
        msg_count=r["msg_count"] or 0, tension=float(r.get("tension") or 0.0))


class RelationshipStore:
    def __init__(self, db, clock):
        self.db = db
        self.clock = clock

    async def get(self, char_id: str, user_id: int) -> Relationship:
        r = await self.db.fetchone(
            "SELECT * FROM relationships WHERE character_id=? AND user_id=?", (char_id, user_id))
        if r:
            rel = _from_row(r)
            await self._attach_dip(char_id, rel)
            await self._attach_ms(char_id, rel)
            return rel
        rel = Relationship(char_id, user_id)
        await self.db.execute(
            "INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
            "stage,nickname,last_interaction_at,msg_count) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (char_id, user_id, rel.affection, rel.trust, rel.familiarity, 0.0, rel.stage, "", 0.0, 0))
        return rel

    async def _save(self, rel: Relationship) -> None:
        await self.db.execute(
            "UPDATE relationships SET affection=?, trust=?, familiarity=?, longing=?, stage=?, nickname=?,"
            " last_interaction_at=?, msg_count=? WHERE character_id=? AND user_id=?",
            (rel.affection, rel.trust, rel.familiarity, rel.longing, rel.stage, rel.nickname,
             rel.last_interaction_at, rel.msg_count, rel.character_id, rel.user_id))

    @staticmethod
    def compute_stage(char, rel: Relationship, prev: str | None = None) -> str:
        """依數值算關係階段。給 prev（目前階段）時有遲滯：升階照原門檻，降階要掉到門檻的
        STAGE_DOWN_RATIO 以下才降，免得在門檻附近來回跳。"""
        stance = _raw(char).get("stance")
        text = json.dumps(stance, ensure_ascii=False) if stance is not None else ""
        mult = 1.0
        if any(w in text for w in COLD_WORDS):
            mult = 1.2
        elif any(w in text for w in WARM_WORDS):
            mult = 0.85

        def stage_at(m: float) -> str:
            if rel.affection >= 60 * m and rel.trust >= 45 * m and rel.familiarity >= 40 * m:
                return "close"
            if rel.affection >= 32 * m and rel.familiarity >= 15 * m:
                return "acquaintance"
            return "stranger"

        up = stage_at(mult)
        if prev not in _STAGE_RANK or _STAGE_RANK[up] >= _STAGE_RANK[prev]:
            return up
        down = stage_at(mult * STAGE_DOWN_RATIO)      # 寬鬆門檻下還撐得住的階段，但不會因此升階
        return down if _STAGE_RANK[down] < _STAGE_RANK[prev] else prev

    async def _apply_capped(self, char, user_id: int, deltas: dict[str, float]) -> dict[str, float]:
        """傳入「已經乘過邊際遞減/重逢打折」的實際變化量，回傳經每日上限截斷後的量。
        正向、負向各自累計：當天正向加總不超過 CAPS，負向加總不超過 NEG_CAPS。
        （以前用乘之前的量扣、而且正負互抵：先聊得很好把正向額度用掉、實際只加了一點點，
        再吵架就能一路扣到 −NEG_CAP − 正向額度，一天掉 5 分以上。）"""
        cid = _raw(char)["id"]
        today = datetime.fromtimestamp(self.clock.now(), _tz(char)).date().isoformat()
        key = f"relcap:{cid}:{user_id}"
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        used = {"date": today}
        for k in CAPS:
            used[k] = 0.0
            used[f"{k}_neg"] = 0.0
        if row:
            try:
                old = json.loads(row["value"])
                if isinstance(old, dict) and old.get("date") == today:
                    for k in CAPS:
                        v = float(old.get(k) or 0.0)
                        if f"{k}_neg" in old:
                            used[k] = max(0.0, v)
                            used[f"{k}_neg"] = max(0.0, float(old.get(f"{k}_neg") or 0.0))
                        else:             # 舊格式：存的是當天淨變化，正的算正向、負的算負向
                            used[k] = max(0.0, v)
                            used[f"{k}_neg"] = max(0.0, -v)
            except Exception:
                pass
        # 同一天第 n 次互動的正向效果打折：一天洗 60 則不會比每天認真聊 10 則快很多
        n_today = int(used.get("n", 0) if isinstance(used.get("n"), (int, float)) else 0)
        if row:
            try:
                old_n = json.loads(row["value"])
                if isinstance(old_n, dict) and old_n.get("date") == today:
                    n_today = int(old_n.get("n") or 0)
            except Exception:
                pass
        same_day = 1.0 / (1.0 + n_today / SAME_DAY_HALF)
        used["n"] = n_today + 1
        out = {}
        for k, d in deltas.items():
            if d >= 0:
                d *= same_day
                take = min(d, max(0.0, CAPS[k] - used[k]))
                used[k] += take
                out[k] = take
            else:
                take = min(-d, max(0.0, NEG_CAPS[k] - used[f"{k}_neg"]))
                used[f"{k}_neg"] += take
                out[k] = -take
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, json.dumps(used)))
        return out

    # ---------- 歷史最高與久未聯絡的衰減 ----------
    async def _peak(self, cid: str, uid: int) -> dict:
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (f"relpeak:{cid}:{uid}",))
        if row:
            try:
                d = json.loads(row["value"])
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
        return {}

    async def _save_peak(self, cid: str, uid: int, d: dict) -> None:
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (f"relpeak:{cid}:{uid}", json.dumps(d)))

    async def _decay(self, cid: str, rel: Relationship) -> bool:
        """超過 DECAY_AFTER_DAYS 天沒聊：好感/熟悉每天微幅下降，不低於歷史最高的 DECAY_FLOOR_RATIO；
        信任降得更慢、底線更高（DECAY_FLOOR_BY_KEY）。
        以 kv 記住「已經衰減到哪個時間點」，重複呼叫不會重複扣。回傳是否有變動。"""
        if rel.last_interaction_at <= 0:
            return False
        now = self.clock.now()
        peak = await self._peak(cid, rel.user_id)
        start = max(rel.last_interaction_at + DECAY_AFTER_DAYS * 86400.0, float(peak.get("decayed_to") or 0.0))
        days = (now - start) / 86400.0
        if days <= 0:
            return False
        changed = False
        for k, rate in DECAY_PER_DAY.items():
            cur = float(getattr(rel, k))
            peak[k] = max(float(peak.get(k, 0.0)), cur)     # 舊資料沒記過最高值：以目前值當起點
            floor = peak[k] * DECAY_FLOOR_BY_KEY.get(k, DECAY_FLOOR_RATIO)
            if cur <= floor:
                continue
            new = max(floor, cur - rate * days)
            if new != cur:
                setattr(rel, k, new)
                changed = True
        peak["decayed_to"] = now
        await self._save_peak(cid, rel.user_id, peak)
        return changed

    def _drift(self, rel: Relationship, peak: dict) -> None:
        """自然起伏（在互動時補算，改動 rel 與 peak，由呼叫端存檔）：
        - 超過 DRIFT_GRACE_DAYS 天沒深聊，好感每天微降 DRIFT_PER_DAY，不低於歷史最高的 DRIFT_FLOOR_RATIO。
          只算到「最後一次互動 + DECAY_AFTER_DAYS」為止，之後是久未聯絡的衰減在管，不重複扣。
        - 兩次聊天隔超過 FADE_GRACE_DAYS 天：信任/熟悉每天微降 FADE_PER_DAY（不低於歷史最高的 FADE_FLOOR_RATIO），
          同樣只算到久未聯絡的衰減開始前。所以一週聊兩次的人會比每天聊的人慢很多。
        - 高於 SOFT_TOP 的數值每天回落 SOFT_TOP_PER_DAY（最多回到 SOFT_TOP）。
        舊資料沒有這些時間點：從現在開始算，所以不會一次被打下來。"""
        now = self.clock.now()
        if "drift_to" not in peak or "deep_at" not in peak:
            peak.setdefault("drift_to", now)
            peak.setdefault("deep_at", now)
            return
        t0 = float(peak.get("drift_to") or now)
        if now <= t0:
            return
        start = max(t0, float(peak["deep_at"]) + DRIFT_GRACE_DAYS * 86400.0)
        end = min(now, rel.last_interaction_at + DECAY_AFTER_DAYS * 86400.0) if rel.last_interaction_at > 0 else now
        days = (end - start) / 86400.0
        if days > 0:
            floor = max(DRIFT_MIN, max(float(peak.get("affection", 0.0)), rel.affection) * DRIFT_FLOOR_RATIO)
            if rel.affection > floor:
                rel.affection = max(floor, rel.affection - DRIFT_PER_DAY * days)
        if rel.last_interaction_at > 0:      # 隔幾天才聊一次：信任/熟悉微微生疏
            f_start = max(t0, rel.last_interaction_at + FADE_GRACE_DAYS * 86400.0)
            f_days = (end - f_start) / 86400.0
            for k, rate in FADE_PER_DAY.items():
                cur = float(getattr(rel, k))
                floor = max(float(peak.get(k, 0.0)), cur) * FADE_FLOOR_RATIO
                if f_days > 0 and cur > floor:
                    setattr(rel, k, max(floor, cur - rate * f_days))
        top_days = (now - t0) / 86400.0
        for k in _PEAK_KEYS:
            cur = float(getattr(rel, k))
            if cur > SOFT_TOP:
                setattr(rel, k, max(SOFT_TOP, cur - SOFT_TOP_PER_DAY * top_days))
        peak["drift_to"] = now

    async def _recent_turns(self, cid: str, uid: int) -> int:
        """最近 TURN_WINDOW_S 內兩邊來回了幾輪（使用者訊息與角色回覆交替的次數 / 2）。查不到就 0。"""
        try:
            rows = await self.db.fetchall(
                "SELECT role FROM messages WHERE character_id=? AND scope_key=? AND created_at>=? "
                "ORDER BY id DESC LIMIT 20", (cid, f"dm:{uid}", self.clock.now() - TURN_WINDOW_S))
        except Exception:
            return 0
        switches = sum(1 for a, b in zip(rows, rows[1:]) if a.get("role") != b.get("role"))
        return switches // 2

    # ---------- close 之後的質變里程碑 ----------
    async def _ms(self, cid: str, rel: Relationship) -> dict:
        """讀 `relms` 紀錄；沒有（舊資料）就從歷史訊息重算計數，照條件判斷一次後存起來。"""
        key = f"relms:{cid}:{rel.user_id}"
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        except Exception:
            return {}
        if row:
            try:
                d = json.loads(row["value"])
                if isinstance(d, dict):
                    d.setdefault("unlocked", {})
                    return d
            except Exception:
                pass
        d = await self._ms_backfill(cid, rel)
        self._ms_check(d, rel)
        await self._ms_save(cid, rel.user_id, d)
        return d

    async def _ms_backfill(self, cid: str, rel: Relationship) -> dict:
        """舊資料：用 messages 表裡這個人私訊的歷史訊息算認真聊天數、帶笑/糗事訊息數、第一次互動時間。
        查不到訊息（表不存在或被清過）但已經有互動：用 msg_count 粗估（約 20 則算一天認真聊）。"""
        now = self.clock.now()
        d = {"v": 1, "first_at": now, "deep_days": 0, "day": "", "day_deep": 0, "fun": 0, "vuln": 0,
             "fight_at": 0.0, "made_up": 0, "made_up_at": 0.0, "cool_until": 0.0, "unlocked": {}}
        if rel.msg_count <= 0:
            return d
        rows = []
        try:
            rows = await self.db.fetchall(
                "SELECT content, created_at FROM messages WHERE character_id=? AND scope_key=? AND role='user' "
                "ORDER BY id DESC LIMIT 20000", (cid, f"dm:{rel.user_id}"))
        except Exception:
            rows = []
        if rows:
            per_day: dict[str, int] = {}
            tz = _tz({})
            for r in rows:
                text = str(r.get("content") or "")
                at = float(r.get("created_at") or now)
                dep = interaction_depth(text)
                if dep >= DEEP_MARK:
                    day = datetime.fromtimestamp(at, tz).date().isoformat()
                    per_day[day] = per_day.get(day, 0) + 1
                if dep >= MS_FUN_DEPTH and _FUN_RE.search(text):
                    d["fun"] += 1
                if dep >= MS_FUN_DEPTH and _VULN_RE.search(text):
                    d["vuln"] += 1
                d["first_at"] = min(d["first_at"], at)
            d["deep_days"] = sum(1 for n in per_day.values() if n >= MS_DEEP_PER_DAY)
        elif rel.stage == "close":     # 沒有訊息可查：粗估（只有真的親近過的人才給）
            est = rel.msg_count // 20
            d.update(deep_days=est, fun=rel.msg_count // 60, vuln=rel.msg_count // 60,
                     first_at=now - est * 86400.0)
        return d

    async def _ms_save(self, cid: str, uid: int, d: dict) -> None:
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (f"relms:{cid}:{uid}", json.dumps(d)))

    def _ms_check(self, d: dict, rel: Relationship) -> list[str]:
        """照條件解鎖（已解鎖的不會拿掉）。回傳這次新解鎖的。"""
        now = self.clock.now()
        c = dict(d, stage=rel.stage, msg_count=rel.msg_count, trust=shown_trust(rel),
                 familiarity=rel.familiarity, now=now,
                 days_known=(now - float(d.get("first_at") or now)) / 86400.0)
        unlocked = d.setdefault("unlocked", {})
        new = [n for n in MILESTONES if n not in unlocked and milestone_ready(n, c)]
        for n in new:
            unlocked[n] = now
        return new

    def _ms_track(self, char, d: dict, rel: Relationship, text: str, depth: float, neg: bool, gap_s: float) -> None:
        """一則互動後更新計數（改動 d，由呼叫端存檔）。rel 是這輪更新前的 tension（pipeline 先算 tension）。"""
        now = self.clock.now()
        if not d.get("first_at"):
            d["first_at"] = now
        if gap_s >= MS_COOL_GAP_DAYS * 86400.0:          # 失聯很久才回來：親密提示先收一陣子
            d["cool_until"] = now + MS_COOL_DAYS * 86400.0
        today = datetime.fromtimestamp(now, _tz(char)).date().isoformat()
        if d.get("day") != today:
            d["day"], d["day_deep"] = today, 0
        if depth >= DEEP_MARK and not neg:
            d["day_deep"] = int(d.get("day_deep") or 0) + 1
            if d["day_deep"] == MS_DEEP_PER_DAY:
                d["deep_days"] = int(d.get("deep_days") or 0) + 1
        t = text or ""
        if depth >= MS_FUN_DEPTH and not neg and _FUN_RE.search(t):
            d["fun"] = int(d.get("fun") or 0) + 1
        if depth >= MS_FUN_DEPTH and _VULN_RE.search(t):
            d["vuln"] = int(d.get("vuln") or 0) + 1
        tension = float(getattr(rel, "tension", 0.0) or 0.0)
        if tension >= MS_FIGHT_MARK:
            d["fight_at"] = now
        elif (tension < MS_MAKEUP_AT and not neg and float(d.get("fight_at") or 0) > float(d.get("made_up_at") or 0)
              and now - float(d["fight_at"]) <= MS_MAKEUP_WINDOW_DAYS * 86400.0):
            self._ms_made_up(d, now)

    @staticmethod
    def _ms_made_up(d: dict, now: float) -> None:
        if float(d.get("made_up_at") or 0) >= float(d.get("fight_at") or 0) and d.get("made_up_at"):
            return        # 這次已經算過了
        d["made_up"] = int(d.get("made_up") or 0) + 1
        d["made_up_at"] = now

    async def _attach_ms(self, cid: str, rel: Relationship, d: dict | None = None) -> None:
        """把已解鎖的里程碑附在 rel 上（rel.milestones、rel.ms_cool_until），讓同步的 describe() 用。"""
        if d is None:
            d = await self._ms(cid, rel)
        rel.milestones = dict(d.get("unlocked") or {})  # type: ignore[attr-defined]
        rel.ms_cool_until = float(d.get("cool_until") or 0.0)  # type: ignore[attr-defined]

    async def milestones(self, char, user_id: int) -> dict:
        """已解鎖的里程碑 {名稱: 解鎖時間}（給指令/除錯看）。"""
        rel = await self.get(_raw(char)["id"], user_id)
        return dict(getattr(rel, "milestones", {}) or {})

    # ---------- 和好後的信任折扣 ----------
    async def trust_dip(self, char, user_id: int, amount: float) -> None:
        """和好時信任暫時打一點折（不寫進 trust 本身），TRUST_DIP_RECOVER_H 小時內線性恢復。"""
        cid = _raw(char)["id"]
        cur = await self.trust_penalty(cid, user_id)
        val = min(15.0, cur + max(0.0, float(amount)))
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (f"trustdip:{cid}:{user_id}", json.dumps({"amount": val, "at": self.clock.now()})))
        # 呼叫端明確說和好了：也記進里程碑的和好紀錄
        rel = await self.get(cid, user_id)
        d = await self._ms(cid, rel)
        if d:
            d["fight_at"] = max(float(d.get("fight_at") or 0.0), self.clock.now() - 1.0)
            self._ms_made_up(d, self.clock.now())
            await self._ms_save(cid, user_id, d)

    async def trust_penalty(self, cid: str, user_id: int) -> float:
        """目前還剩多少信任折扣（0 = 沒有）。"""
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (f"trustdip:{cid}:{user_id}",))
        except Exception:     # 查不到就當沒有折扣，不要讓讀關係掛掉
            return 0.0
        if not row:
            return 0.0
        try:
            d = json.loads(row["value"])
            hours = max(0.0, (self.clock.now() - float(d["at"])) / 3600.0)
            return max(0.0, float(d["amount"]) * (1.0 - hours / TRUST_DIP_RECOVER_H))
        except Exception:
            return 0.0

    async def _attach_dip(self, cid: str, rel: Relationship) -> float:
        """把當下的信任折扣附在 rel 上（rel.trust_dip），回傳折扣值。"""
        dip = await self.trust_penalty(cid, rel.user_id)
        rel.trust_dip = dip  # type: ignore[attr-defined]
        return dip

    def _stage_with_dip(self, char, rel: Relationship) -> str:
        """階段用「打過折的信任」判斷（剛和好不會馬上回到最親近）。需先 _attach_dip。"""
        if getattr(rel, "trust_dip", 0.0) > 0:
            shown = dataclasses.replace(rel, trust=shown_trust(rel))
            return self.compute_stage(char, shown, prev=rel.stage)
        return self.compute_stage(char, rel, prev=rel.stage)

    async def effective_trust(self, char, rel: Relationship) -> float:
        await self._attach_dip(_raw(char)["id"], rel)
        return shown_trust(rel)

    async def on_interaction(self, char, user_id: int, appraisal: Appraisal, *, text: str = "") -> Relationship:
        cid = _raw(char)["id"]
        rel = await self.get(cid, user_id)
        await self._decay(cid, rel)
        now = self.clock.now()
        gap_s = now - rel.last_interaction_at if rel.last_interaction_at > 0 else 0.0
        peak = await self._peak(cid, user_id)
        self._drift(rel, peak)
        # 久別重逢：失聯太久後回來，接下來一段時間成長打折（補回來比當初累積慢）
        if rel.last_interaction_at > 0 and now - rel.last_interaction_at >= DECAY_AFTER_DAYS * 86400.0:
            peak["reunion_until"] = now + REUNION_DAYS * 86400.0
        reunion = REUNION_MULT if now < float(peak.get("reunion_until") or 0.0) else 1.0
        turns = await self._recent_turns(cid, user_id) if text else 0
        depth = interaction_depth(text, appraisal, turns)
        d_aff = affection_change(appraisal.affection_delta, depth)
        neg = appraisal.affection_delta < 0
        d_trust = -0.15 * abs(appraisal.affection_delta) if neg else trust_gain(depth)
        d_fam = familiarity_gain(depth)
        cur = {"aff": rel.affection, "trust": rel.trust, "fam": rel.familiarity}
        raw = {"aff": d_aff, "trust": d_trust, "fam": d_fam}
        for k, d in raw.items():      # 淺互動有天花板（只限制正向）
            if d > 0:
                raw[k] = d * ceiling_room(k, cur[k], depth)
        for k, d in raw.items():      # 邊際遞減與重逢期打折（只作用在正向）
            if d > 0:
                raw[k] = d * growth_factor(k, cur[k]) * reunion
        eff = await self._apply_capped(char, user_id, raw)   # 用乘完之後的實際變化量扣每日額度（正負各自有上限）
        old_aff, old_trust = rel.affection, rel.trust
        rel.affection = _clamp(rel.affection + eff["aff"], 0.0, 100.0)
        rel.trust = _clamp(rel.trust + eff["trust"], 0.0, 100.0)
        if getattr(appraisal, "directed_hostility", 0.0) >= 0.3:   # 敵意訊息：好感/信任不會被壓到下限以下
            rel.affection = max(rel.affection, min(old_aff, AFFECTION_FLOOR))
            rel.trust = max(rel.trust, min(old_trust, TRUST_FLOOR))
        rel.familiarity = _clamp(rel.familiarity + eff["fam"], 0.0, 100.0)
        rel.longing = 0.0
        rel.msg_count += 1
        rel.last_interaction_at = now
        if depth >= DEEP_MARK and not neg:
            peak["deep_at"] = now
        # 階段用「打過折的信任」判斷（剛和好不會馬上回到最親近）
        await self._attach_dip(cid, rel)
        rel.stage = self._stage_with_dip(char, rel)
        ms = await self._ms(cid, rel)        # 質變里程碑：累計計數、照條件解鎖（解鎖後不會消失）
        if ms:
            self._ms_track(char, ms, rel, text, depth, neg, gap_s)
            self._ms_check(ms, rel)
            await self._ms_save(cid, user_id, ms)
        await self._attach_ms(cid, rel, ms)
        for k in _PEAK_KEYS:
            if float(getattr(rel, k)) > float(peak.get(k, 0.0)):
                peak[k] = float(getattr(rel, k))
        await self._save_peak(cid, user_id, peak)
        await self._save(rel)
        return rel

    async def update_longing(self, char, user_id: int) -> Relationship:
        cid = _raw(char)["id"]
        rel = await self.get(cid, user_id)
        if rel.last_interaction_at <= 0:
            return rel
        hours = max(0.0, (self.clock.now() - rel.last_interaction_at) / 3600.0)
        att = _raw(_raw(char).get("temperament")).get("attachment", "secure")
        factor = ATTACH_FACTOR.get(att, 1.0)
        rate = LONGING_RATE * (0.2 + rel.affection / 100.0) * factor
        rel.longing = _clamp(1.0 - math.exp(-rate * hours), 0.0, 1.0)
        if await self._decay(cid, rel):     # 很久沒聊：好感/熟悉慢慢淡掉（有底線）
            await self._attach_dip(cid, rel)
            rel.stage = self._stage_with_dip(char, rel)
            await self._save(rel)
        else:
            await self.db.execute(
                "UPDATE relationships SET longing=? WHERE character_id=? AND user_id=?",
                (rel.longing, cid, user_id))
        return rel

    async def users_with_dm(self, char_id: str) -> list[Relationship]:
        rows = await self.db.fetchall(
            "SELECT * FROM relationships WHERE character_id=? AND dm_channel_id IS NOT NULL", (char_id,))
        out = []
        for r in rows:
            rel = _from_row(r)
            rel.dm_channel_id = r["dm_channel_id"]  # type: ignore[attr-defined]
            out.append(rel)
        return out

    async def set_dm_channel(self, char_id: str, user_id: int, channel_id: int) -> None:
        await self.get(char_id, user_id)
        await self.db.execute(
            "UPDATE relationships SET dm_channel_id=? WHERE character_id=? AND user_id=?",
            (channel_id, char_id, user_id))

    def describe(self, char, rel: Relationship) -> str:
        stage_txt = {
            "stranger": "你們才剛認識，還不熟，保持禮貌和一點距離",
            "acquaintance": "你們算是認識的朋友，聊得來但還沒那麼親",
            "close": "你們很親近，可以放鬆開玩笑、說心裡話",
        }.get(rel.stage, "你們還不太熟")
        parts = [stage_txt]
        if rel.affection >= 75:
            parts.append("你很喜歡對方")
        elif rel.affection < 20:
            parts.append("你對對方沒什麼好感")
        trust = shown_trust(rel)      # 剛和好時信任打過折，提示要跟階段一致
        if trust >= 70:
            parts.append("你很信任對方")
        elif trust < 15:
            parts.append("你對對方有些戒心")
        if rel.nickname:
            parts.append(f"你習慣叫對方「{rel.nickname}」")
        if rel.longing > 0.6:
            parts.append("你們好久沒聊了，你有點想他")
        elif rel.longing > 0.3:
            parts.append("你們有一陣子沒聊了")
        ms = getattr(rel, "milestones", None)   # close 之後慢慢出現的質變（已解鎖的里程碑）
        if ms:
            parts.extend(milestone_hints(ms, self.clock.now(), last_at=rel.last_interaction_at,
                                         cool_until=float(getattr(rel, "ms_cool_until", 0.0) or 0.0),
                                         tension=float(getattr(rel, "tension", 0.0) or 0.0)))
        if getattr(rel, "tension", 0.0) > 0:   # 吵架張力（pipeline 已套用安全規則；自然語言、不露數字）
            from .quarrel import describe_tension
            t = describe_tension(rel.tension)
            if t:
                parts.append(t)
        return "，".join(parts)
