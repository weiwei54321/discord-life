"""想起來的事會隨時間變模糊：久遠、不重要、很少想起的事，只剩個大概。

三個層級（只改「怎麼呈現」，內容一個字都不動，不會替角色編出錯的細節）：
- clear：跟原本一樣，精確的相對時間（「三週前：…」）。
- vague：時間講個大概（「好像是上個月」「前陣子」），細節多的事後面標（細節不太確定）。
- fuzzy：前面標（記得不太清楚），讓角色講得不確定、或順口跟對方確認。

清晰度看「多久沒被提起」「重要度」「想起過幾次」「這次被勾起來的程度」。同一條、同一天的結果固定：
抖動用（角色、id、本地日期）雜湊，不用全域亂數。重要的、健康安全過敏、承諾、角色自己的設定、私密的、
傷心事與生日紀念日、最近的、最近剛被更正過的，一律清楚。這裡全是純函式，不碰資料庫、不呼叫模型。
"""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from typing import Any, NamedTuple

CLEAR, VAGUE, FUZZY = "clear", "vague", "fuzzy"
RANK = {CLEAR: 0, VAGUE: 1, FUZZY: 2}

VAGUE_MARK = "（細節不太確定）"
FUZZY_MARK = "（記得不太清楚）"
# 給 chat_rules 的一句說明（文字裡刻意不出現「記憶/紀錄/資料庫」）
FUZZY_RULE = ("「你想起的事」裡標著（細節不太確定）的，大方向照講、小細節別講得太肯定；標著（記得不太清楚）的，"
              "別說死，用不確定的口氣帶過，或順口問對方確認（像「你上次是說…對吧？」），不要自己補細節。")

NEVER_IMPORTANCE = 4        # extract.py：1 瑣事、3 一般、5 重大（家人、健康、承諾）；使用者親手改的是 4 → 4 以上永遠清楚
RECENT_DAYS = 14.0          # 兩週內（從最後一次被提起算）的事都還清楚
REVISED_DAYS = 60.0         # 剛被更正/更新過的版本，兩個月內不准模糊（才剛被糾正過，又講得含糊會很煩）
PROTECTED_CATEGORIES = frozenset({"promise", "self"})   # 承諾不能忘；角色自己的設定要前後一致

VAGUE_AT = 0.35             # 模糊度門檻：≥ 這個是 vague
FUZZY_AT = 0.65             # ≥ 這個是 fuzzy
CUE_WEIGHT = 0.4            # 這次被勾得越準（檢索分數越高）越清楚，最多抵掉四成
REHEARSAL = 0.05            # 常被想起的事比較不會糊：每多想起一次，模糊度再打一點折（最多算 20 次）
JITTER = 0.08               # 每天的狀態起伏（±），同一天固定

# 記錯會傷人的事：健康、安全、過敏、飲食禁忌、傷心事、重要日子
_NEVER_RE = re.compile(
    r"過敏|氣喘|藥|病|醫|診|住院|開刀|手術|懷孕|血壓|血糖|糖尿|心臟|癌|癲癇|憂鬱|焦慮|恐慌|失眠|身心|"
    r"自殘|自殺|想死|輕生|創傷|受傷|骨折|車禍|家暴|霸凌|騷擾|安全|危險|急救|身障|"
    r"過世|去世|離世|走了|往生|喪|葬|忌日|生日|紀念日|吃素|素食|不能吃|不敢吃|忌口|宗教|"
    r"allerg|asthma|hospital|medic|birthday", re.I)
_HEAVY_EMO = re.compile(r"難過|傷心|哭|崩潰|痛|害怕|委屈|絕望|生氣|憤怒|自責|丟臉")
_DIGIT = re.compile(r"[0-9０-９]")
NOSTALGIA_MARK = "（突然想起的舊事）"   # 與 nostalgia.MARK 相同（這裡不 import nostalgia，避免循環）


class Haze(NamedTuple):
    tier: str          # clear / vague / fuzzy
    blur: float        # 0..1+，越大越模糊（受保護的是 0）
    reason: str        # 除錯用：為什麼是這一層


# ---------------------------------------------------------------- 設定
def read_cfg(cfg: Any) -> tuple[bool, float]:
    """(是否開啟, 強度)。缺鍵、型別怪都退回預設：開啟、1.0。強度 0 等於關閉。"""
    on, strength = True, 1.0
    try:
        m = cfg.get("memory")
        if m is not None:
            v = m.get("fuzzy_enabled", True)
            if v is not None:
                on = v if isinstance(v, bool) else str(v).strip().lower() not in ("0", "false", "no", "off", "")
            s = m.get("fuzzy_strength", 1.0)
            strength = 1.0 if s is None else float(s)
    except Exception:
        pass
    if not math.isfinite(strength):
        strength = 1.0
    strength = max(0.0, min(3.0, strength))
    return (on and strength > 0), strength


# ---------------------------------------------------------------- 判斷
def _num(v: Any, default: float) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def fresh_ts(mem: dict) -> float:
    """最後一次被「提起」的時間：建立、被重複提到（bump 會更新 updated_at），或角色自己真的說出口過
    （last_spoken_at）。單純被檢索到（access）不算。"""
    return max(_num(mem.get("created_at"), 0.0), _num(mem.get("updated_at"), 0.0),
               _num(mem.get("last_spoken_at"), 0.0))


def cooldown_exempt(mem: dict) -> bool:
    """不受「最近才講過就少提」冷卻影響的記憶：承諾、角色自己的設定，以及健康安全、過敏忌口、重要日子這類
    該提就要提的事（寧可重複，也不能因為前天講過就不提醒）。"""
    if str(mem.get("category") or "") in PROTECTED_CATEGORIES:
        return True
    kws = mem.get("keywords") or []
    text = " ".join([str(mem.get("content") or ""), *(str(k) for k in kws if k)])
    return bool(_NEVER_RE.search(text))


def protect_reason(mem: dict, now: float, *, revised: bool = False) -> str:
    """不准模糊的原因；空字串 = 可以模糊。"""
    if int(_num(mem.get("importance"), 3)) >= NEVER_IMPORTANCE:
        return "重要"
    if str(mem.get("category") or "") in PROTECTED_CATEGORIES:
        return "承諾或自己的設定"
    if str(mem.get("sensitivity") or "") == "private":
        return "私密"
    kws = mem.get("keywords") or []
    text = " ".join([str(mem.get("content") or ""), *(str(k) for k in kws if k)])
    if _NEVER_RE.search(text):
        return "健康安全、傷心事或重要日子"
    if _HEAVY_EMO.search(str(mem.get("emotion") or "")):
        return "當時情緒很重"
    if _num(mem.get("created_at"), 0.0) <= 0:
        return "沒有時間"
    if now - fresh_ts(mem) < RECENT_DAYS * 86400.0:
        return "最近"
    if revised and now - _num(mem.get("created_at"), 0.0) < REVISED_DAYS * 86400.0:
        return "剛更正過"
    return ""


def day_seed(char_id: str, mem_id: Any, now: float, tz) -> float:
    """（角色、記憶 id、本地日期）→ [0, 1)。同一天固定，換天才變。"""
    day = datetime.fromtimestamp(now, tz).date().isoformat()
    h = hashlib.sha1(f"{char_id}|{mem_id}|{day}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def cue_of(score: Any, min_score: float) -> float:
    """檢索分數 → 0..1 的「被勾起程度」。沒有分數當作普通（0.5）。"""
    if score is None:
        return 0.5
    s = _num(score, -1.0)
    if s < 0:
        return 0.5
    return max(0.0, min(1.0, (s - min_score) / max(0.05, 1.0 - min_score)))


def assess(char_id: str, mem: dict, now: float, tz, *, retention: float, strength: float = 1.0,
           min_score: float = 0.45, revised: bool = False) -> Haze:
    """retention = 依「多久沒被提起」、重要度、想起次數算的留存率（0..1，retrieve.recency）。"""
    why = protect_reason(mem, now, revised=revised)
    if why:
        return Haze(CLEAR, 0.0, why)
    r = max(0.0, min(1.0, _num(retention, 1.0)))
    cue = cue_of(mem.get("score"), min_score)
    times = max(0, min(20, int(_num(mem.get("access_count"), 0)) - 1))   # 這次之前想起過幾次
    u = day_seed(char_id, mem.get("id"), now, tz)
    blur = (strength * (1.0 - r) / (1.0 + REHEARSAL * times) * (1.0 - CUE_WEIGHT * cue)
            + (u - 0.5) * 2.0 * JITTER)
    tier = FUZZY if blur >= FUZZY_AT else VAGUE if blur >= VAGUE_AT else CLEAR
    return Haze(tier, round(max(0.0, blur), 3), f"留存{r:.2f} 想起{times}次 勾起{cue:.2f}")


def sharper(a: str, b: str) -> str:
    """兩個層級取比較清楚的那個。"""
    return a if RANK.get(a, 0) <= RANK.get(b, 0) else b


# ---------------------------------------------------------------- 呈現
def _pick(options: tuple[str, ...], seed: float) -> str:
    return options[int(seed * len(options)) % len(options)]


def _season(then: datetime, cur: datetime) -> str:
    """「去年秋天」「今年年初」這種講法；只在三到十一個月前使用，所以年份不會搞混。"""
    yr = "今年" if then.year == cur.year else "去年"
    m = then.month
    s = ("年初" if m in (1, 2) else "春天" if m <= 5 else "夏天" if m <= 8 else "秋天" if m <= 11 else "年底")
    return f"好像是{yr}{s}的時候"


def approx_time(ts: float, now: float, tz, *, seed: float = 0.0) -> str:
    """大概的時間：不講幾週幾天，只講「前陣子」「好像是上個月」「去年秋天」這種。"""
    then, cur = datetime.fromtimestamp(ts, tz), datetime.fromtimestamp(now, tz)
    days = (cur.date() - then.date()).days
    months = (cur.year * 12 + cur.month) - (then.year * 12 + then.month)
    if days < 7:
        return "前幾天"
    if days < 21:
        return _pick(("前陣子", "大概兩三個禮拜前"), seed)
    if months <= 0:
        return "這個月初吧"
    if months == 1:
        return _pick(("好像是上個月", "前陣子", "大概一個月前吧") if days < 45 else ("好像是上個月", "一個多月前吧"), seed)
    if months == 2:
        return _pick(("大概兩個月前吧", "兩三個月前吧"), seed)
    if months <= 11:
        base = "三四個月前吧" if months <= 4 else "半年前左右吧" if months <= 7 else "大半年前吧"
        return _pick((base, _season(then, cur)), seed)
    if months <= 14:
        return _pick(("差不多一年前吧", "去年這時候吧") if months == 12 else ("差不多一年前吧",), seed)
    if months < 24:
        return "一年多前吧"
    return "兩年前左右吧" if months < 36 else "好幾年前了吧"


def hazy_time(ts: float, now: float, tz, *, seed: float = 0.0) -> str:
    """更模糊的時間：連大概都說不準。"""
    days = (datetime.fromtimestamp(now, tz).date() - datetime.fromtimestamp(ts, tz).date()).days
    if days < 60:
        return _pick(("之前", "前陣子"), seed)
    if days < 365:
        return _pick(("之前", "好一陣子前"), seed)
    return _pick(("很久以前", "好久之前"), seed)


def has_details(content: str) -> bool:
    """有數字、或一句裡塞了好幾件事 → 有「小細節」可以記不準。短短一句偏好就不用標。"""
    c = content or ""
    return bool(_DIGIT.search(c)) or len(c) >= 14 or "，" in c or "、" in c


def render_line(tier: str, content: str, ts: float, now: float, tz, *, exact: str, seed: float = 0.0) -> str:
    """exact = 原本的精確相對時間（clear 用）。內容原封不動。"""
    if tier == VAGUE:
        line = f"{approx_time(ts, now, tz, seed=seed)}：{content}"
        return line + VAGUE_MARK if has_details(content) else line
    if tier == FUZZY:
        return f"{FUZZY_MARK}{hazy_time(ts, now, tz, seed=seed)}：{content}"
    return f"{exact}：{content}"


def sharpen_lines(lines: list[str]) -> list[str]:
    """對方難過時用：拿掉模糊標記與「好像是…吧」的語氣，想起的事照實講（時間仍是大概的，但不再含糊）。
    懷舊提示（nostalgia.MARK 開頭）整行拿掉：對方難過的時候不翻舊事。"""
    out = []
    for s in lines or []:
        s = str(s)
        if s.startswith(NOSTALGIA_MARK):
            continue
        if s.startswith(FUZZY_MARK):
            s = s[len(FUZZY_MARK):]
        if s.endswith(VAGUE_MARK):
            s = s[:-len(VAGUE_MARK)]
        head, sep, body = s.partition("：")
        if sep:
            head = head.removeprefix("好像是").removesuffix("吧") or head
            s = f"{head}：{body}"
        out.append(s)
    return out
