"""混合檢索與相對時間格式化（久遠的小事會想得比較模糊，見 fuzzy.py）。"""
from __future__ import annotations

import logging
import re
from datetime import datetime

import numpy as np

from . import fuzzy
from .store import MemoryStore, cfg_tz, normalize

log = logging.getLogger(__name__)

# 重要度 → 半衰期（天）。1≈兩週，5≈十年（實質不衰退）。
HALF_LIFE_DAYS = {1: 14.0, 2: 30.0, 3: 90.0, 4: 365.0, 5: 3650.0}

_NUM = "零一二三四五六七八九十"


def _cn(n: int, liang: bool = False) -> str:
    if n == 2 and liang:
        return "兩"
    if n <= 10:
        return _NUM[n]
    if n < 20:
        return "十" + _NUM[n - 10]
    if n < 100:
        t, o = divmod(n, 10)
        return _NUM[t] + "十" + (_NUM[o] if o else "")
    return str(n)


def relative_time(ts: float, now: float, tz) -> str:
    """繁體中文相對時間：今天/昨天/前天/三天前/一週前/兩週前/三個月前/一年前。以本地日曆日計算。"""
    d_then = datetime.fromtimestamp(ts, tz).date()
    d_now = datetime.fromtimestamp(now, tz).date()
    days = (d_now - d_then).days
    if days <= 0:
        return "今天"
    if days == 1:
        return "昨天"
    if days == 2:
        return "前天"
    if days < 7:
        return f"{_cn(days)}天前"
    if days < 30:
        return f"{_cn(days // 7, True)}週前"
    if days < 365:
        months = max(1, round(days / 30.4))
        if months >= 12:
            return "一年前"
        return f"{_cn(months, True)}個月前"
    years = days // 365
    return f"{_cn(years, True)}年前"


def half_life(importance: int, access_count: int = 0) -> float:
    base = HALF_LIFE_DAYS.get(max(1, min(5, int(importance or 3))), 90.0)
    return base * (1.0 + 0.1 * min(int(access_count or 0), 10))  # 越常想起越不容易淡忘


def recency(created_at: float, now: float, importance: int, access_count: int = 0) -> float:
    age_days = max(0.0, (now - created_at) / 86400.0)
    return 0.5 ** (age_days / half_life(importance, access_count))


# ---------------------------------------------------------------- 說出口的冷卻
SPOKEN_COOLDOWN_DAYS = 3.0      # 真的說出口後幾天內少提（memory.spoken_cooldown_days；0 = 關閉）
SPOKEN_PENALTY = 0.5            # 剛說完時分數乘上這個值，冷卻期間線性回到 1
# 重要度 → 冷卻天數倍率：瑣事講過就更久不提；重要的事冷卻短一點
_COOLDOWN_MULT = {1: 1.35, 2: 1.15, 3: 1.0, 4: 0.7, 5: 0.5}


def cooldown_days(importance, base: float = SPOKEN_COOLDOWN_DAYS) -> float:
    try:
        imp = max(1, min(5, int(importance or 3)))
    except (TypeError, ValueError):
        imp = 3
    return max(0.0, float(base)) * _COOLDOWN_MULT[imp]


def spoken_factor(mem: dict, now: float, base: float = SPOKEN_COOLDOWN_DAYS) -> float:
    """最近幾天已經說出口過的記憶 → 分數打折（1.0 = 不打折）。承諾、健康過敏等受保護的不打折。"""
    try:
        last = float(mem.get("last_spoken_at") or 0.0)
    except (TypeError, ValueError):
        return 1.0
    if last <= 0 or base <= 0 or fuzzy.cooldown_exempt(mem):
        return 1.0
    cd = cooldown_days(mem.get("importance"), base) * 86400.0
    elapsed = now - last
    if cd <= 0 or elapsed >= cd or elapsed < 0:
        return 1.0
    return SPOKEN_PENALTY + (1.0 - SPOKEN_PENALTY) * (elapsed / cd)


# ---------------------------------------------------------------- 回覆有沒有真的提到某條記憶（不呼叫模型）
_CJK_RUN = re.compile(r"[\u3400-\u9fff]+")
_ASCII_WORD = re.compile(r"[a-z0-9]{3,}")
# 太常見、不代表「在講這件事」的雙字
_STOP_BIGRAMS = frozenset((
    "對方 他是 他的 她是 她的 一個 這個 那個 什麼 今天 昨天 現在 因為 所以 然後 就是 覺得 可以 沒有 不是 我們 你們 "
    "他們 自己 時候 一下 有點 喜歡 真的 知道 已經 還是 如果 但是 不過 一直 很多 常常 每天 最近 之前 以後 會去 "
    "有一 一隻 一些 是在 在的 了一 的人 要去 想要 不會 不要").split())


# 籠統的關鍵詞：日常寒暄就會講到，單獨命中不代表在講那條記憶
_GENERIC_KW = frozenset((
    "工作 上班 下班 加班 公司 老闆 同事 學校 上課 考試 作業 朋友 家人 家裡 爸媽 食物 吃飯 午餐 晚餐 早餐 宵夜 "
    "睡覺 休息 天氣 心情 生活 興趣 運動 音樂 電影 遊戲 追劇 旅行 出去 回家 週末 假日 放假 生病 身體 感冒 "
    "壓力 辛苦 開心 難過 累了 好累 咖啡 飲料 手機 網路 東西 事情 問題 "
    "讀書 學習 睡眠 失眠 感情 購物 家鄉 考期 期末 報告 戀愛 健康 減肥 打工 實習 面試 搬家 租屋 通勤 塞車 "
    "下雨 放鬆 聊天 約會 分手 男友 女友 交往 寵物 逛街 買菜 煮飯 洗澡 早睡 熬夜 起床 上學 放學 同學 老師 "
    "室友 薪水 存錢 旅遊 出國 看書 散步 跑步 健身 天冷 天熱 颱風 過年 生日 心事 煩惱 焦慮 情緒 吵架").split())
# 籠統詞的字首若是這些高頻字，不拿來當「記憶用了更具體說法」的佐證（吃飯→吃了拉麵 不算在講同一件事）
_WEAK_HEAD = frozenset("吃上下出回好事東問開心家生身天放早起看買聊")


def _bigrams(text: str) -> set[str]:
    out: set[str] = set()
    for run in _CJK_RUN.findall(text or ""):
        out.update(run[i:i + 2] for i in range(len(run) - 1))
    return out - _STOP_BIGRAMS


def mentioned_in(mem: dict, reply: str) -> bool:
    """輕量啟發式：回覆是否真的用到這條記憶（關鍵詞命中，或內容的雙字/英文詞有相當比例出現在回覆裡）。

    提煉出的關鍵詞常是籠統詞（工作、朋友、食物），一句「工作辛苦了」不代表在講那件事：
    - 英文詞≥3字、中文詞≥3字、或不籠統的中文雙字（珍奶、麻糬）命中：單獨成立。
    - 籠統的中文雙字（_GENERIC_KW）命中：還要有佐證——另一個關鍵詞，或內容裡的非停用、非籠統雙字也出現在回覆，
      或記憶內容沒寫這個籠統詞、卻用了含它字首的具體說法（考試 ↔ 期末考）。
    """
    r = (reply or "").lower()
    if not r.strip():
        return False
    content = str(mem.get("content") or "").lower()
    grams = _bigrams(content)
    weak: set[str] = set()        # 命中但太籠統、需要佐證的雙字關鍵詞
    for kw in mem.get("keywords") or []:
        k = str(kw or "").strip().lower()
        if not k or k not in r:
            continue
        if k.isascii():
            if len(k) >= 3:
                return True
        elif len(k) >= 3:
            return True
        elif len(k) == 2 and k not in _STOP_BIGRAMS:
            if k not in _GENERIC_KW:
                return True
            weak.add(k)
    if weak:
        if len(weak) >= 2:
            return True
        # 佐證要在籠統詞「以外」的地方：先把回覆裡的籠統詞挖掉，免得跨詞雙字（睡眠很→「眠很」）自己佐證自己
        rest = r
        for k in weak:
            rest = rest.replace(k, "|")
        if any(g in rest for g in grams if g not in weak and g not in _GENERIC_KW):
            return True
        # 記憶用的是更具體的說法、關鍵詞是它的概括（考試 ↔「要考期末考」）：
        # 籠統詞本身不在內容裡，但它的字首（多半是動詞/主題字）出現在內容 → 回覆在回應同一件事
        if any(k not in content and k[0] not in _WEAK_HEAD and k[0] in content for k in weak):
            return True
    words = set(_ASCII_WORD.findall(content))
    n = len(grams) + len(words)
    if n == 0:
        return False
    # 英文詞（品牌、名字）很具辨識度，一個抵兩個雙字
    hits = sum(1 for g in grams if g in r) + 2 * sum(1 for w in words if w in r)
    return hits >= 4 or (hits >= min(2, n) and hits / n >= 0.3)


class Retriever:
    HAZE_CACHE_MAX = 4096

    def __init__(self, store: MemoryStore, llm, clock, cfg) -> None:
        self.store, self.llm, self.clock, self.cfg = store, llm, clock, cfg
        # (角色, 記憶 id) → (本地日期, 今天到目前為止最清楚的層級)：同一天只會越想越清楚，不會忽清忽糊
        self._haze: dict[tuple[str, int], tuple[str, str]] = {}

    def _cooldown_base(self) -> float:
        try:
            return float(self.cfg.memory.get("spoken_cooldown_days", SPOKEN_COOLDOWN_DAYS))
        except Exception:
            return SPOKEN_COOLDOWN_DAYS

    def _w(self) -> dict:
        d = {"cos": 0.6, "recency": 0.15, "importance": 0.15, "keyword": 0.1}
        try:
            d.update({k: float(v) for k, v in self.cfg.memory.weights.raw().items()})
        except Exception:
            pass
        return d

    async def search(self, char_id: str, user_id: int, query: str, *, in_guild: bool,
                     k: int | None = None) -> list[dict]:
        """回傳已排序的 meta（含 score），並更新 last_accessed_at。
        單純被檢索到不算「想起一次」（不加 access_count），真的說出口才算（見 MemorySystem.note_spoken）；
        最近幾天已經說出口過的記憶會降權（spoken_factor），免得同一件事連著好幾天一直提。"""
        mcfg = self.cfg.memory
        k = int(k if k is not None else mcfg.get("recall_k", 5))
        min_score = float(mcfg.get("recall_min_score", 0.45))
        metas, mat = self.store.candidates(char_id, user_id, in_guild)
        if not metas or not query.strip() or k <= 0:
            return []
        try:
            qv = normalize((await self.llm.embed([query]))[0])
        except Exception as e:  # embed 失敗就不回憶，不要讓回覆掛掉
            log.warning("recall embed failed: %s", e)
            return []
        if mat.shape[1] != qv.shape[0]:
            log.warning("recall: query dim %d != cache dim %d (run --reembed)", qv.shape[0], mat.shape[1])
            return []
        cos = mat @ qv
        w = self._w()
        now = self.clock.now()
        q = query.lower()
        cd_base = self._cooldown_base()
        scored = []
        for m, c in zip(metas, cos):
            kw = 1.0 if any(kw_.lower() in q for kw_ in m["keywords"] if kw_) else 0.0
            s = (w["cos"] * float(c)
                 + w["recency"] * recency(m["created_at"], now, m["importance"], m["access_count"])
                 + w["importance"] * (m["importance"] / 5.0)
                 + w["keyword"] * kw)
            s *= spoken_factor(m, now, cd_base)
            if s >= min_score:
                scored.append((s, m))
        scored.sort(key=lambda t: t[0], reverse=True)
        top = scored[:k]
        out = []
        for s, m in top:
            d = dict(m)
            d["score"] = s
            out.append(d)
        if out:
            await self.store.record_access(char_id, [m["id"] for m in out])
        return out

    async def recall(self, char_id: str, user_id: int, query: str, *, in_guild: bool,
                     k: int | None = None) -> list[str]:
        hits = await self.search(char_id, user_id, query, in_guild=in_guild, k=k)
        return await self.render(char_id, hits)

    # ---- 模糊的回想
    def _min_score(self) -> float:
        try:
            return float(self.cfg.memory.get("recall_min_score", 0.45))
        except Exception:
            return 0.45

    async def _revised_ids(self, ids: list[int]) -> set[int]:
        """這些記憶裡，哪些是「取代了舊版本」的新版（被更正、被更新過）。查不到就當沒有。"""
        ids = [int(i) for i in ids if i is not None]
        if not ids:
            return set()
        try:
            q = ",".join("?" * len(ids))
            rows = await self.store.db.fetchall(
                f"SELECT DISTINCT superseded_by AS sid FROM memories WHERE superseded_by IN ({q})", ids)
            return {int(r["sid"]) for r in rows if r.get("sid") is not None}
        except Exception:
            log.debug("revised lookup failed", exc_info=True)
            return set()

    async def hazes(self, char_id: str, hits: list[dict], *, remember: bool = True) -> list[fuzzy.Haze]:
        """每條命中今天想起來有多清楚。remember=False 時不寫入當日快取（除錯用）。失敗一律當清楚。"""
        clear = [fuzzy.Haze(fuzzy.CLEAR, 0.0, "") for _ in hits]
        on, strength = fuzzy.read_cfg(self.cfg)
        if not on or not hits:
            return clear
        try:
            now, tz = self.clock.now(), cfg_tz(self.cfg)
            # 先排除一定清楚的，剩下需要的才查「是不是剛更正過」，大多數回合不會多查資料庫
            maybe = [h["id"] for h in hits if not fuzzy.protect_reason(h, now)]
            revised = await self._revised_ids(maybe) if maybe else set()
            day = datetime.fromtimestamp(now, tz).date().isoformat()
            min_score = self._min_score()
            out = []
            for h in hits:
                ret = recency(fuzzy.fresh_ts(h), now, h.get("importance") or 3, h.get("access_count") or 0)
                hz = fuzzy.assess(char_id, h, now, tz, retention=ret, strength=strength, min_score=min_score,
                                  revised=h.get("id") in revised)
                key = (char_id, h.get("id"))
                prev = self._haze.get(key)
                if prev and prev[0] == day and fuzzy.RANK[prev[1]] < fuzzy.RANK[hz.tier]:
                    hz = hz._replace(tier=prev[1], reason=hz.reason + "（今天稍早想起來過）")
                if remember:
                    self._haze[key] = (day, hz.tier)
                out.append(hz)
            if len(self._haze) > self.HAZE_CACHE_MAX:   # 只留今天的
                self._haze = {k: v for k, v in self._haze.items() if v[0] == day}
                if len(self._haze) > self.HAZE_CACHE_MAX:
                    self._haze.clear()
            return out
        except Exception:
            log.debug("haze assessment failed", exc_info=True)
            return clear

    async def render(self, char_id: str, hits: list[dict], *, sharp: bool = False) -> list[str]:
        """命中 → 給提示詞的一行行文字。清楚的跟以前一模一樣；sharp=True（例如對方很難過）一律清楚。"""
        now, tz = self.clock.now(), cfg_tz(self.cfg)
        hz = [fuzzy.Haze(fuzzy.CLEAR, 0.0, "")] * len(hits) if sharp else await self.hazes(char_id, hits)
        out = []
        for h, z in zip(hits, hz):
            exact = relative_time(h["created_at"], now, tz)
            try:
                # 措辭另外雜湊一次（跟決定層級的抖動錯開），同一天講法也固定
                seed = fuzzy.day_seed(char_id, f"{h.get('id')}:wording", now, tz) if z.tier != fuzzy.CLEAR else 0.0
                out.append(fuzzy.render_line(z.tier, h["content"], h["created_at"], now, tz, exact=exact, seed=seed))
            except Exception:
                log.debug("fuzzy render failed", exc_info=True)
                out.append(f"{exact}：{h['content']}")
        return out

    async def haze_report(self, char_id: str, user_id: int, *, limit: int = 20) -> list[str]:
        """除錯用（/debug）：這個人的記憶今天各想得多清楚、為什麼。不算一次想起、不寫當日快取，也不看相關度。"""
        metas, _ = self.store.candidates(char_id, user_id, in_guild=False)
        metas = sorted(metas, key=lambda m: m.get("created_at") or 0)[:max(1, int(limit))]
        hz = await self.hazes(char_id, metas, remember=False)
        label = {fuzzy.CLEAR: "清楚", fuzzy.VAGUE: "大概", fuzzy.FUZZY: "模糊"}
        return [f"#{m['id']} {label[z.tier]} {z.blur:.2f}｜{z.reason or '關閉'}｜"
                f"{'（私密，不顯示）' if m.get('sensitivity') == 'private' else str(m['content'])[:40]}"
                for m, z in zip(metas, hz)]
