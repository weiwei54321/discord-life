"""混合檢索與相對時間格式化（久遠的小事會想得比較模糊，見 fuzzy.py）。"""
from __future__ import annotations

import logging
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


class Retriever:
    HAZE_CACHE_MAX = 4096

    def __init__(self, store: MemoryStore, llm, clock, cfg) -> None:
        self.store, self.llm, self.clock, self.cfg = store, llm, clock, cfg
        # (角色, 記憶 id) → (本地日期, 今天到目前為止最清楚的層級)：同一天只會越想越清楚，不會忽清忽糊
        self._haze: dict[tuple[str, int], tuple[str, str]] = {}

    def _w(self) -> dict:
        d = {"cos": 0.6, "recency": 0.15, "importance": 0.15, "keyword": 0.1}
        try:
            d.update({k: float(v) for k, v in self.cfg.memory.weights.raw().items()})
        except Exception:
            pass
        return d

    async def search(self, char_id: str, user_id: int, query: str, *, in_guild: bool,
                     k: int | None = None) -> list[dict]:
        """回傳已排序的 meta（含 score），並更新 access。"""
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
        scored = []
        for m, c in zip(metas, cos):
            kw = 1.0 if any(kw_.lower() in q for kw_ in m["keywords"] if kw_) else 0.0
            s = (w["cos"] * float(c)
                 + w["recency"] * recency(m["created_at"], now, m["importance"], m["access_count"])
                 + w["importance"] * (m["importance"] / 5.0)
                 + w["keyword"] * kw)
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
