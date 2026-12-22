"""混合檢索與相對時間格式化。"""
from __future__ import annotations

import logging
from datetime import datetime

import numpy as np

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
    def __init__(self, store: MemoryStore, llm, clock, cfg) -> None:
        self.store, self.llm, self.clock, self.cfg = store, llm, clock, cfg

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
        now, tz = self.clock.now(), cfg_tz(self.cfg)
        return [f"{relative_time(h['created_at'], now, tz)}：{h['content']}" for h in hits]
