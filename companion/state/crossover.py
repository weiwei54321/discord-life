"""角色之間的背景交集：同一天、同一件事，兩個人都知道（characters/_crossovers.yaml）。

不呼叫模型，也不讓角色互相傳訊息：只用「日期」當種子抽，所以每個角色各自算也會得到同一份結果。
內容全部來自事先寫好的檔案，不含任何使用者的事。
"""
from __future__ import annotations

from datetime import date as _date
from pathlib import Path
from typing import Any

import yaml

_CACHE: dict[str, tuple[float, list[dict]]] = {}


def load_crossovers(path) -> list[dict]:
    """讀 _crossovers.yaml；讀不到或格式錯的項目直接略過。依 mtime 快取。"""
    try:
        p = Path(path)
        mtime = p.stat().st_mtime
    except Exception:
        return []
    hit = _CACHE.get(str(p))
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = yaml.load(p.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    except Exception:
        return []
    out = []
    for ev in (data.get("events") if isinstance(data, dict) else data) or []:
        if isinstance(ev, dict) and ev.get("id") and isinstance(ev.get("texts"), dict) and len(ev["texts"]) >= 2:
            out.append(ev)
    _CACHE[str(p)] = (mtime, out)
    return out


def pick_for_day(library: list[dict], date_str: str, rng_factory, day_ok, rate: float = 1.0) -> list[tuple[dict, Any]]:
    """這一天發生的交集：[(事件, 這件事專用的 rng)]。每個角色一天最多一件。所有角色算出來都一樣。"""
    rng = rng_factory(f"crossover:{date_str}")
    d = _date.fromisoformat(date_str)
    rolled = []
    for ev in library:
        r = rng.random()              # 每筆都抽，條件不影響其他事件的結果
        if r < float(ev.get("prob", 0.04)) * rate and day_ok(ev, d):
            rolled.append(ev)
    rng.shuffle(rolled)
    used: set[str] = set()
    out = []
    for ev in rolled:
        who = {str(c) for c in ev["texts"]}
        if who & used:
            continue
        used |= who
        out.append((ev, rng_factory(f"crossover:{date_str}:{ev['id']}")))
    return out
