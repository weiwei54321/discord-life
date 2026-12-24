"""角色之間的背景交集：同一天、同一件事，兩個人都知道（characters/_crossovers.yaml）。

不呼叫模型，也不讓角色互相傳訊息：只用「日期」當種子抽，所以每個角色各自算也會得到同一份結果。
內容全部來自事先寫好的檔案，不含任何使用者的事。

事件可以有 `details`（選填）：槽位名稱 → 候選值清單（或單一字串）。用「事件 id + 日期」當固定種子
各挑一個，所以兩個角色、隔天再問都會抽到一樣的細節；被追問時照這些講，就不會各自臨場亂編對不上。

事件也可以有 `after`（選填）：前置交集的 id 與天數，例如還便當盒要先收過晚餐，見 pick_for_day。

事件也可以有 `cooldown_days`（選填）：前 N 天內這件事的骰子擲中過（不管最後有沒有排上），今天就不算。
只看「日期種子」重算的骰子，不用存檔，每個角色、每次重跑都一樣。

事件也可以有 `variants`（選填）：角色 id → 其他說法清單。同一天所有角色抽「同一個序號」，
所以第 2 種說法對第 2 種說法（細節不會一個說雞排、一個說鹹酥雞）。見 pick_text。
"""
from __future__ import annotations

import random
from datetime import date as _date, timedelta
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


def _after_spec(ev: dict) -> tuple[str, int] | None:
    """前置條件：`after: {id: 某交集, within_days: N}`（或 `after: 某交集` + `within_days`）。沒有 → None。"""
    a = ev.get("after")
    if not a:
        return None
    if isinstance(a, dict):
        aid, n = a.get("id"), a.get("within_days", ev.get("within_days", 3))
    else:
        aid, n = a, ev.get("within_days", 3)
    try:
        return (str(aid), max(1, int(n))) if aid else None
    except (TypeError, ValueError):
        return None


def _cooldown(ev: dict) -> int:
    try:
        return max(0, int(ev.get("cooldown_days") or 0))
    except (TypeError, ValueError):
        return 0


def _raw_rolled(library: list[dict], date_str: str, rng_factory, day_ok, rate: float,
                memo: dict | None = None) -> list[dict]:
    """這一天骰子擲中的交集（還沒看冷卻、已洗牌）。每筆都抽，條件不影響其他事件的結果。"""
    key = ("raw", date_str)
    if memo is not None and key in memo:
        return memo[key]
    rng = rng_factory(f"crossover:{date_str}")
    d = _date.fromisoformat(date_str)
    rolled = []
    for ev in library:
        r = rng.random()
        if r < float(ev.get("prob", 0.04)) * rate and day_ok(ev, d):
            rolled.append(ev)
    rng.shuffle(rolled)
    if memo is not None:
        memo[key] = rolled
    return rolled


def _rolled(library: list[dict], date_str: str, rng_factory, day_ok, rate: float,
            memo: dict | None = None) -> list[dict]:
    """這一天擲中、而且不在冷卻中的交集（順序同 _raw_rolled）。
    冷卻只看前幾天的「原始骰子」（不遞迴看那幾天最後排了什麼），所以不會一路往回查到很久以前。"""
    memo = {} if memo is None else memo
    d = _date.fromisoformat(date_str)
    out = []
    for ev in _raw_rolled(library, date_str, rng_factory, day_ok, rate, memo):
        n = _cooldown(ev)
        if n and any(e is ev for k in range(1, n + 1)
                     for e in _raw_rolled(library, (d - timedelta(days=k)).isoformat(), rng_factory, day_ok, rate, memo)):
            continue
        out.append(ev)
    return out


def pick_for_day(library: list[dict], date_str: str, rng_factory, day_ok, rate: float = 1.0,
                 _memo: dict | None = None) -> list[tuple[dict, Any]]:
    """這一天發生的交集：[(事件, 這件事專用的 rng)]。每個角色一天最多一件。所有角色算出來都一樣。

    有 `after` 的事件（例如「還便當盒」要先「送晚餐」）：沒有前置的事件先排，它們只看當天的骰子；
    有前置的再補空位，而且要在前 N 天內真的發生過前置事件、且那之後還沒發生過自己，才算數。
    往前查的日子也用同一套日期種子重算，所以每個角色、每次算都一致（不用存檔）。"""
    memo = {} if _memo is None else _memo
    key = ("full", date_str)
    if key in memo:
        return memo[key]
    rolled = _rolled(library, date_str, rng_factory, day_ok, rate, memo)
    used: set[str] = set()
    picked: list[dict] = []
    for ev in [e for e in rolled if not _after_spec(e)] + [e for e in rolled if _after_spec(e)]:
        who = {str(c) for c in ev["texts"]}
        if who & used:
            continue
        spec = _after_spec(ev)
        if spec and not _after_ok(library, ev, spec, date_str, rng_factory, day_ok, rate, memo):
            continue
        used |= who
        picked.append(ev)
    out = [(ev, rng_factory(f"crossover:{date_str}:{ev['id']}")) for ev in picked]
    memo[key] = out
    return out


def _base_ids(library, date_str, rng_factory, day_ok, rate, memo) -> set[str]:
    """這一天「沒有前置條件」的交集裡實際發生的 id（不需要往前查，純看當天骰子）。"""
    key = ("base", date_str)
    if key not in memo:
        used: set[str] = set()
        ids: set[str] = set()
        for ev in _rolled(library, date_str, rng_factory, day_ok, rate, memo):
            if _after_spec(ev):
                continue
            who = {str(c) for c in ev["texts"]}
            if who & used:
                continue
            used |= who
            ids.add(str(ev["id"]))
        memo[key] = ids
    return memo[key]


def _after_ok(library, ev, spec, date_str, rng_factory, day_ok, rate, memo) -> bool:
    """前 N 天內最近一次前置事件之後，自己還沒發生過 → True。"""
    return after_source_date(library, ev, date_str, rng_factory, day_ok, rate, memo) is not None


def after_source_date(library, ev, date_str, rng_factory, day_ok, rate: float = 1.0,
                      memo: dict | None = None) -> str | None:
    """有 `after` 的事件：成立時回傳前置事件發生的那天（ISO 日期），不成立或沒有 after → None。
    Scheduler 用它確認前置那天的事沒有因為有人生病被拿掉（拿掉了，後續的事也不該發生）。"""
    spec = _after_spec(ev)
    if not spec:
        return None
    memo = {} if memo is None else memo
    aid, n = spec
    d = _date.fromisoformat(date_str)
    for k in range(1, n + 1):
        ds = (d - timedelta(days=k)).isoformat()
        if aid in _base_ids(library, ds, rng_factory, day_ok, rate, memo):
            # 前置那天之後（不含今天）自己有沒有已經發生過：往前查的日子更早，遞迴一定會停
            for j in range(1, k):
                dj = (d - timedelta(days=j)).isoformat()
                if any(e["id"] == ev["id"] for e, _r in pick_for_day(library, dj, rng_factory, day_ok, rate, memo)):
                    return None
            return ds
    return None


def pick_text(ev: dict, cid: str, date_str: str, rng_factory) -> str:
    """角色 cid 這天對這件事的說法：texts 是第 0 種，variants[cid] 依序是第 1、2… 種。
    序號用「事件 id + 日期」當種子，所有角色抽到同一個序號；某個角色的說法比較少時就取餘數。"""
    base = str((ev.get("texts") or {}).get(cid) or "")
    var = ev.get("variants")
    extra = [str(v) for v in (var.get(cid) or [])] if isinstance(var, dict) and isinstance(var.get(cid), list) else []
    pool = [base] + [v for v in extra if v]
    if len(pool) == 1:
        return base
    longest = max([1] + [1 + len(v) for v in var.values() if isinstance(v, list)])
    idx = int(rng_factory(f"crossover-text:{ev.get('id')}:{date_str}").random() * longest)
    return pool[idx % len(pool)]


def pick_details(ev: dict, date_str: str) -> list[tuple[str, str]]:
    """這件事當天的共享細節：[(槽位, 值)]，依 yaml 的槽位順序。

    種子只看事件 id 與日期（不用全域 rng、也不用角色 id），每個角色、每次呼叫都一樣。
    沒有 details 或格式不對 → 空清單（舊格式照常運作）。"""
    det = ev.get("details")
    if not isinstance(det, dict) or not det:
        return []
    rng = random.Random(f"crossover-details:{ev.get('id')}:{date_str}")
    out = []
    for slot, cands in det.items():
        if isinstance(cands, (list, tuple)):
            pool = [str(c).strip() for c in cands if c is not None and str(c).strip()]
        else:
            pool = [str(cands).strip()] if cands is not None and str(cands).strip() else []
        r = rng.random()              # 每個槽位都抽一次，某個槽位空掉不影響其他槽位的結果
        if pool:
            out.append((str(slot), pool[int(r * len(pool))]))
    return out


_TIME_SLOT_WORDS = ("時間", "幾點", "時刻")


def _is_time_slot(slot: str) -> bool:
    """這個槽位是不是在講「事情發生的時間」。"""
    return any(w in str(slot) for w in _TIME_SLOT_WORDS)


def _hhmm(h: float) -> str:
    m = int(round(float(h) * 60)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def details_note(ev: dict, date_str: str, at_hour: float | None = None) -> str:
    """寫進提示詞的細節說明（接在角色自己那句說法後面）。

    事件沒寫 details → 空字串（舊格式的提示詞跟以前一模一樣）；有的話再補上兩邊一樣的開始時間。
    details 自己就有時間類槽位（槽位名稱含「時間／幾點／時刻」）時不補，免得兩個時間打架。"""
    pairs = pick_details(ev, date_str)
    if not pairs:
        return ""
    if at_hour is not None and not any(_is_time_slot(k) for k, _ in pairs):
        pairs = [("大約時間", _hhmm(at_hour))] + pairs
    body = "；".join(f"{k}：{v}" for k, v in pairs)
    return (f"（這件事一起經歷的人都記得的細節——{body}。被問到可以照這些講；"
            "這裡沒寫到的就說不記得或沒注意，不要自己編）")
