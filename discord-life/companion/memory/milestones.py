"""共同回憶：認識滿 30／100 天…時，挑幾件「跟這個人」聊過的事給角色寫成一段話。不呼叫模型。

只取這個使用者自己的記憶與這段關係的週回憶錄；隱私類（健康、感情、財務…）與難過的事不挑，
免得在開心的日子突然提起。
"""
from __future__ import annotations

from datetime import datetime

DEFAULT_DAYS = (30, 100, 200, 300, 500, 1000)
MIN_ITEMS = 2
_SAD = ("難過", "傷心", "生氣", "焦慮", "沮喪", "害怕", "痛苦", "憤怒", "失望", "委屈", "壓力", "悲傷", "崩潰", "煩")
_CAT_BONUS = {"event": 1.5, "joke": 1.5, "promise": 1.0, "preference": 0.3, "fact": 0.0}


def milestone_days(cfg) -> tuple[int, ...]:
    """config 的 behavior.milestone_days；沒寫用預設，寫成空清單 = 只過週年。"""
    try:
        v = cfg.get("behavior").get("milestone_days", None)
    except Exception:
        v = None
    if v is None:
        return DEFAULT_DAYS
    out = set()
    for x in v if isinstance(v, (list, tuple)) else [v]:
        try:
            if int(x) > 0:
                out.add(int(x))
        except (TypeError, ValueError):
            continue
    return tuple(sorted(out))


def _when(t: float, first: float, now: float, tz) -> str:
    if now - t < 7 * 86400:
        return "最近"
    if t - first < max(3 * 86400, 0.12 * (now - first)):
        return "剛認識那陣子"
    d, n = datetime.fromtimestamp(t, tz), datetime.fromtimestamp(now, tz)
    return f"{d.month} 月的時候" if d.year == n.year else f"{d.year} 年 {d.month} 月"


def pick(rows: list[dict], limit: int = 6) -> list[dict]:
    """把整段時間切成三份，每份挑最值得提的，避免全是最近的事。"""
    if not rows:
        return []
    def score(r):
        return (float(r.get("importance") or 0) + _CAT_BONUS.get(r.get("category"), 0.0)
                + min(1.0, 0.2 * float(r.get("access_count") or 0)))
    t0, t1 = rows[0]["created_at"], rows[-1]["created_at"]
    span = max(1.0, t1 - t0)
    buckets: list[list[dict]] = [[], [], []]
    for r in rows:
        buckets[min(2, int(3 * (r["created_at"] - t0) / span))].append(r)
    for b in buckets:
        b.sort(key=score, reverse=True)
    out: list[dict] = []
    while len(out) < limit and any(buckets):
        for b in buckets:
            if b and len(out) < limit:
                out.append(b.pop(0))
    return sorted(out, key=lambda r: r["created_at"])


async def gather(db, char_id: str, user_id: int, *, first: float, now: float, tz) -> list[str]:
    """給提示詞用的共同回憶（由舊到新）；聊過的事太少就回空清單。"""
    rows = await db.fetchall(
        "SELECT content, category, importance, emotion, created_at, access_count FROM memories "
        "WHERE character_id=? AND subject_user_id=? AND superseded_by IS NULL AND sensitivity='normal' "
        "AND category IN ('event','joke','promise','preference','fact') AND importance>=2 "
        "ORDER BY created_at, id", (char_id, user_id))
    rows = [dict(r) for r in rows if r["created_at"] and not any(w in (r["emotion"] or "") for w in _SAD)]
    items = [f"{_when(r['created_at'], first, now, tz)}：{r['content']}" for r in pick(rows)]
    if len(items) < MIN_ITEMS:
        return []
    memoirs = await db.fetchall(
        "SELECT start_at, content FROM diaries WHERE character_id=? AND user_id=? AND period='week' "
        "ORDER BY start_at", (char_id, user_id))
    for m in ([memoirs[0], memoirs[-1]] if len(memoirs) > 1 else memoirs):
        items.append(f"{_when(m['start_at'], first, now, tz)}你自己寫下的感想：{(m['content'] or '')[:160]}")
    return items
