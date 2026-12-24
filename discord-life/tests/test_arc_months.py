"""學期、季節類劇情弧的月份條件（arcs.months）：一年模擬期中考的次數與月份。"""
import random
from datetime import datetime

from companion.config import load_characters, load_config
from companion.state.arcs import ArcManager, templates
from companion.state.schedule import _tz
from human_helpers import make_char, ts

DAY = 86400.0


def _real(cid):
    return load_characters(load_config())[cid]


async def _simulate_year(db, clock, ch, year=2027):
    """從 1/1 跑 365 天，每天推進一次；回傳每個開始過的弧 (arc_id, 開始的本地日期)。"""
    m = ArcManager(db, clock, lambda s: random.Random(s))
    clock.t = ts(year, 1, 1, 10)
    for _ in range(365):
        await m.advance(ch)
        clock.t += DAY
    rows = await db.fetchall("SELECT arc_id, started_at FROM story_arcs WHERE character_id=? ORDER BY id",
                             (ch["id"] if isinstance(ch, dict) else ch.id,))
    tz = _tz(ch)
    return [(r["arc_id"], datetime.fromtimestamp(r["started_at"], tz).date()) for r in rows]


def test_months_parsed():
    ch = make_char(arcs=[{"id": "a", "months": [4, "11", 13, "x"], "phases": [{"text": "x"}]},
                         {"id": "b", "phases": [{"text": "y"}]}])
    by = {t["id"]: t for t in templates(ch)}
    assert by["a"]["months"] == [4, 11]          # 不合法的月份被濾掉
    assert by["b"]["months"] == []               # 沒寫 = 不限


async def test_arc_only_starts_in_listed_months(db, clock):
    ch = make_char(arcs=[{"id": "exam", "prob_per_week": 7.0, "cooldown_days": 0, "months": [4],
                          "phases": [{"text": "考試", "days": 1}]}])
    starts = await _simulate_year(db, clock, ch)
    assert starts and all(d.month == 4 for _, d in starts)


async def test_ahqing_midterms_at_most_twice_a_year_in_right_months(db, clock):
    ch = _real("ahqing")
    mid = {t["id"]: t for t in templates(ch)}["midterms"]
    assert sorted(mid["months"]) == [4, 11]
    starts = await _simulate_year(db, clock, ch)
    exams = [d for a, d in starts if a == "midterms"]
    assert len(exams) <= 2
    assert all(d.month in (4, 11) for d in exams)
    assert len({d.month for d in exams}) == len(exams)     # 同一個月不會考兩次


async def test_ahqing_midterms_over_several_years(tmp_path, clock):
    """換不同年份（種子不同）也都 ≤2 次、落在 4/11 月；而且多數年份至少考一次。"""
    from companion.db import DB
    ch = _real("ahqing")
    counts = []
    for y in range(2027, 2035):
        d = await DB.open(str(tmp_path / f"y{y}.db"))
        starts = await _simulate_year(d, clock, ch, year=y)
        exams = [x for a, x in starts if a == "midterms"]
        assert len(exams) <= 2 and all(x.month in (4, 11) for x in exams), (y, exams)
        counts.append(len(exams))
        await d.close()
    assert sum(counts) >= 1.5 * len(counts), counts     # 多數年份兩次都考得到


def test_semester_arcs_and_events_have_months():
    chars = load_characters(load_config())
    boyu = {t["id"]: t for t in templates(chars["boyu"])}
    assert 7 not in boyu["thesis_crunch"]["months"] and 8 not in boyu["thesis_crunch"]["months"]
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "characters"
    lib = {e["id"]: e for e in yaml.safe_load((root / "_events.yaml").read_text(encoding="utf-8"))["events"]}
    for eid in ("exam_failed", "exam_good", "exam_cramming", "group_project_slacker", "class_cancelled"):
        assert 7 not in lib[eid]["months"] and 8 not in lib[eid]["months"], eid
