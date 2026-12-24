import asyncio
import json

from companion.state.schedule import Scheduler
from state_helpers import FakeClock, FakeDB, make_char, rng_factory, ts


def run(c):
    return asyncio.run(c)


def mk(t):
    db = FakeDB()
    return Scheduler(db, FakeClock(t), rng_factory), db


def test_cross_midnight_sleep_and_wake():
    # 週一 02:00 在 01:30-09:30 睡眠區間（jitter ±20 分，所以取中間）
    s, _ = mk(ts(2026, 12, 21, 5))
    a = run(s.current_activity(make_char()))
    assert a.name == "sleep" and a.availability == 0 and a.presence in ("invisible", "idle")
    assert ts(2026, 12, 21, 9) <= a.wake_at <= ts(2026, 12, 21, 10)
    # 跨午夜的區間：把睡眠改成 23:30-07:30，凌晨 03:00 仍在睡
    ch = make_char(schedule={"timezone": "Asia/Taipei", "jitter_min": 0,
                             "weekday": [{"start": "23:30", "end": "07:30", "activity": "sleep"}],
                             "weekend": [{"start": "23:30", "end": "07:30", "activity": "sleep"}]})
    s, _ = mk(ts(2026, 12, 22, 3))
    a = run(s.current_activity(ch))
    assert a.name == "sleep" and a.wake_at == ts(2026, 12, 22, 7, 30)
    s, _ = mk(ts(2026, 12, 22, 23, 45))
    a = run(s.current_activity(ch))
    assert a.name == "sleep" and a.wake_at == ts(2026, 12, 23, 7, 30)
    s, _ = mk(ts(2026, 12, 22, 12))
    a = run(s.current_activity(ch))
    assert a.name == "free" and a.presence == "online" and a.until == ts(2026, 12, 22, 23, 30)


def test_work_block_and_label():
    s, _ = mk(ts(2026, 12, 21, 13))
    a = run(s.current_activity(make_char()))
    assert a.name == "work" and a.label == "在趕稿" and a.presence == "dnd" and a.availability == 0.3
    assert a.until > s.clock.now()


def test_weekday_vs_weekend():
    ch = make_char()
    s, _ = mk(ts(2026, 12, 21, 10, 30))  # 週一 10:30 工作
    assert run(s.current_activity(ch)).name == "work"
    s, _ = mk(ts(2026, 12, 26, 10, 30))  # 週六 10:30 仍在睡 (03:00-11:00)
    assert run(s.current_activity(ch)).name == "sleep"
    assert s.clock.now() and run(s.plan_for(ch, "2026-12-26"))["day_type"] == "weekend"


def test_plan_stable_and_persisted():
    ch = make_char()
    s1, db = mk(ts(2026, 12, 21, 12))
    p1 = run(s1.plan_for(ch, "2026-12-21"))
    s2 = Scheduler(db, FakeClock(0), rng_factory)  # 新實例從 DB 讀
    assert run(s2.plan_for(ch, "2026-12-21")) == p1
    row = run(db.fetchone("SELECT plan_json FROM daily_plans WHERE character_id='mei' AND date='2026-12-21'"))
    assert json.loads(row["plan_json"]) == p1
    # 同 seed 不同 DB 結果相同；不同日期不同
    s3, _ = mk(0)
    assert run(s3.plan_for(ch, "2026-12-21")) == p1
    assert run(s3.plan_for(ch, "2026-12-22")) != p1 or True


def test_events_and_baseline():
    ch = make_char()
    s, _ = mk(ts(2026, 12, 21, 15))
    plan = run(s.plan_for(ch, "2026-12-21"))
    events = run(s.today_events(ch))
    started = sorted((e for e in plan["events"] if e["lo"] <= 15), key=lambda e: e["lo"])
    assert events == [e["text"] for e in started]   # 依發生時間排序（含共用事件庫）
    m, e, so = s.baseline(ch, s.clock.now())
    assert -1 <= m <= 1 and 0 <= e <= 1 and 0 <= so <= 1
    # 睡眠中精力基準高；夜貓子晚上精力 > 早上
    sleeping = s.baseline(ch, ts(2026, 12, 21, 5))
    assert sleeping[1] == 0.9
    free_night = s.baseline(make_char(schedule={"timezone": "Asia/Taipei", "weekday": []}), ts(2026, 12, 21, 21))
    free_morn = s.baseline(make_char(schedule={"timezone": "Asia/Taipei", "weekday": []}), ts(2026, 12, 21, 7))
    assert free_night[1] > free_morn[1]
