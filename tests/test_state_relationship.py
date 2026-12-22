import asyncio

from companion.state.relationship import RelationshipStore
from companion.types import Appraisal
from state_helpers import FakeClock, FakeDB, make_char, ts


def run(c):
    return asyncio.run(c)


def mk():
    db = FakeDB()
    clock = FakeClock(ts(2026, 12, 21, 12))
    return RelationshipStore(db, clock), clock, db


def test_create_and_interaction():
    store, clock, _ = mk()
    ch = make_char()
    rel = run(store.get("mei", 1))
    assert rel.stage == "stranger" and rel.msg_count == 0
    rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=1)))
    assert rel.msg_count == 1 and rel.affection > 20 and rel.last_interaction_at == clock.now()
    assert run(store.get("mei", 1)).msg_count == 1


def test_daily_cap_and_reset():
    store, clock, _ = mk()
    ch = make_char()
    for _ in range(200):
        rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=2)))
    assert abs(rel.affection - 20 - 3.0) < 1e-6
    assert rel.trust - 20 <= 1.5 + 1e-6 and rel.familiarity - 5 <= 2.0 + 1e-6
    clock.advance(24 * 3600)
    rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=2)))
    assert rel.affection > 23.0
    # 負向同樣有上限
    for _ in range(100):
        rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=-2)))
    assert rel.affection >= 23.0 + 0 - 3.0 - 1.1


def test_longing_growth_reset_attachment():
    def longing_after(att, hours):
        store, clock, _ = mk()
        ch = make_char(temperament={"attachment": att})
        run(store.get("mei", 1))
        run(store.on_interaction(ch, 1, Appraisal()))
        clock.advance(hours * 3600)
        return run(store.update_longing(ch, 1)).longing
    a, s, v = longing_after("anxious", 24), longing_after("secure", 24), longing_after("avoidant", 24)
    assert a > s > v > 0
    assert longing_after("secure", 48) > s
    assert longing_after("secure", 100000) <= 1.0
    store, clock, _ = mk()
    ch = make_char()
    run(store.on_interaction(ch, 1, Appraisal()))
    clock.advance(30 * 3600)
    assert run(store.update_longing(ch, 1)).longing > 0.1
    assert run(store.on_interaction(ch, 1, Appraisal())).longing == 0.0


def test_stage_dm_and_describe():
    store, clock, db = mk()
    ch = make_char()
    rel = run(store.get("mei", 1))
    rel.affection, rel.trust, rel.familiarity = 70, 60, 50
    assert store.compute_stage(ch, rel) == "close"
    rel.affection, rel.familiarity = 36, 17
    assert store.compute_stage(make_char(stance="高冷"), rel) == "stranger"
    assert store.compute_stage(ch, rel) == "acquaintance"
    assert run(store.users_with_dm("mei")) == []
    run(store.set_dm_channel("mei", 1, 999))
    lst = run(store.users_with_dm("mei"))
    assert len(lst) == 1 and lst[0].dm_channel_id == 999
    rel.longing, rel.stage = 0.8, "close"
    d = store.describe(ch, rel)
    assert "想他" in d and not any(c.isdigit() for c in d)
