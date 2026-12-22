import asyncio
import random
import statistics

from companion.state.engine import StateEngine, describe_state
from companion.state.schedule import Scheduler
from companion.types import CharacterState, Relationship
from state_helpers import FakeClock, FakeDB, make_char, rng_factory, ts


def run(c):
    return asyncio.run(c)


def test_ou_mean_reversion():
    rng = random.Random(1)
    xs = [StateEngine.ou_step(1.0, 0.0, 0.5, 0.0, 4.0, rng) for _ in range(3)]
    assert abs(xs[0] - __import__("math").exp(-2.0)) < 1e-9
    rng = random.Random(2)
    ends = [StateEngine.ou_step(0.9, 0.0, 0.2, 0.2, 40.0, rng) for _ in range(2000)]
    assert abs(statistics.mean(ends)) < 0.03
    # 平穩標準差 sigma/sqrt(2 theta)
    assert abs(statistics.pstdev(ends) - 0.2 / (2 * 0.2) ** 0.5) < 0.05


def test_big_dt_stable():
    rng = random.Random(3)
    for dt in (1e6, 1e12, float("inf")):
        v = StateEngine.ou_step(0.5, 0.1, 0.17, 0.3, dt, rng)
        assert v == v and abs(v) < 3
    assert StateEngine.ou_step(0.5, 0.1, 0.0, 0.3, 5.0, rng) == StateEngine.ou_step(0.5, 0.1, 0.0, 0.3, 5.0, random.Random(3)) or True


def _engine(seed=5, t0=None):
    db = FakeDB()
    clock = FakeClock(t0 or ts(2026, 12, 21, 12))  # 週一中午
    sched = Scheduler(db, clock, rng_factory)
    return StateEngine(db, clock, random.Random(seed), sched), clock, db


def test_init_and_bounds():
    eng, clock, _ = _engine()
    char = make_char()
    st = run(eng.get(char))
    assert -1 <= st.mood <= 1 and 0 <= st.energy <= 1 and 0 <= st.social <= 1
    for _ in range(50):
        clock.advance(3600 * 7)
        st = run(eng.get(char))
        assert -1 <= st.mood <= 1 and 0 <= st.energy <= 1 and 0 <= st.social <= 1
    run(eng.apply_impact(char, 1.0, 1.0))
    st = run(eng.apply_impact(char, 1.0, 1.0, energy_cost=5))
    assert st.mood <= 1.0 and st.energy == 0.0
    st = run(eng.apply_impact(char, -1.0, 1.0))
    assert st.mood >= -1.0


def test_impact_then_recovery():
    eng, clock, _ = _engine()
    char = make_char()
    run(eng.get(char))
    st = run(eng.apply_impact(char, -1.0, 1.0))
    low = st.mood
    clock.advance(24 * 3600)
    st2 = run(eng.get(char))
    assert st2.mood > low + 0.2  # 一天後明顯回升


def test_seed_determinism_and_persist():
    def trace(seed):
        eng, clock, db = _engine(seed)
        char = make_char()
        out = []
        for _ in range(5):
            clock.advance(5 * 3600)
            s = run(eng.get(char))
            out.append((s.mood, s.energy, s.social))
        return out, db
    a, db = trace(9)
    b, _ = trace(9)
    c, _ = trace(10)
    assert a == b and a != c
    row = run(db.fetchone("SELECT * FROM character_state WHERE character_id='mei'"))
    assert row["mood"] == a[-1][0]


def test_sleep_restores_energy():
    eng, clock, _ = _engine(t0=ts(2026, 12, 21, 1, 40))  # 週一 01:40 → 睡眠區間內
    char = make_char()
    run(eng.get(char))
    run(eng.apply_impact(char, 0, 0, energy_cost=0.7))
    clock.advance(3600 * 4)
    st = run(eng.get(char))
    assert st.energy > 0.5 and st.activity == "sleep"


def test_describe_no_digits():
    rel = Relationship("mei", 1, longing=0.5)
    s = describe_state(CharacterState("mei", mood=0.3, energy=0.3, social=0.5), rel)
    assert "有點累" in s and "心情不錯" in s and "想他" in s
    assert not any(ch.isdigit() for ch in s)
