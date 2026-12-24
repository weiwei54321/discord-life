"""v7 細部狀態（餓/睏/不舒服/壓力/焦慮/煩躁/興奮/寂寞/無聊/專注）：動態、持久化、對行為的影響。"""
import asyncio
import random
from types import SimpleNamespace as NS

from companion.behavior import decide
from companion.llm_params import derive_params
from companion.pipeline import _typing_state
from companion.state.engine import EXTRA_DIMS, StateEngine, describe_state, interaction_deltas, notable_states
from companion.state.schedule import Scheduler
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship
from state_helpers import FakeClock, FakeDB, make_char, rng_factory, ts


def run(c):
    return asyncio.run(c)


def _char(**over):
    sch = {
        "timezone": "Asia/Taipei", "jitter_min": 0, "meals": ["07:00", "12:00", "19:00"],
        "weekday": [
            {"start": "01:30", "end": "09:30", "activity": "sleep"},
            {"start": "10:00", "end": "17:00", "activity": "work", "availability": 0.3},
        ],
        "weekend": [{"start": "03:00", "end": "11:00", "activity": "sleep"}],
    }
    temp = {"mood_baseline": 0.2, "mood_volatility": 0.0, "mood_recovery_hours": 6, "sociability": 0.6}
    return make_char(schedule=sch, temperament=temp, **over)


def _engine(t0, effects=None, extra_col=True, seed=3):
    db = FakeDB()
    if extra_col:
        db.c.execute("ALTER TABLE character_state ADD COLUMN extra_json TEXT")
    clock = FakeClock(t0)
    sched = Scheduler(db, clock, rng_factory)
    sched.event_effects = effects or (lambda char, at: {})     # 測試不吃隨機生活事件
    return StateEngine(db, clock, random.Random(seed), sched), clock, db


def _walk(eng, clock, char, until, step=1800):
    st = run(eng.get(char))
    while clock.t + step <= until:
        clock.advance(step)
        st = run(eng.get(char))
    return st


# ------------------------------------------------------------------ 動態
def test_hunger_rises_then_drops_after_meal():
    char = _char()
    eng, clock, _ = _engine(ts(2026, 12, 21, 12, 30))       # 週一，剛吃完午餐
    early = _walk(eng, clock, char, ts(2026, 12, 21, 13, 30)).hunger
    late = _walk(eng, clock, char, ts(2026, 12, 21, 18, 45)).hunger
    assert late > early + 0.2 and late > 0.55
    after = _walk(eng, clock, char, ts(2026, 12, 21, 20, 0)).hunger
    assert after < late - 0.25


def test_sleepiness_high_before_bed_low_after_waking():
    char = _char()
    eng, clock, _ = _engine(ts(2026, 12, 21, 18, 0))
    evening = _walk(eng, clock, char, ts(2026, 12, 21, 20, 0)).sleepiness
    night = _walk(eng, clock, char, ts(2026, 12, 22, 1, 15)).sleepiness
    assert night > 0.55 and night > evening + 0.2
    morning = _walk(eng, clock, char, ts(2026, 12, 22, 10, 30))
    assert morning.sleepiness < 0.2 and morning.activity == "work"
    assert morning.focus > 0.4          # 上班時專注


def test_sickness_from_event_recovers_slowly():
    start, end = ts(2026, 12, 21, 10, 0), ts(2026, 12, 21, 20, 0)
    eng, clock, _ = _engine(ts(2026, 12, 21, 8, 0),
                            effects=lambda c, at: {"sickness": 0.7, "mood": -0.3} if start <= at < end else {})
    char = _char()
    assert run(eng.get(char)).sickness < 0.05
    sick = _walk(eng, clock, char, end - 1800).sickness
    assert sick > 0.55
    later = _walk(eng, clock, char, end + 6 * 3600).sickness
    assert 0.3 < later < sick              # 事件結束 6 小時還沒好
    week = _walk(eng, clock, char, end + 3 * 86400, step=6 * 3600).sickness
    assert week < 0.15


def test_busy_vs_free_stress_boredom():
    char = _char()
    eng, clock, _ = _engine(ts(2026, 12, 21, 10, 0))
    work = _walk(eng, clock, char, ts(2026, 12, 21, 16, 30))
    free = _walk(eng, clock, char, ts(2026, 12, 21, 23, 30))
    assert work.stress > free.stress
    assert free.boredom > work.boredom and free.focus < work.focus


def test_baseline_all_has_every_dim_and_bounds():
    char = _char()
    eng, clock, _ = _engine(ts(2026, 12, 21, 12, 0))
    run(eng.get(char))
    mu = eng.baseline_all(char, clock.t)
    assert set(mu) == {"mood", "energy", "social", *EXTRA_DIMS}
    assert all(0.0 <= mu[k] <= 1.0 for k in EXTRA_DIMS)


def test_event_effect_on_new_dims_only_added_for_extras():
    char = _char()
    eng, clock, _ = _engine(ts(2026, 12, 21, 20, 0))
    run(eng.get(char))
    base = eng.extra_baseline(char, clock.t)
    eng.sched.event_effects = lambda c, at: {"excitement": 0.5, "mood": 0.5}
    bumped = eng.extra_baseline(char, clock.t)
    assert abs(bumped["excitement"] - min(1.0, base["excitement"] + 0.5)) < 1e-9
    assert bumped["hunger"] == base["hunger"]


# ------------------------------------------------------------------ 持久化
def test_persistence_round_trip():
    char = _char()
    eng, clock, db = _engine(ts(2026, 12, 21, 20, 0))
    run(eng.get(char))
    st = run(eng.apply_interaction(char, Appraisal(directed_hostility=1.0)))
    eng2 = StateEngine(db, clock, random.Random(99), eng.sched)
    st2 = run(eng2.get(char))
    for k in EXTRA_DIMS:
        assert abs(getattr(st2, k) - getattr(st, k)) < 1e-3, k
    row = run(db.fetchone("SELECT extra_json FROM character_state WHERE character_id='mei'"))
    assert row["extra_json"] and "irritability" in row["extra_json"]


def test_old_row_with_null_extra_json_loads_from_baseline():
    char = _char()
    eng, clock, db = _engine(ts(2026, 12, 21, 20, 0))
    run(db.execute("INSERT INTO character_state(character_id, mood, energy, social, last_tick_at, activity, extra_json)"
                   " VALUES ('mei', 0.1, 0.6, 0.5, ?, 'free', NULL)", (clock.t,)))
    st = run(eng.get(char))
    mu = eng.extra_baseline(char, clock.t)
    for k in EXTRA_DIMS:
        assert abs(getattr(st, k) - mu[k]) < 1e-9
    assert st.mood == 0.1
    clock.advance(3600)
    st = run(eng.get(char))
    assert all(0.0 <= getattr(st, k) <= 1.0 for k in EXTRA_DIMS)
    assert run(db.fetchone("SELECT extra_json FROM character_state"))["extra_json"]


def test_legacy_schema_without_extra_column_still_works():
    char = _char()
    eng, clock, db = _engine(ts(2026, 12, 21, 20, 0), extra_col=False)
    run(eng.get(char))
    clock.advance(3600)
    st = run(eng.apply_interaction(char, Appraisal(valence_impact=0.5, intensity=0.5)))
    assert 0 <= st.loneliness <= 1 and not eng._has_extra


def test_interaction_deltas():
    d0 = interaction_deltas(None)
    assert d0["loneliness"] < 0 and d0["boredom"] < 0
    host = interaction_deltas(Appraisal(directed_hostility=0.8, valence_impact=-0.5, intensity=0.6))
    assert host["irritability"] > 0.2 and host["stress"] > 0
    sad = interaction_deltas(Appraisal(distress_level=0.8, valence_impact=-0.3, intensity=0.5))
    assert sad["anxiety"] > 0.1
    happy = interaction_deltas(Appraisal(valence_impact=0.8, intensity=0.7))
    assert happy["excitement"] > 0.1 and happy["loneliness"] < d0["loneliness"]


def test_apply_interaction_lowers_loneliness_and_boredom():
    char = _char()
    eng, clock, _ = _engine(ts(2026, 12, 21, 22, 0))
    before = run(eng.get(char))
    lb, bb = before.loneliness, before.boredom
    after = run(eng.apply_interaction(char, Appraisal(valence_impact=0.6, intensity=0.5)))
    assert after.loneliness < lb and after.boredom < bb and after.excitement > before.excitement


# ------------------------------------------------------------------ 行為影響
CFG = Obj({"sampling": {"base_temperature": 0.9, "temp_min": 0.55, "temp_max": 1.25,
                        "max_tokens": {"short": 40, "normal": 100, "deep": 250, "hard_cap": 350}}})


def _st(**kw):
    return CharacterState("c", mood=0.1, energy=0.7, social=0.5, **kw)


def test_params_defaults_unchanged_and_new_states_shift():
    legacy = NS(mood=0.1, energy=0.7, social=0.5)          # 沒有 v7 欄位的舊物件
    assert derive_params(CFG, Obj({}), _st(), "normal") == derive_params(CFG, Obj({}), legacy, "normal")
    base = derive_params(CFG, Obj({}), _st(), "normal")
    angry = derive_params(CFG, Obj({}), _st(irritability=0.95, stress=0.9), "normal")
    hyped = derive_params(CFG, Obj({}), _st(excitement=0.95), "normal")
    sleepy = derive_params(CFG, Obj({}), _st(sleepiness=0.95, sickness=0.8), "normal")
    assert angry["temperature"] < base["temperature"] < hyped["temperature"]
    assert angry["max_tokens"] < base["max_tokens"]
    assert sleepy["max_tokens"] < base["max_tokens"] and sleepy["max_tokens"] >= 60
    for p in (angry, hyped, sleepy):
        assert 0.55 <= p["temperature"] <= 1.25


def test_describe_mentions_hunger_only_when_notable():
    rel = Relationship("c", 1)
    normal = describe_state(_st(), rel)
    assert "餓" not in normal and "你現在" not in normal
    hungry = describe_state(_st(hunger=0.85), rel)
    assert "餓" in hungry and not any(ch.isdigit() for ch in hungry)
    sleepy = describe_state(_st(sleepiness=0.9), rel)
    assert "睏" in sleepy and "很短" in sleepy
    irritated = describe_state(_st(irritability=0.8), rel)
    assert "煩躁" in irritated and "不罵人" in irritated


def test_describe_caps_notable_states():
    everything = _st(**{k: 0.95 for k in EXTRA_DIMS})
    assert len(notable_states(everything)) == 3
    s = describe_state(everything, Relationship("c", 1))
    assert not any(ch.isdigit() for ch in s)


def test_chime_and_proactive_higher_when_bored_lower_when_focused():
    char = Obj({"interests": ["貓"]})
    rel = Relationship("c", 1, affection=50, longing=0.5)
    act = Activity("free", 1.0, 0.0, "online")
    cfg = Obj({})
    legacy = NS(mood=0.1, energy=0.7, social=0.5)
    p0 = decide.chime_in_probability(char, _st(), rel, "今天", 60, cfg)
    assert p0 == decide.chime_in_probability(char, legacy, rel, "今天", 60, cfg)
    assert decide.chime_in_probability(char, _st(boredom=0.9, loneliness=0.8), rel, "今天", 60, cfg) > p0
    assert decide.chime_in_probability(char, _st(focus=0.95), rel, "今天", 60, cfg) < p0
    s0 = decide.proactive_score(_st(), rel, act, 15, ("01:00", "08:00"), cfg)
    assert s0 == decide.proactive_score(legacy, rel, act, 15, ("01:00", "08:00"), cfg)
    assert decide.proactive_score(_st(boredom=0.9, loneliness=0.9), rel, act, 15, ("01:00", "08:00"), cfg) > s0
    assert decide.proactive_score(_st(focus=0.95), rel, act, 15, ("01:00", "08:00"), cfg) < s0
    # 很寂寞時，就算不特別想念熟人也可能主動（陌生人不會）
    cold = Relationship("c", 1, affection=70, longing=0.0)
    assert decide.proactive_score(_st(loneliness=0.95), cold, act, 15, ("01:00", "08:00"), cfg) > 0
    stranger = Relationship("c", 1, affection=20, longing=0.0)
    assert decide.proactive_score(_st(loneliness=0.95), stranger, act, 15, ("01:00", "08:00"), cfg) == 0


def test_sleepy_at_night_more_late_replies_and_focus_slows_busy():
    rel = Relationship("c", 1, affection=30)
    act = Activity("free", 1.0, 0.0, "online")
    ctx = {"local_hour": 0.5, "char": Obj({})}
    p_norm, *_ = decide.timing_probs(act, _st(), rel, Appraisal(), Obj({}), ctx)
    p_sleepy, *_ = decide.timing_probs(act, _st(sleepiness=0.9), rel, Appraisal(), Obj({}), ctx)
    late = lambda p: p["late"] + p["very_late"]
    assert late(p_sleepy) > late(p_norm)
    busy = Activity("work", 0.3, 0.0, "dnd")
    d0 = decide.reply_delay(busy, _st(), rel, Appraisal(), random.Random(1), Obj({}))
    d1 = decide.reply_delay(busy, _st(focus=0.95), rel, Appraisal(), random.Random(1), Obj({}))
    assert d1 > d0


def test_pick_kind_lonely_prefers_miss_you():
    rel = Relationship("c", 1, affection=60, longing=0.3, stage="close")
    act = Activity("free", 1.0, 0.0, "online")
    def count(state):
        rng = random.Random(5)
        return sum(decide.pick_proactive_kind(Obj({}), rel, act, rng, False, False, 15, state=state) == "miss_you"
                   for _ in range(400))
    assert count(_st(loneliness=0.95)) > count(_st())


def test_typing_state_sleepy_lowers_effective_energy():
    st = _st()
    assert _typing_state(st) is st
    t = _typing_state(_st(sleepiness=0.95, sickness=0.7))
    assert t.energy < st.energy
    legacy = NS(mood=0.0, energy=0.5, social=0.5)
    assert _typing_state(legacy) is legacy


def test_style_hints_do_not_contradict():
    """很睏 + 無聊：不能同時叫它「回很短」又「很樂意多聊」，要變成折衷提示。"""
    rel = Relationship("mei", 1)
    st = CharacterState("mei", hunger=0.9, sleepiness=0.85, boredom=0.6)
    text = describe_state(st, rel)
    assert "回很短" in text and "很樂意多聊" not in text and "想繼續聊" in text
    # 只有無聊（沒有短回的狀態）：保留「很樂意多聊」
    text2 = describe_state(CharacterState("mei", boredom=0.8, sleepiness=0.1, focus=0.1), rel)
    assert "很樂意多聊" in text2 and "回得短短的" not in text2
    # 社交興致很高但生病：也改成折衷
    text3 = describe_state(CharacterState("mei", social=0.9, sickness=0.7), rel)
    assert "很有聊天的興致" in text3 and "想繼續聊" in text3
