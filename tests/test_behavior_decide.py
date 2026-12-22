import asyncio
import random
import statistics

import pytest

from companion.behavior.debounce import Debouncer
from companion.behavior.decide import (chime_in_probability, pick_proactive_kind, proactive_score, reply_delay,
                                       wake_exception)
from companion.behavior.proactive import hazard_probability, in_quiet_hours
from companion.behavior.typing import addendum_delay, maybe_typo, typing_delay
from companion.types import Activity, Appraisal, CharacterState, Msg, Obj, Relationship

CFG = Obj({"behavior": {"chime_in_base": 0.05, "chime_in_cooldown_min": 20}})
CHAR = Obj({"speech_style": {"typing_cps": [3, 6]}, "texting_habits": {"typo": 0.5}, "interests": ["貓", "插畫"]})


def act(name="free", avail=1.0, wake=None):
    return Activity(name=name, availability=avail, until=0, presence="online", wake_at=wake)


def test_reply_delay_sleep_none_and_distress_short():
    rng = random.Random(1)
    st, rel = CharacterState("c"), Relationship("c", 1)
    assert reply_delay(act("sleep", 0, 100), st, rel, Appraisal(), rng, CFG) is None
    d = reply_delay(act("sleep", 0, 100), st, rel, Appraisal(distress_level=0.8), rng, CFG)
    assert d is not None and d <= 5
    d = reply_delay(act("work", 0.35), st, rel, Appraisal(distress_level=0.9), rng, CFG)
    assert d <= 5


def test_reply_delay_scales():
    rng = random.Random(2)
    st = CharacterState("c")
    lo = Relationship("c", 1, affection=0)
    hi = Relationship("c", 1, affection=100)
    free = [reply_delay(act("free"), st, lo, Appraisal(), rng, CFG) for _ in range(300)]
    work = [reply_delay(act("work", 0.35), st, lo, Appraisal(), rng, CFG) for _ in range(300)]
    fast = [reply_delay(act("free"), st, hi, Appraisal(), rng, CFG) for _ in range(300)]
    assert max(free) <= 60 * 1.5 and min(free) >= 1
    assert statistics.median(work) > 10 * statistics.median(free)
    assert statistics.median(fast) < statistics.median(free)


def test_quiet_hours_cross_midnight():
    assert in_quiet_hours(23 * 60 + 30, "23:00", "08:00")
    assert in_quiet_hours(2 * 60, "23:00", "08:00")
    assert not in_quiet_hours(12 * 60, "23:00", "08:00")
    assert not in_quiet_hours(8 * 60, "23:00", "08:00")
    assert in_quiet_hours(2 * 60, "01:00", "08:00")
    assert not in_quiet_hours(0, "01:00", "08:00")


def test_proactive_score_quiet_and_sleep():
    st = CharacterState("c", energy=1.0, social=1.0)
    rel = Relationship("c", 1, longing=0.8)
    a = act("free")
    assert proactive_score(st, rel, a, 3.0, ("23:00", "08:00"), CFG) == 0.0
    assert proactive_score(st, rel, a, 12.0, ("23:00", "08:00"), CFG) == pytest.approx(0.8)
    assert proactive_score(st, rel, act("sleep", 0), 12.0, ("23:00", "08:00"), CFG) == 0.0
    assert hazard_probability(0.0, 0.4, 5) == 0
    assert 0 < hazard_probability(0.5, 0.4, 5) < 1


def test_pick_kind():
    rng = random.Random(3)
    rel = Relationship("c", 1, longing=0.5, stage="close")
    kinds = {pick_proactive_kind(CHAR, rel, act(), rng, True, True, 8) for _ in range(300)}
    assert {"follow_up", "good_morning"} <= kinds and "good_night" not in kinds
    k = {pick_proactive_kind(CHAR, rel, act(), rng, False, False, None) for _ in range(100)}
    assert k <= {"miss_you", "share_life"}


def test_chime_prob():
    st = CharacterState("c", energy=0.8, social=0.8)
    rel = Relationship("c", 1)
    hit = chime_in_probability(CHAR, st, rel, "我家的貓好可愛", 60, CFG)
    miss = chime_in_probability(CHAR, st, rel, "今天午餐吃什麼", 60, CFG)
    cool = chime_in_probability(CHAR, st, rel, "我家的貓好可愛", 2, CFG)
    assert hit > miss > 0 and cool < hit
    assert chime_in_probability(CHAR, CharacterState("c", energy=0, social=0.5), rel, "貓", 60, CFG) == 0


def test_wake_exception():
    rng = random.Random(4)
    assert not wake_exception(Relationship("c", 1, affection=20), Appraisal(intensity=0.9), rng)
    n = sum(wake_exception(Relationship("c", 1, affection=90), Appraisal(intensity=0.9), rng) for _ in range(500))
    assert 0.2 < n / 500 < 0.4


def test_typing_delay_bounds_and_energy():
    rng = random.Random(5)
    tired = [typing_delay("你今天過得好嗎", CHAR, CharacterState("c", energy=0.0), rng) for _ in range(200)]
    fresh = [typing_delay("你今天過得好嗎", CHAR, CharacterState("c", energy=1.0), rng) for _ in range(200)]
    assert all(0.6 <= d <= 15 for d in tired + fresh)
    assert statistics.mean(tired) > statistics.mean(fresh)
    assert 20 <= addendum_delay(rng) <= 60


def test_typo():
    rng = random.Random(6)
    res = [maybe_typo("我現在在家", CHAR, CharacterState("c", energy=0.5), rng) for _ in range(200)]
    hits = [r for r in res if r]
    assert hits and all(r[1] == "我現在在家" and r[0] != r[1] and len(r[0]) == 5 for r in hits)
    assert maybe_typo("hello", CHAR, CharacterState("c"), rng) is None


class WClock:
    async def sleep(self, s):
        await asyncio.sleep(s)


def M(i, txt="x"):
    return Msg(discord_id=i, channel_id=1, guild_id=None, author_id=1, author_name="u", content=txt, created_at=0)


async def test_debounce_merge_and_reset():
    got = []
    d = Debouncer(WClock(), 0.08)

    async def cb(b):
        got.append([m.discord_id for m in b])

    await d.submit("k", M(1), cb)
    await asyncio.sleep(0.05)
    await d.submit("k", M(2), cb)
    await asyncio.sleep(0.05)
    assert got == []          # 計時被重置
    d.extend("k")
    await asyncio.sleep(0.05)
    assert got == []          # extend 也會重置
    await asyncio.sleep(0.1)
    assert got == [[1, 2]]
    await d.submit("a", M(3), cb)
    await d.submit("b", M(4), cb)
    await asyncio.sleep(0.15)
    assert sorted(got[1:]) == [[3], [4]]
