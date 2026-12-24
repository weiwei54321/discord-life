"""時間統計破綻的模擬測試：合併等待沒有尖峰、停頓沒有硬牆、最短回覆是軟下限、
睡覺時大多離線、狀態刷新的秒數分散；同種子同結果。"""
import asyncio
import collections
import random
import statistics

import discord
import pytest

from companion import runtime
from companion.behavior import decide as D
from companion.behavior import hesitate as H
from companion.behavior.debounce import Debouncer
from companion.bot import PRESENCE_STATUS
from companion.state.schedule import Scheduler, sleep_presence
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship
from state_helpers import FakeClock, FakeDB, make_char, rng_factory, ts

N = 200_000


def _top_share(xs, nd=3) -> float:
    return collections.Counter(round(x, nd) for x in xs).most_common(1)[0][1] / len(xs)


# ---------------------------------------------------------------- 1. 合併等待
def _deb(seed, window=3.0, jitter=0.4):
    d = Debouncer(None, window, rng=random.Random(seed))
    d.jitter = jitter
    return d


def test_debounce_window_has_no_spike():
    d = _deb(1)
    xs = [d.jittered_window() for _ in range(N)]
    assert _top_share(xs) < 0.005                       # 以前 4.66% 精確落在 4.200
    assert sum(abs(x - 4.2) < 5e-4 for x in xs) / N < 0.005
    assert 2.85 < statistics.median(xs) < 3.15
    assert max(xs) > 4.3 and min(xs) < 1.75             # 超出舊的 [1.8, 4.2]：沒有截斷的硬牆
    # 舊上限兩側的密度連續（截斷時上限外是 0）
    inside = sum(4.0 <= x < 4.2 for x in xs)
    outside = sum(4.2 <= x < 4.4 for x in xs)
    assert outside > 0.5 * inside


def test_debounce_window_deterministic_and_plain_without_jitter():
    assert _deb(7).jittered_window() == _deb(7).jittered_window()
    d1, d2 = _deb(9), _deb(9)
    assert [d1.jittered_window() for _ in range(50)] == [d2.jittered_window() for _ in range(50)]
    assert _deb(1, jitter=0.0).jittered_window() == 3.0


# ---------------------------------------------------------------- 2. 打到一半的停頓
def test_pause_seconds_long_tail_no_hard_walls():
    rng = random.Random(2)
    ps = [H.pause_seconds(rng) for _ in range(N)]
    assert 15.0 < statistics.median(ps) < 17.0          # 中位數維持在 10–22 中間
    below, above = sum(p < 10 for p in ps) / N, sum(p > 22 for p in ps) / N
    assert 0.005 < below < 0.06 and 0.03 < above < 0.15  # 偶爾短於 10、長於 22
    assert min(ps) >= H.PAUSE_DIST[2] and max(ps) <= H.PAUSE_DIST[3]
    assert _top_share(ps, 2) < 0.005
    # 10 與 22 兩側密度連續：不是硬牆
    for edge in (10.0, 22.0):
        lo = sum(edge - 0.5 <= p < edge for p in ps)
        hi = sum(edge <= p < edge + 0.5 for p in ps)
        assert 0.5 < hi / lo < 2.0


def test_pause_seconds_deterministic():
    a, b = random.Random(11), random.Random(11)
    assert [H.pause_seconds(a) for _ in range(100)] == [H.pause_seconds(b) for _ in range(100)]


# ---------------------------------------------------------------- 3. 最短回覆的軟下限
def test_soft_floor_identity_above_and_bounded_below():
    rng = random.Random(3)
    assert D.soft_floor(1.0, rng) == 1.0 and D.soft_floor(5.5, rng) == 5.5
    xs = [D.soft_floor(rng.uniform(0.0, 1.0), rng) for _ in range(20_000)]
    assert min(xs) > 0.8 and max(xs) < 1.0


def test_now_tier_min_delay_soft_floor_no_spike():
    cfg = Obj({"behavior": {"reply_delay_scale": 0.5}})    # 縮小延遲，讓下限常被碰到
    rng = random.Random(5)
    xs = [D._tier_delay("now", rng, cfg, short=True) for _ in range(N)]
    assert min(xs) >= 0.8                                 # 不會低於約 0.8 秒
    assert 0 < sum(x < 1.0 for x in xs) / N < 0.05        # 極少數比 1 秒快
    assert _top_share(xs) < 0.005                         # 以前約 2.7% 精確落在 1.000
    rng2 = random.Random(5)
    assert [D._tier_delay("now", rng2, cfg, short=True) for _ in range(500)] == xs[:500]


def test_reply_delay_ignores_presence():
    """私訊回覆不因離線狀態改變：同種子下 invisible 與 online 的延遲完全一樣。"""
    st, rel = CharacterState("c"), Relationship("c", 1)
    cfg = Obj({"behavior": {}})
    for name, avail in (("free", 1.0), ("work", 0.35)):
        a = D.reply_delay(Activity(name, avail, 0, "online"), st, rel, Appraisal(), random.Random(4), cfg)
        b = D.reply_delay(Activity(name, avail, 0, "invisible"), st, rel, Appraisal(), random.Random(4), cfg)
        assert a == b


# ---------------------------------------------------------------- 4. 睡覺時大多離線
def test_presence_mapping_has_invisible():
    assert PRESENCE_STATUS["invisible"] == discord.Status.invisible
    assert PRESENCE_STATUS["offline"] == discord.Status.invisible
    assert PRESENCE_STATUS["online"] == discord.Status.online


def test_sleep_presence_mostly_offline_and_deterministic():
    ch = {"id": "mei"}
    nights = [sleep_presence(ch, 1_700_000_000 + 86400 * i + 137 * i, "idle") for i in range(4000)]
    off = nights.count("invisible") / len(nights)
    assert 0.8 < off < 0.9 and nights.count("idle") + nights.count("invisible") == len(nights)
    again = [sleep_presence(ch, 1_700_000_000 + 86400 * i + 137 * i, "idle") for i in range(4000)]
    assert nights == again
    assert sleep_presence(ch, 1_700_000_000, "dnd") == "dnd"             # 明寫 dnd 就照寫的
    assert sleep_presence({"id": "x", "sleep_idle_rate": 0}, 1_700_000_000) == "invisible"
    assert sleep_presence({"id": "x", "sleep_idle_rate": 1}, 1_700_000_000) == "idle"


def test_scheduler_sleep_mostly_invisible_and_online_after_wake():
    ch = make_char(presence={"sleep": "idle"})            # 角色 yaml 仍寫 idle：也要大多離線
    seen = []
    for day in range(60):
        t = ts(2026, 12, 21, 5) + day * 86400
        s = Scheduler(FakeDB(), FakeClock(t), rng_factory)
        a = asyncio.run(s.current_activity(ch))
        if a.name == "sleep":
            seen.append(a.presence)
            # 同一段睡眠內不會跳來跳去
            s2 = Scheduler(FakeDB(), FakeClock(t + 1800), rng_factory)
            b = asyncio.run(s2.current_activity(ch))
            if b.name == "sleep":
                assert b.presence == a.presence
    assert len(seen) >= 50
    assert seen.count("invisible") / len(seen) >= 0.7 and set(seen) <= {"invisible", "idle"}
    ch2 = make_char(schedule={"timezone": "Asia/Taipei", "jitter_min": 0,
                              "weekday": [{"start": "23:30", "end": "07:30", "activity": "sleep"}],
                              "weekend": [{"start": "23:30", "end": "07:30", "activity": "sleep"}]})
    a = asyncio.run(Scheduler(FakeDB(), FakeClock(ts(2026, 12, 22, 12)), rng_factory).current_activity(ch2))
    assert a.name == "free" and a.presence == "online"   # 起床後才上線


# ---------------------------------------------------------------- 5. 狀態刷新的秒數分散
def test_presence_ticks_jittered_and_seconds_spread():
    gen = runtime.presence_tick_sleeps(random.Random("presence:1:mei"))
    gaps = [next(gen) for _ in range(20_000)]
    assert min(gaps) >= 45.0 and max(gaps) <= 80.0 and statistics.pstdev(gaps) > 5
    t, secs = 0.0, collections.Counter()
    for g in gaps:
        t += g
        secs[int(t) % 60] += 1
    assert len(secs) == 60 and max(secs.values()) / len(gaps) < 0.03   # 固定 60 秒時 100% 在同一秒
    gen2 = runtime.presence_tick_sleeps(random.Random("presence:1:mei"))
    assert [next(gen2) for _ in range(100)] == gaps[:100]


async def test_activity_loop_uses_jittered_interval():
    class Stop(Exception):
        pass

    slept = []

    class Clock:
        def now(self):
            return 0.0

        async def sleep(self, s):
            slept.append(s)
            if len(slept) >= 40:
                raise Stop

    class Sched:
        async def current_activity(self, char):
            return Activity("free", 1.0, 0, "online")

    char = Obj({"id": "c1", "name": "c1"})

    async def run(seed):
        slept.clear()
        ctx = type("C", (), {})()
        ctx.characters, ctx.sched, ctx.clock, ctx.seed = {"c1": char}, Sched(), Clock(), seed
        with pytest.raises(Stop):
            await runtime._activity_loop(ctx, runtime.BotSlot(char, "t"))
        return list(slept)

    a = await run(42)
    assert all(45.0 <= s <= 80.0 for s in a) and len(set(round(s, 3) for s in a)) > 30
    assert await run(42) == a                              # 同種子同結果
