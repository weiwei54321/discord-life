"""學對方的作息：直方圖、睡覺時段（含跨午夜）、平常幾點開始/收工、主動訊息倍率、反常時間的提示、描述。"""
from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta
from types import SimpleNamespace as NS
from zoneinfo import ZoneInfo

import pytest

from companion.pipeline import Pipeline
from companion.state import user_rhythm as R
from companion.state.user_rhythm import RhythmMixin
from companion.types import Appraisal
from human_helpers import StubRng, make_char, make_ctx

TPE = "Asia/Taipei"
END = date(2026, 12, 23)


def gen(tz, days, start_min, end_min, *, per_day=10, jitter=20, seed=1, end=END):
    """end 之前的 days 天，每天從 start_min 傳到 end_min（> 1440 = 跨過午夜）。回傳排好的時間戳。"""
    rng, z, out = random.Random(seed), ZoneInfo(tz), []
    for i in range(1, days + 1):
        d = end - timedelta(days=i)
        base = datetime(d.year, d.month, d.day, tzinfo=z).timestamp()
        a = start_min + rng.uniform(-jitter, jitter)
        b = end_min + rng.uniform(-jitter, jitter)
        out += [base + m * 60 for m in [a, b] + [rng.uniform(a, b) for _ in range(per_day - 2)]]
    return sorted(out)


def at(h, mi=0, d=END, tz=TPE) -> float:
    return datetime(d.year, d.month, d.day, h, mi, tzinfo=ZoneInfo(tz)).timestamp()


def near(minute, target, tol=60) -> bool:
    return min((minute - target) % 1440, (target - minute) % 1440) <= tol


NOW = at(12)
REGULAR = (8 * 60, 23 * 60 + 30)            # 早上八點到晚上十一點半
OWL = (13 * 60, 24 * 60 + 3 * 60 + 30)      # 下午一點到凌晨三點半（醒著的時段跨午夜）
EARLY_BIRD = (5 * 60 + 30, 21 * 60)         # 早上五點半到晚上九點（睡覺時段跨午夜）


# ---------------------------------------------------------------------- 直方圖
def test_histogram_counts_each_day_and_bin_once():
    t0 = at(9, 0, END - timedelta(days=1))
    burst = [t0 + i for i in range(50)]                    # 同一天同一格狂傳五十則
    h = R.activity_histogram(burst, TPE, NOW, smooth=False)
    assert h[18] == pytest.approx(1.0) and sum(h) == pytest.approx(1.0)


def test_histogram_recency_weight():
    old, new = at(9, 0, END - timedelta(days=28)), at(11)     # 四週前早上九點、今天早上十一點
    w_old, w_new = R.recency_weight(NOW - old), R.recency_weight(NOW - new)
    assert w_old == pytest.approx(0.25, rel=0.02)              # 四週前 = 兩個半衰期
    h = R.activity_histogram([old, new], TPE, NOW, smooth=False)
    assert h[18] == pytest.approx(w_old / (w_old + w_new))
    assert h[22] == pytest.approx(w_new / (w_old + w_new))
    assert sum(h) == pytest.approx(1.0)


def test_circular_smooth_wraps_and_keeps_mass():
    h = [0.0] * R.BINS
    h[0] = 1.0
    s = R.circular_smooth(h)
    assert s[47] == pytest.approx(0.25) and s[0] == pytest.approx(0.5) and s[1] == pytest.approx(0.25)
    assert sum(s) == pytest.approx(1.0)


def test_sleep_window_wraps_across_midnight_in_bins():
    h = [1.0] * R.BINS
    for b in list(range(44, 48)) + list(range(0, 10)):     # 22:00 ~ 05:00 沒聲音
        h[b] = 0.0
    assert R.sleep_window(h) == (44, 10)


def test_sleep_window_prefers_night_over_long_work_block():
    h = [1.0] * R.BINS
    for b in range(4, 14):          # 02:00 ~ 07:00（五小時）
        h[b] = 0.0
    for b in range(20, 32):         # 10:00 ~ 16:00（六小時，上班不講話）
        h[b] = 0.0
    assert R.sleep_window(h) == (4, 14)


def test_sleep_window_none_without_clear_block():
    assert R.sleep_window([0.5] * R.BINS) is None
    assert R.sleep_window([0.0] * R.BINS) is None
    h = [1.0] * R.BINS
    h[3] = h[4] = 0.0               # 只有一小時沒聲音：太短
    assert R.sleep_window(h) is None


# ---------------------------------------------------------------------- 整體作息
def test_unknown_until_enough_days_and_messages():
    r = R.compute_rhythm(gen(TPE, 5, *REGULAR, per_day=12), TPE, NOW)          # 天數不夠
    assert not r.known and r.conf == 0 and r.days == 5
    r = R.compute_rhythm(gen(TPE, 10, *REGULAR, per_day=3), TPE, NOW)          # 則數不夠
    assert not r.known and r.msgs == 30
    assert R.rhythm_mult(r, datetime.fromtimestamp(at(3), ZoneInfo(TPE))) == 1.0
    assert R.classify(r, 3 * 60) == ""
    assert "還不太知道" in R.describe(r)
    assert R.compute_rhythm(gen(TPE, 8, *REGULAR, per_day=6), TPE, NOW).known


def test_regular_sleeper():
    r = R.compute_rhythm(gen(TPE, 21, *REGULAR), TPE, NOW)
    assert r.known and r.conf >= 0.9 and r.early_ok
    assert near(r.wake, 8 * 60, 30) and near(r.last, 23 * 60 + 30, 30)
    s, e = r.sleep
    assert near(s, 0, 60) and near(e, 7 * 60 + 30, 60)
    assert r.in_sleep(3 * 60) and not r.in_sleep(14 * 60)


def test_one_all_nighter_does_not_break_sleep_window():
    d = END - timedelta(days=1)
    stamps = gen(TPE, 21, *REGULAR) + [at(1, 0, d) + i * 1800 for i in range(10)]   # 昨晚一點到五點半都醒著
    r = R.compute_rhythm(stamps, TPE, NOW)
    assert r.sleep is not None and r.in_sleep(3 * 60) and r.conf >= 0.9


def test_early_bird_sleep_window_wraps_midnight():
    r = R.compute_rhythm(gen(TPE, 21, *EARLY_BIRD), TPE, NOW)
    s, e = r.sleep
    assert s > e                                          # 跨午夜：晚上開始、隔天早上結束
    assert near(s, 21 * 60 + 45, 60) and near(e, 5 * 60, 60)
    assert r.in_sleep(23 * 60 + 30) and r.in_sleep(2 * 60) and not r.in_sleep(12 * 60)
    assert near(r.wake, 5 * 60 + 30, 30) and near(r.last, 21 * 60, 30)


def test_night_owl_active_span_wraps_midnight():
    r = R.compute_rhythm(gen(TPE, 21, *OWL), TPE, NOW)
    assert r.known and r.conf >= 0.9
    assert near(r.last, 3 * 60 + 30, 30)                  # 平常最後一則在午夜之後
    assert near(r.wake, 13 * 60, 30)
    s, e = r.sleep
    assert near(s, 4 * 60 + 30, 60) and near(e, 12 * 60, 60)
    assert r.in_sleep(8 * 60) and not r.in_sleep(1 * 60) and not r.in_sleep(22 * 60)
    tz = ZoneInfo(TPE)
    assert R.rhythm_mult(r, datetime.fromtimestamp(at(8), tz)) < 0.5             # 平常在睡
    assert R.rhythm_mult(r, datetime.fromtimestamp(at(1), tz)) > 1.0             # 半夜一點是夜貓的活躍時間
    assert R.classify(r, 1 * 60) == ""                                           # 對夜貓來說一點不算晚
    assert R.classify(r, 6 * 60) == "late"
    assert R.classify(r, 10 * 60 + 30) == "early"
    assert R.classify(r, 10 * 60 + 30, awake_min=8 * 60) == "late"              # 從昨晚一直講到現在：是還沒睡


def test_rhythm_mult_shape():
    r = R.compute_rhythm(gen(TPE, 21, *REGULAR), TPE, NOW)
    tz = ZoneInfo(TPE)
    assert R.rhythm_mult(r, datetime.fromtimestamp(at(3), tz), sleep_mult=0.2) == pytest.approx(0.2, abs=0.05)
    assert R.rhythm_mult(r, datetime.fromtimestamp(at(20), tz)) > 1.0
    assert R.rhythm_mult(r, datetime.fromtimestamp(at(20), tz), active_max=1.2) <= 1.2
    # 傳別的時區的 datetime 也會先換成對方的時區
    utc = datetime.fromtimestamp(at(3), ZoneInfo("UTC"))
    assert R.rhythm_mult(r, utc) == R.rhythm_mult(r, datetime.fromtimestamp(at(3), tz))
    half = R.Rhythm(**{**r.__dict__, "conf": 0.5})
    assert R.rhythm_mult(half, datetime.fromtimestamp(at(3), tz), sleep_mult=0.2) == pytest.approx(0.6, abs=0.03)
    assert R.rhythm_mult(None, datetime.fromtimestamp(at(3), tz)) == 1.0


def test_classify_regular():
    r = R.compute_rhythm(gen(TPE, 21, *REGULAR), TPE, NOW)
    assert R.classify(r, 2 * 60 + 30) == "late"
    assert R.classify(r, 1 * 60 + 15) == "late"
    assert R.classify(r, 5 * 60 + 30) == "early"
    assert R.classify(r, 5 * 60 + 30, awake_min=5 * 60) == "late"       # 從半夜前就一直在講
    assert R.classify(r, 5 * 60 + 30, awake_min=10) == "early"
    for m in (9 * 60, 14 * 60, 20 * 60, 23 * 60):
        assert R.classify(r, m) == ""


def test_evening_only_user_never_early_and_late_is_bounded():
    r = R.compute_rhythm(gen(TPE, 21, 20 * 60, 23 * 60 + 30), TPE, NOW)
    assert r.known and not r.early_ok                     # 只在晚上出現：安靜時段太長，不判斷早起
    assert R.classify(r, 1 * 60 + 30) == "late"
    assert R.classify(r, 8 * 60) == ""                    # 早上八點不能說成「這麼晚還沒睡」
    assert "幾乎不會出現" in R.describe(r)


def test_irregular_user_has_low_confidence():
    rng = random.Random(3)
    z, out = ZoneInfo(TPE), []
    for i in range(1, 22):
        d = END - timedelta(days=i)
        base = datetime(d.year, d.month, d.day, tzinfo=z).timestamp()
        out += [base + rng.uniform(0, 1440) * 60 for _ in range(10)]
    r = R.compute_rhythm(out, TPE, NOW)
    assert r.conf < 0.5


def test_adjust_kind():
    owl = R.compute_rhythm(gen(TPE, 21, *OWL), TPE, NOW)
    assert R.adjust_kind(owl, "good_morning", 10 * 60, StubRng(0, [0.9])) == "share_life"   # 夜貓還在睡
    assert R.adjust_kind(owl, "share_life", 13 * 60 + 15, StubRng(0, [0.0])) == "good_morning"
    assert R.adjust_kind(owl, "miss_you", 3 * 60, StubRng(0, [0.0])) == "good_night"     # 夜貓快收工了
    assert R.adjust_kind(owl, "miss_you", 3 * 60, StubRng(0, [0.9])) == "miss_you"
    assert R.adjust_kind(owl, "good_night", 22 * 60, StubRng(0, [0.0])) == "share_life"
    assert R.adjust_kind(owl, "share_life", 13 * 60 + 15, StubRng(0, [0.0]), tension=0.5) == "share_life"
    assert R.adjust_kind(owl, "follow_up", 13 * 60 + 15, StubRng(0, [0.0])) == "follow_up"
    rng = StubRng(0, [0.0])
    assert R.adjust_kind(R.Rhythm(), "good_morning", 9 * 60, rng) == "good_morning" and rng.values == [0.0]


def test_clock_text_and_describe():
    assert R.clock_text(9 * 60) == "早上 9 點"
    assert R.clock_text(60) == "凌晨 1 點"
    assert R.clock_text(0) == "半夜 12 點"
    assert R.clock_text(13 * 60 + 30) == "下午 1 點半"
    assert R.clock_text(23 * 60 + 50) == "半夜 12 點"
    assert R.clock_text(12 * 60 + 10) == "中午 12 點"
    assert R.clock_text(21 * 60) == "晚上 9 點"
    r = R.compute_rhythm(gen(TPE, 21, *REGULAR), TPE, NOW)
    text = R.describe(r)
    assert "通常早上 8 點左右開始傳訊息，晚上 11 點半後就沒聲音了" in text
    spark = text.splitlines()[2]
    assert len(spark) == 24 and set(spark) <= set(R.SPARK)
    assert spark[3] == R.SPARK[0] and R.SPARK.index(spark[20]) >= 3      # 凌晨三點最低，晚上八點有活動
    assert len(R.AXIS) == 24


def test_hint_texts_have_no_numbers():
    import re
    for s in (R.LATE_HINT, R.EARLY_HINT):
        assert not re.search(r"\d", s)


# ---------------------------------------------------------------------- 接上真的資料庫（Pipeline + RhythmMixin）
# 整合前 Pipeline 還沒繼承 RhythmMixin：自己接上；整合後直接用 Pipeline
RP = Pipeline if issubclass(Pipeline, RhythmMixin) else type("RP", (Pipeline, RhythmMixin), {})


def rp(db, clock, **kw):
    ctx = make_ctx(db, clock, **kw)
    return RP(ctx), ctx


async def put(db, stamps, *, uid=1, char="c1", scope=None, role="user", guild=None, ids=None):
    rows = [(char, guild, 500, uid, role, "x", (ids[i] if ids else None), t, scope or f"dm:{uid}")
            for i, t in enumerate(stamps)]
    await db.executemany(
        "INSERT INTO messages(character_id, guild_id, channel_id, author_id, role, content, discord_msg_id, "
        "created_at, extracted, scope_key) VALUES(?,?,?,?,?,?,?,?,0,?)", rows)


CLOSE = NS(stage="close", tension=0.0)


@pytest.mark.asyncio
async def test_profile_reads_all_scopes_dedups_and_skips_old(db, clock):
    p, ctx = rp(db, clock)
    old = [at(3, 0, END - timedelta(days=d)) for d in range(60, 90)]          # 兩個月前天天凌晨三點：太舊，不算
    await put(db, old)
    dm = gen(TPE, 21, *REGULAR)
    await put(db, [t for t in dm])
    await put(db, [at(3, 0, END - timedelta(days=d)) for d in range(1, 15)], uid=2)       # 別人
    await put(db, [at(3, 0, END - timedelta(days=d)) for d in range(1, 15)], role="assistant")
    g = [at(15, 0, END - timedelta(days=d)) for d in range(1, 4)]
    await put(db, g, char="c1", scope="ch:9", guild=77, ids=[71, 72, 73])
    await put(db, g, char="c2", scope="ch:9", guild=77, ids=[71, 72, 73])   # 同一則被另一個角色也記了一次
    clock.t = NOW
    r = await p.rhythm_profile(1, char=make_char())
    assert r.known and r.msgs == len(dm) + 3
    assert r.in_sleep(3 * 60) and r.tz == TPE


@pytest.mark.asyncio
async def test_floor_matches_bruteforce(db, clock):
    p, _ = rp(db, clock)
    await put(db, gen(TPE, 30, *REGULAR, per_day=5))
    clock.t = NOW
    for days in (0.5, 3, 10, 29, 45):
        since = NOW - days * 86400
        p.__dict__.pop("_rhythm_floor_memo", None)
        got = await p._rhythm_floor(since)
        by_id = await db.fetchall("SELECT id FROM messages WHERE id>=? ORDER BY id", (got,))
        by_time = await db.fetchall("SELECT id FROM messages WHERE created_at>=? ORDER BY id", (since,))
        assert by_id == by_time


@pytest.mark.asyncio
async def test_profile_cache_ttl(db, clock):
    p, _ = rp(db, clock)
    await put(db, gen(TPE, 21, *REGULAR))
    clock.t = NOW
    r1 = await p.rhythm_profile(1)
    await put(db, [NOW - 60])
    assert await p.rhythm_profile(1) is r1                     # 六小時內用快取
    assert (await p.rhythm_profile(1, fresh=True)).msgs == r1.msgs + 1
    clock.t = NOW + 7 * 3600
    assert (await p.rhythm_profile(1)).msgs == r1.msgs + 1


@pytest.mark.asyncio
async def test_mult_mixin(db, clock):
    p, ctx = rp(db, clock)
    await put(db, gen(TPE, 21, *REGULAR))
    clock.t = NOW
    char = make_char()
    assert await p._rhythm_mult(1, at(3), char=char) < 0.5
    assert await p._rhythm_mult(1, at(20), tz=TPE) > 1.0
    assert await p._rhythm_mult(99, at(3), char=char) == 1.0             # 沒資料 = 1
    off, _ = rp(db, clock, cfg_over={"behavior": {"rhythm_enabled": False}})
    assert await off._rhythm_mult(1, at(3), char=char) == 1.0


@pytest.mark.asyncio
async def test_hint_late_once_per_night(db, clock):
    p, ctx = rp(db, clock)
    char = make_char()
    await put(db, gen(TPE, 21, *REGULAR))
    clock.t = at(2, 30)
    await put(db, [clock.t])
    local = clock.local(TPE)
    assert await p._rhythm_hint(char, 1, True, local, at_ts=clock.t, rel=CLOSE) == ""     # 伺服器裡絕不提
    h = await p._rhythm_hint(char, 1, False, local, at_ts=clock.t, rel=CLOSE)
    assert h == R.LATE_HINT
    d = json.loads(await p._kv_get("rhythm:c1:1"))
    assert d["kind"] == "late"
    clock.t += 20 * 60
    await put(db, [clock.t])
    assert await p._rhythm_hint(char, 1, False, clock.local(TPE), at_ts=clock.t, rel=CLOSE) == ""   # 同一晚只提一次
    rows = await db.fetchall("SELECT decision FROM decision_log WHERE decision='rhythm_hint'")
    assert len(rows) == 1
    clock.t = at(2, 30, END + timedelta(days=1))                                   # 隔天晚上又熬夜
    await put(db, [clock.t])
    assert await p._rhythm_hint(char, 1, False, clock.local(TPE), at_ts=clock.t, rel=CLOSE) == R.LATE_HINT


@pytest.mark.asyncio
async def test_hint_early_vs_still_up(db, clock):
    p, ctx = rp(db, clock)
    char = make_char()
    await put(db, gen(TPE, 21, *REGULAR))
    await put(db, gen(TPE, 21, *REGULAR), uid=2)
    clock.t = at(5, 30)
    await put(db, [clock.t])
    assert await p._rhythm_hint(char, 1, False, clock.local(TPE), at_ts=clock.t, rel=CLOSE) == R.EARLY_HINT
    # 對方 2 從半夜一點就一直有在傳：五點半不是早起，是還沒睡
    await put(db, [at(1) + i * 1800 for i in range(10)], uid=2)
    assert await p._rhythm_hint(char, 2, False, clock.local(TPE), at_ts=clock.t, rel=CLOSE) == R.LATE_HINT


@pytest.mark.asyncio
async def test_hint_safety_rules(db, clock):
    p, ctx = rp(db, clock)
    char = make_char()
    await put(db, gen(TPE, 21, *REGULAR))
    await put(db, gen(TPE, 5, *REGULAR), uid=3)                       # 資料不夠
    clock.t = at(2, 30)
    local = clock.local(TPE)
    kw = dict(at_ts=clock.t, rel=CLOSE)
    assert await p._rhythm_hint(char, 1, False, local, at_ts=clock.t, rel=CLOSE,
                                appraisal=Appraisal(distress_level=0.6)) == ""
    assert await p._rhythm_hint(char, 1, False, local, at_ts=clock.t, rel=NS(stage="stranger", tension=0.0)) == ""
    assert await p._rhythm_hint(char, 1, False, local, at_ts=clock.t, rel=NS(stage="close", tension=0.5)) == ""
    assert await p._rhythm_hint(char, 3, False, local, **kw) == ""
    assert await p._rhythm_hint(char, 1, False, local, at_ts=clock.t - 3600, rel=CLOSE) == ""   # 晚回：不提
    clock.t = at(14)
    assert await p._rhythm_hint(char, 1, False, clock.local(TPE), at_ts=clock.t, rel=CLOSE) == ""   # 平常時間
    assert await p._kv_get("rhythm:c1:1") is None                       # 上面都沒有用掉今天的額度
    off, _ = rp(db, clock, cfg_over={"behavior": {"rhythm_hint_enabled": False}})
    clock.t = at(2, 30)
    assert await off._rhythm_hint(char, 1, False, clock.local(TPE), at_ts=clock.t, rel=CLOSE) == ""


@pytest.mark.asyncio
async def test_hint_uses_users_own_timezone(db, clock):
    p, ctx = rp(db, clock)
    ny = "America/New_York"
    await db.execute("INSERT INTO user_settings(user_id, timezone) VALUES(?, ?)", (4, ny))
    await put(db, gen(ny, 21, *REGULAR), uid=4)
    clock.t = at(2, 30, tz=ny)                    # 紐約半夜兩點半 = 台北下午三點半
    char = make_char()                            # 角色在台北
    r = await p.rhythm_profile(4, char=char)
    assert r.tz == ny and r.in_sleep(3 * 60)
    h = await p._rhythm_hint(char, 4, False, clock.local(TPE), rel=CLOSE)       # 沒給 at_ts：用 now_local 換成對方時區
    assert h == R.LATE_HINT
    assert await p._rhythm_mult(4, clock.t, char=char) < 0.5


@pytest.mark.asyncio
async def test_rhythm_kind_and_describe_mixin(db, clock):
    p, ctx = rp(db, clock)
    char = make_char()
    await put(db, gen(TPE, 21, *OWL))
    clock.t = NOW
    tz = ZoneInfo(TPE)
    assert await p._rhythm_kind(1, "good_morning", datetime.fromtimestamp(at(9), tz), char=char) == "share_life"
    ctx.rng = StubRng(0, [0.0])
    assert await p._rhythm_kind(1, "share_life", datetime.fromtimestamp(at(13, 15), tz), char=char) == "good_morning"
    ctx.rng = StubRng(0, [0.0])
    assert await p._rhythm_kind(99, "share_life", datetime.fromtimestamp(at(13, 15), tz), char=char) == "share_life"
    assert ctx.rng.values == [0.0]                # 不知道對方作息時不吃亂數
    text = await p.rhythm_describe(1, char=char)
    assert "下午 1 點左右開始傳訊息" in text and "凌晨 3 點半後就沒聲音了" in text
    assert "還不太知道" in await p.rhythm_describe(99, char=char)
