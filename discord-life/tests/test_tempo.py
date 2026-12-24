"""節奏與擬人特效：手機打字速度與段內停頓、延遲分佈連續、忙碌時偷瞄手機、主動訊息不對齊檢查點、作息抖動。"""
import functools
import math
import random
import statistics
from pathlib import Path

import pytest
import yaml

from companion.behavior import decide
from companion.behavior.rhythm import day_drift, schedule_jitter, tailed_jitter
from companion.behavior.typing import TYPING_ROOM, TYPING_SOFT_CAP, typing_delay
from companion.runtime import configure_behavior, jittered_tick_sleeps
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship

CHAR_DIR = Path(__file__).resolve().parent.parent / "characters"
CHARS = ("boyu", "yiheng", "ahqing", "xiaoyu", "yunjie")


def _corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


@functools.lru_cache(maxsize=None)
def _char(cid):
    raw = yaml.safe_load((CHAR_DIR / f"{cid}.yaml").read_text(encoding="utf-8"))
    return Obj({"id": cid, "speech_style": {"typing_cps": raw["speech_style"]["typing_cps"]}})


def _lengths(rng, n):
    """聊天氣泡的字數：多半短（中位數約 10 字），偶爾長。"""
    return [max(1, min(60, round(10 * math.exp(rng.gauss(0, 0.6))))) for _ in range(n)]


# ---------------------------------------------------------------- 打字
def test_typing_cps_humanlike_per_character():
    """手機打中文：設定的純打字速度都在 1–3 字/秒；加上停頓後實際每秒字數中位數約 1–1.6；柏宇、以恆快，芸姐慢。"""
    st = CharacterState("c", energy=0.7)
    med = {}
    for cid in CHARS:
        lo, hi = _char(cid).speech_style.typing_cps
        assert 1.0 <= lo <= hi <= 3.0
        rng = random.Random(cid)
        med[cid] = statistics.median(20 / typing_delay("欸" * 20, _char(cid), st, rng) for _ in range(1500))
        assert 0.9 <= med[cid] <= 1.7, (cid, med[cid])
    assert min(med["boyu"], med["yiheng"]) > med["ahqing"] > med["yunjie"]
    assert med["xiaoyu"] > med["yunjie"]


def test_typing_time_loosely_tied_to_length():
    """打一打停下來想：打字時間跟字數相關但沒那麼死板（r 約 0.6–0.78，舊版約 0.9）。"""
    st = CharacterState("c", energy=0.7)
    for cid in ("boyu", "yunjie"):
        rng = random.Random(f"r:{cid}")
        ns = _lengths(rng, 4000)
        ts = [typing_delay("欸" * n, _char(cid), st, rng) for n in ns]
        r = _corr(ns, ts)
        assert 0.6 <= r <= 0.8, (cid, r)


def test_typing_total_capped_for_long_messages():
    """長訊息打字時間合理變長，但有上限（熱聊時不會等太久）。"""
    rng = random.Random(3)
    st = CharacterState("c", energy=0.3)
    ds = [typing_delay("欸" * 200, _char("yunjie"), st, rng) for _ in range(500)]
    assert all(TYPING_SOFT_CAP < d < TYPING_SOFT_CAP + TYPING_ROOM <= 45 for d in ds)
    short = statistics.median(typing_delay("好", _char("boyu"), st, rng) for _ in range(500))
    assert short < 4.0


# ---------------------------------------------------------------- 延遲分佈連續
def _density(ds, a, b):
    return sum(1 for d in ds if a <= d < b) / math.log(b / a)


def test_tier_delays_continuous_without_holes():
    """四檔合起來的延遲在 40–65 秒、5.5–8 分、46–60 分附近不會是空洞：密度不低於兩側的三成。"""
    rng = random.Random(4)
    probs = {"now": 0.55, "soon": 0.25, "late": 0.15, "very_late": 0.05}
    tiers, weights = list(probs), list(probs.values())
    ds = [decide._tier_delay(rng.choices(tiers, weights)[0], rng, None) for _ in range(60000)]
    for (a, b), (la, lb), (ra, rb) in (((50, 65), (20, 40), (90, 180)),
                                         ((330, 480), (180, 300), (600, 1200)),
                                         ((2760, 3600), (1200, 2400), (4500, 8000))):
        hole = _density(ds, a, b)
        assert sum(1 for d in ds if a <= d < b) / len(ds) > 0.004
        assert hole > 0.3 * min(_density(ds, la, lb), _density(ds, ra, rb)), (a, b)
    # 相鄰兩檔範圍重疊
    for t1, t2 in zip(decide.TIERS, decide.TIERS[1:]):
        assert decide.tier_bounds(t2)[0] < decide.tier_bounds(t1)[1]


# ---------------------------------------------------------------- 忙碌時偷瞄手機
WORK = Activity(name="work", availability=0.3, until=0, presence="dnd")


def test_busy_glance_sometimes_replies_fast():
    rng = random.Random(5)
    st, rel = CharacterState("c", energy=0.7), Relationship("c", 1, affection=30)
    ds = [decide.reply_delay(WORK, st, rel, Appraisal(), rng, None) for _ in range(6000)]
    fast = sum(1 for d in ds if d <= 60) / len(ds)
    assert 0.04 <= fast <= 0.12                    # 約 7% 剛好在看手機
    assert sorted(ds)[len(ds) // 10] > 60          # 其餘大多還是晚點才看
    off = Obj({"behavior": {"glance_rate": 0}})
    ds0 = [decide.reply_delay(WORK, st, rel, Appraisal(), rng, off) for _ in range(3000)]
    assert sum(1 for d in ds0 if d <= 20) == 0
    exam = Activity(name="class", availability=0.0, until=0, presence="dnd")
    ds1 = [decide.reply_delay(exam, st, rel, Appraisal(), rng, None) for _ in range(3000)]
    assert sum(1 for d in ds1 if d <= 20) == 0     # 完全不能碰手機的時段不會
    # plan_reply_timing：忙碌時偷瞄 → 走 now 檔
    modes = [decide.plan_reply_timing(WORK, st, rel, Appraisal(), rng, None).mode for _ in range(3000)]
    assert 0.03 <= modes.count("now") / len(modes) <= 0.12


# ---------------------------------------------------------------- 主動訊息檢查點
def test_proactive_ticks_not_aligned_to_grid():
    interval = 300.0
    rng = random.Random(6)
    gen = jittered_tick_sleeps(interval, rng)
    t, times = 0.0, []
    for _ in range(6000):
        t += next(gen)
        times.append(t)
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert abs(statistics.mean(gaps) - interval) < 5                     # 平均仍每 5 分鐘一次
    assert min(gaps) >= 1.0 and max(gaps) < 2 * interval
    bins = [0] * 6
    for x in times:
        bins[int((x % interval) // 50)] += 1
    assert all(0.12 < b / len(times) < 0.22 for b in bins)                # 對 300 取餘數大致均勻
    slots = [int(x // interval) for x in times]
    assert len(set(slots)) == len(slots)                                   # 每個 5 分鐘時段剛好一次


# ---------------------------------------------------------------- 作息抖動
def test_schedule_jitter_tailed_and_draw_count_unchanged():
    rng = random.Random(7)
    xs = [tailed_jitter(rng, 20) for _ in range(20000)]
    assert 0.5 < sum(1 for x in xs if abs(x) <= 20) / len(xs) < 0.95
    assert sum(1 for x in xs if abs(x) > 20) > 0 and max(abs(x) for x in xs) <= 44
    assert abs(statistics.pstdev(xs) - 20 / math.sqrt(3)) < 1.5
    a, b = random.Random(1), random.Random(1)
    schedule_jitter(a, [20, 0, 30], "c", "2026-12-21")
    for _ in range(6):
        b.random()
    assert a.random() == b.random()                                        # 每段仍擲兩次
    assert schedule_jitter(random.Random(2), [0], "c", "2026-12-21") == [[0, 0]]


def test_schedule_drift_carries_over_to_next_day():
    """前一天整體偏晚，隔天也傾向偏晚（相鄰兩天相關約 0.5，隔很多天就無關）。"""
    import datetime as dt
    days = [(dt.date(2026, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(3000)]
    dr = [day_drift("yunjie", d) for d in days]
    assert 0.35 < _corr(dr[:-1], dr[1:]) < 0.65
    assert abs(_corr(dr[:-5], dr[5:])) < 0.1
    assert day_drift("yunjie", days[10]) == day_drift("yunjie", days[10])  # 確定性


# ---------------------------------------------------------------- config
def test_configure_behavior_typo_flag():
    from companion.behavior import typing as T
    try:
        configure_behavior(Obj({"behavior": {"typo_enabled": True}}))
        assert T.typo_enabled()
        configure_behavior(Obj({"behavior": {}}))
        assert not T.typo_enabled()
    finally:
        T.set_typo_enabled(False)


def test_repo_config_defaults():
    cfg = yaml.safe_load((CHAR_DIR.parent / "config.yaml").read_text(encoding="utf-8"))["behavior"]
    assert cfg["typo_enabled"] is False
    assert cfg["overlook_rate"] == pytest.approx(0.08)
    assert cfg["debounce_typing_s"] > cfg["debounce_s"]
    assert cfg["debounce_max_batch"] > 0 and cfg["debounce_max_wait_s"] > 0
