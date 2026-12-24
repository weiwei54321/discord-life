"""熱聊一輪的總時間：連續聊天少卡住、第二則以後不整則卡住、整輪打字預算；soon 上限；
關閉錯字時提示詞不叫模型打錯字；主動檢查時刻的 rng 受 --seed 控制。"""
import functools
import random
import statistics
from pathlib import Path

import yaml

import companion.pipeline as pl
from companion.behavior import decide
from companion.behavior import typing as T
from companion.behavior.rhythm import read_delay
from companion.runtime import tick_rng
from companion.state.engine import _style_hints, describe_state
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship

from test_hesitate import SHY, Rec, env, rel  # noqa: F401

CHAR_DIR = Path(__file__).resolve().parent.parent / "characters"
CFG = Obj(yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8")))
FREE = Activity("free", 1.0, 0, "online")


@functools.lru_cache(maxsize=None)
def _char(cid):
    raw = yaml.safe_load((CHAR_DIR / f"{cid}.yaml").read_text(encoding="utf-8"))
    raw["id"] = cid
    return Obj(raw)


def _q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def _round_typing(bubbles, char, st, rng, *, hot):
    """照 _send_bubbles 的算法：每則抽打字時間，再壓進整輪預算。"""
    cap, used = T.round_typing_cap(hot), 0.0
    for i, b in enumerate(bubbles):
        d = T.typing_delay(b, char, st, rng, hot=hot, first=(i == 0))
        used += T.fit_round_budget(d, len(b), used, len(bubbles) - i, cap)
    return used


# ---------------------------------------------------------------- 打字
def test_stall_rate_hot_and_follow_up_bubbles():
    """整則卡住：一般 0.45、連續聊天 0.15、同一輪第二則以後不抽。"""
    rng = random.Random(1)
    n = 20000

    def rate(**kw):
        return sum(T.think_pauses(0, rng, **kw) > 0 for _ in range(n)) / n   # n=0 → 沒有短停頓，只看整則卡住
    assert abs(rate() - T.THINK_STALL_P) < 0.02
    assert abs(rate(stall_p=T.THINK_STALL_P_HOT) - 0.15) < 0.015
    assert rate(stall_p=0.0) == 0.0
    st = CharacterState("c", energy=0.5)
    c = _char("ahqing")
    first = statistics.median(T.typing_delay("欸" * 20, c, st, rng) for _ in range(4000))
    later = statistics.median(T.typing_delay("欸" * 20, c, st, rng, first=False) for _ in range(4000))
    assert later < first


def test_fit_round_budget():
    # 沒超過額度 → 原樣
    assert T.fit_round_budget(5.0, 10, 0.0, 3, 30.0) == 5.0
    # 超過 → 壓到額度附近，不超過額度，也不低於最快打字速度
    d = T.fit_round_budget(25.0, 20, 0.0, 3, 30.0)
    assert 20 / T.FAST_CPS <= d <= 10.0
    # 預算用完 → 退到最快打字速度
    assert T.fit_round_budget(25.0, 20, 40.0, 1, 30.0) == 20 / T.FAST_CPS
    assert T.fit_round_budget(25.0, 1, 40.0, 1, 30.0) == 0.6
    # 壓縮後的值不會全擠在同一個數字
    vals = {round(T.fit_round_budget(x, 20, 0.0, 3, 30.0), 3) for x in (11, 13, 16, 20, 30)}
    assert len(vals) == 5


def test_hot_round_of_three_bubbles_statistics():
    """熱聊（精力 0.5、3 則各 20 字）：打字中位數約 25–40 秒（舊版 42–56）；
    加上回覆延遲、閱讀、構思、氣泡間停頓的整輪中位數約 25–45 秒、p95 不到 2 分鐘（舊版 213–324 秒）；
    約 3% 的「被叫走」長尾只會拉長 p99。"""
    for cid in ("boyu", "ahqing", "yunjie"):
        c = _char(cid)
        rng = random.Random(f"hot:{cid}")
        typ, tot = [], []
        for _ in range(4000):
            st = CharacterState(cid, energy=0.5)
            r = Relationship(cid, 1, affection=50, familiarity=50, stage="acquaintance")
            ap = Appraisal(reply_need="normal", intensity=0.3)
            ctx = {"char": c, "local_hour": 21, "heat_gap_s": 60.0, "silence_s": 20.0, "batch_text": "哈哈我今天也超累的"}
            tm = decide.plan_reply_timing(FREE, st, r, ap, rng, CFG, ctx)
            bub = ["欸" * 20] * 3
            t = _round_typing(bub, c, st, rng, hot=True)
            typ.append(t)
            tot.append(tm.delay_s + read_delay(ctx["batch_text"], rng) + 0.5 * T.compose_delay("".join(bub), c, st, rng)
                       + t + T.bubble_gap(rng) + T.bubble_gap(rng))
        assert 25.0 <= statistics.median(typ) <= 40.0, (cid, statistics.median(typ))
        assert max(typ) <= T.ROUND_TYPING_CAP_HOT + 1.0
        assert 25.0 <= statistics.median(tot) <= 45.0, (cid, statistics.median(tot))
        assert _q(tot, 0.95) < 120.0, (cid, _q(tot, 0.95))
        assert _q(tot, 0.995) > 180.0, (cid, _q(tot, 0.995))      # 連續聊天也有長尾（被叫走 3–10 分鐘）


def test_round_cap_not_hot_and_short_rounds_untouched():
    c = _char("yunjie")
    st = CharacterState("c", energy=0.3)
    rng = random.Random(7)
    long_rounds = [_round_typing(["欸" * 60] * 3, c, st, rng, hot=False) for _ in range(500)]
    assert max(long_rounds) <= T.ROUND_TYPING_CAP + 1.0
    # 短短一兩句不會被壓：跟逐則相加一樣
    a, b = random.Random(3), random.Random(3)
    short = _round_typing(["好", "哈哈"], c, st, a, hot=False)
    raw = T.typing_delay("好", c, st, b) + T.typing_delay("哈哈", c, st, b, first=False)
    assert abs(short - raw) < 1e-9


async def test_send_bubbles_applies_round_budget(db, clock, monkeypatch):
    """_send_bubbles：第二則以後 first=False、連續聊天 hot=True，整輪打字超過上限時後面的氣泡壓短；危機另照每則上限。"""
    calls, seen = [], []

    def fake_typing(text, char, state, rng, **kw):
        calls.append(kw)
        return 24.0
    monkeypatch.setattr(pl, "typing_delay", fake_typing)
    orig = pl.Pipeline._deliver_bubble

    async def spy(self, char, b, sender, *, d, **kw):
        seen.append(d)
        return await orig(self, char, b, sender, d=d, **kw)
    monkeypatch.setattr(pl.Pipeline, "_deliver_bubble", spy)
    ctx, p = env(db, clock)
    bub = ["今天好累喔", "剛下班", "你呢在幹嘛"]
    await p._send_bubbles(SHY, bub, Rec(), CharacterState("c1"), scope="dm:1", channel_id=500, guild_id=None,
                          user_id=1, reply_to=None, rel=rel(), compose=0.5)
    assert [k.get("first") for k in calls] == [True, False, False]
    assert all(k.get("hot") for k in calls)
    assert sum(seen) <= T.ROUND_TYPING_CAP_HOT + 0.01 and seen[0] < 24.0
    calls.clear()
    seen.clear()
    await p._send_bubbles(SHY, bub, Rec(), CharacterState("c1"), scope="dm:1", channel_id=500, guild_id=None,
                          user_id=1, reply_to=None, rel=rel(), compose=1.0)
    assert not any(k.get("hot") for k in calls)
    assert sum(seen) <= T.ROUND_TYPING_CAP + 0.01 and 14.0 < seen[0] <= 20.0    # 60 秒平分：第一則額度 20 秒
    seen.clear()
    await p._send_bubbles(SHY, bub, Rec(), CharacterState("c1"), scope="dm:1", channel_id=500, guild_id=None,
                          user_id=1, reply_to=None, rel=rel(), compose=0.0, urgent=True)
    assert seen and all(x == pl.CRISIS_TYPING_MAX for x in seen)


# ---------------------------------------------------------------- soon 上限
def test_soon_cap_and_continuous_soon():
    lo, hi = decide.tier_bounds("soon")
    rng = random.Random(5)
    ds = [decide._tier_delay("soon", rng, None) for _ in range(20000)]
    assert lo <= min(ds) and max(ds) <= hi
    assert 50.0 < statistics.median(ds) < 110.0 and _q(ds, 0.99) > 400.0     # soon 有長尾，接住 late 的下尾
    cs = [decide._tier_delay("soon", rng, None, continuous=True) for _ in range(20000)]
    cap, room = decide.SOON_CONTINUOUS[1], decide.SOON_CONTINUOUS[2]
    assert max(cs) <= cap + room <= 200.0                                       # 最多約 3 分鐘
    assert min(cs) >= decide.TIER_RANGES["soon"][2]
    # 軟上限：超過 cap 的值不會擠在同一個數字
    over = [round(c) for c in cs if c > cap]
    assert over and max(over.count(v) for v in set(over)) / len(over) < 0.1
    # soon 的上限高於 late 的下限（兩檔重疊，延遲直方圖沒有空洞）
    assert decide.tier_bounds("late")[0] < decide.tier_bounds("soon")[1]


def test_continuous_delay_histogram_without_holes():
    """連續對話中（只有 now / soon）：3–90 秒每 5 秒一格都有樣本，而且 60–90 秒的密度沒有斷崖。"""
    rng = random.Random(9)
    probs = {"now": 0.75, "soon": 0.25}
    tiers, w = list(probs), list(probs.values())
    ds = [decide._tier_delay(rng.choices(tiers, w)[0], rng, None, continuous=True) for _ in range(40000)]
    for a in range(3, 90, 5):
        assert sum(1 for d in ds if a <= d < a + 5) > 40, a
    assert max(ds) <= max(decide.TIER_RANGES["now"][3], decide.SOON_CONTINUOUS[1] + decide.SOON_CONTINUOUS[2])


def test_plan_reply_timing_continuous_soon_short():
    """熱聊時就算落在 soon，也都在 soon 的軟上限（約 3 分鐘）內；只有約 2–4% 是被叫走（多半 1.5–8 分鐘後才回）。"""
    rng = random.Random(11)
    c = _char("yunjie")
    scale = float(CFG.behavior.get("reply_delay_scale", 1.0) or 1.0)
    ds, away = [], 0
    for _ in range(6000):
        tm = decide.plan_reply_timing(FREE, CharacterState("yunjie", energy=0.5),
                                      Relationship("yunjie", 1, affection=50, familiarity=50, stage="acquaintance"),
                                      Appraisal(reply_need="normal", intensity=0.3), rng, CFG,
                                      {"char": c, "local_hour": 21, "heat_gap_s": 60.0, "silence_s": 20.0,
                                       "batch_text": "那你明天要去嗎？"})
        ds.append(tm.delay_s)
        if "called_away" in tm.reasons:
            away += 1
        else:
            assert tm.delay_s <= (decide.SOON_CONTINUOUS[1] + decide.SOON_CONTINUOUS[2]) * scale
    assert 0.02 <= away / len(ds) <= 0.04
    assert max(ds) <= decide.CALLED_AWAY[3]
    assert 0.015 <= sum(d > 180.0 for d in ds) / len(ds) <= 0.04


# ---------------------------------------------------------------- 錯字提示
def test_sleepy_prompt_mentions_typo_only_when_enabled():
    st = CharacterState("c1", energy=0.2, sleepiness=0.95)
    r = Relationship("c1", 1)
    try:
        T.set_typo_enabled(False)
        assert all("錯字" not in s for s in _style_hints(["sleepiness"]))
        assert "錯字" not in describe_state(st, r)
        T.set_typo_enabled(True)
        assert any("錯字" in s for s in _style_hints(["sleepiness"]))
    finally:
        T.set_typo_enabled(False)


# ---------------------------------------------------------------- 主動檢查的 rng
def test_tick_rng_follows_seed():
    a, b = tick_rng(42, "boyu"), tick_rng(42, "boyu")
    assert [a.random() for _ in range(5)] == [b.random() for _ in range(5)]
    assert tick_rng(42, "boyu").random() != tick_rng(42, "ahqing").random()
    assert tick_rng(42, "boyu").random() != tick_rng(43, "boyu").random()
    # 不吃全域 random 的狀態
    random.seed(1)
    x = tick_rng(7, "c").random()
    random.seed(2)
    assert tick_rng(7, "c").random() == x
