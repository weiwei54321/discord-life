"""節奏的統計破綻：延遲直方圖沒有空洞/硬上限、連續對話也有長尾、按表情前有閱讀延遲、
均勻分佈換成有形狀的分佈、字數上限是帶隨機的軟上限。"""
import functools
import random
import statistics
from collections import Counter
from pathlib import Path

import yaml

from companion.behavior import decide, rhythm
from companion.behavior import typing as T
from companion.behavior.postprocess import PLAN_LIMITS, _cap
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship

from test_late_reply import late_t, setup
from test_pipeline_flow import CHAR, FakeSender, decisions, env, msg  # noqa: F401  (env 是 fixture)

ROOT = Path(__file__).resolve().parent.parent
CFG = Obj(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")))
FREE = Activity("free", 1.0, 0, "online")
CIDS = ("ahqing", "boyu", "xiaoyu", "yiheng", "yunjie")
# 對數分格（每格約 ×1.4），跟審查員的 botdetect 一樣
EDGES = [1, 2, 3, 4, 5.5, 8, 11, 16, 23, 32, 45, 64, 90, 128, 180, 256, 360, 512, 720, 1024, 1450, 2048, 2900,
         4100, 5800, 8200, 11600, 16400]


@functools.lru_cache(maxsize=None)
def _char(cid):
    raw = yaml.safe_load((ROOT / f"characters/{cid}.yaml").read_text(encoding="utf-8"))
    raw["id"] = cid
    return Obj(raw)


def _sample(cont: bool, n: int, seed: int):
    """照 botdetect 的抽法：各角色、各種精力/心情/好感，free 狀態下 plan_reply_timing 的延遲 + 讀訊息 + 3 秒合併等待。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        cid = rng.choice(CIDS)
        st = CharacterState(cid, energy=rng.uniform(.3, .9), social=rng.uniform(.2, .8), mood=rng.uniform(-.3, .5))
        rel = Relationship(cid, 1, affection=rng.uniform(10, 90), longing=rng.uniform(0, .6))
        ap = Appraisal(reply_need=rng.choice(["short", "normal", "normal"]), intensity=rng.uniform(0, .6))
        ctx = {"char": _char(cid), "local_hour": rng.uniform(8, 24), "batch_text": "嗯嗯",
               "heat_gap_s": rng.uniform(10, 170) if cont else None, "silence_s": 600 if cont else 7200}
        t = decide.plan_reply_timing(FREE, st, rel, ap, rng, CFG, ctx)
        out.append((t, t.delay_s + rhythm.read_delay("x" * rng.randint(2, 40), rng) + 3.0))
    return out


def _bins(ds):
    return [sum(1 for d in ds if EDGES[i] <= d < EDGES[i + 1]) for i in range(len(EDGES) - 1)]


def _assert_no_cliff(ds, lo_s: float, hi_s: float, min_ratio: float):
    """lo_s–hi_s 之間（高峰之後），相鄰兩格的樣本數比例都不低於 min_ratio，也沒有「掉下去又彈回來」的凹陷。"""
    h = _bins(ds)
    idx = [i for i in range(len(h)) if EDGES[i] >= lo_s and EDGES[i + 1] <= hi_s]
    for a, b in zip(idx, idx[1:]):
        assert h[a] > 0 and h[b] / h[a] >= min_ratio, (EDGES[a], EDGES[b], h[a], h[b])
    for a, b, c in zip(idx, idx[1:], idx[2:]):
        assert h[b] >= 0.6 * min(h[a], h[c]), ("凹陷", EDGES[b], h[a], h[b], h[c])
    return h


# ---------------------------------------------------------------- 1. 延遲分佈
def test_non_continuous_histogram_smooth_no_hole_at_soon_cap():
    """非連續對話：舊版 360–512 秒只有 151 筆（前一格 1183、後一格 292）。現在高峰之後一路平滑往下。"""
    s = _sample(False, 40000, 7)
    ds = [d for _, d in s]
    h = _assert_no_cliff(ds, 16.0, 5800.0, 0.4)
    i360 = EDGES.index(360)
    assert h[i360] >= 0.7 * h[i360 - 1] and h[i360] >= 0.7 * h[i360 + 1], h[i360 - 1:i360 + 2]
    # 各檔都還在（晚回沒有被弄不見）
    modes = Counter(t.mode for t, _ in s)
    assert modes["late"] > 0.03 * len(s) and modes["very_late"] > 0.005 * len(s)


def test_very_late_soft_cap_not_pinned_at_three_hours():
    """最晚回覆不再剛好卡在 late_hours_max（3 小時）：接近時增長變慢、最多約再多一成，最後 1% 範圍內沒有堆積。"""
    rng = random.Random(3)
    ds = [decide._tier_delay("very_late", rng, CFG) for _ in range(20000)]
    h = float(CFG.behavior.timing.late_hours_max) * 3600.0
    lo, hi = decide.tier_bounds("very_late", CFG)
    assert all(lo <= d <= hi for d in ds) and hi <= 1.1 * h + 1
    assert sum(d > h for d in ds) > 0                         # 會稍微超過 3 小時（軟上限），不是硬切
    top = max(ds)
    assert sum(d >= top - 0.01 * h for d in ds) / len(ds) < 0.01
    assert len({round(d) for d in ds if d > 0.9 * h}) > 50    # 尾端的值是散開的，不是擠在同一個數字
    # late_hours_max 調小時，上限跟著變
    small = Obj({"behavior": {"timing": {"late_hours_max": 1}}})
    ds1 = [decide._tier_delay("very_late", rng, small) for _ in range(3000)]
    assert max(ds1) <= decide.tier_bounds("very_late", small)[1] <= 1.1 * 3600 + 1


def test_continuous_keeps_small_long_tail():
    """連續對話：舊版最長約 95 秒、完全沒有長尾。現在約 1.5–3% 超過 3 分鐘（多半是被叫走），最多 15 分鐘；主體仍平滑。"""
    s = _sample(True, 40000, 11)
    ds = [d for _, d in s]
    assert all(t.mode in ("now", "soon") for t, _ in s)       # 連續對話仍不會晚回
    tail = sum(d > 180 for d in ds) / len(ds)
    assert 0.015 <= tail <= 0.035, tail
    assert max(ds) <= decide.CALLED_AWAY[3] + 60.0
    assert statistics.median(ds) < 20.0
    _assert_no_cliff(ds, 11.0, 90.0, 0.45)
    # 90 秒之後是慢慢收尾，不是掉到零再冒出一團
    h = _bins(ds)
    i90 = EDGES.index(90)
    assert all(h[i] > 0 for i in range(i90, EDGES.index(512)))


def test_continuous_no_dip_between_soon_and_called_away():
    """連續對話：soon 的尾巴跟被叫走之間不再凹陷。舊版 soon 最多約 140 秒、被叫走中位數 4 分鐘，
    對數分格 90–128 秒 534 筆、128–180 秒只剩 217 筆、180–256 秒又回到 308 筆；現在 64–256 秒相鄰兩格的比例都 ≥ 0.6。"""
    for seed in (11, 23):
        ds = [d for _, d in _sample(True, 40000, seed)]
        h = _bins(ds)
        idx = [EDGES.index(x) for x in (64, 90, 128, 180, 256)]
        for a, b in zip(idx, idx[1:]):
            assert h[b] >= 0.6 * h[a], (seed, EDGES[a], EDGES[b], h[a], h[b])
        _assert_no_cliff(ds, 45.0, 512.0, 0.4)                    # 也沒有「掉下去又彈回來」


def test_now_tier_sometimes_staring_at_phone():
    """now 檔偶爾剛好盯著手機：約 3–5% 低於 2.5 秒（舊版最快 2.5 秒，加上讀訊息、合併等待後低於 5.5 秒的只有 0.1%）。
    不會擠在 1 秒；危機照舊走 crisis_delay（1–5 秒）。"""
    rng = random.Random(4)
    ds = [decide._tier_delay("now", rng, None) for _ in range(40000)]
    fast = sum(d < 2.5 for d in ds) / len(ds)
    assert 0.03 <= fast <= 0.05, fast
    assert min(ds) >= 1.0 and sum(d <= 1.001 for d in ds) / len(ds) < 0.002
    lo, _hi = decide.tier_bounds("now")
    assert lo <= min(ds)
    tot = [d for _, d in _sample(False, 20000, 5)]
    assert sum(d < 5.5 for d in tot) / len(tot) > 0.005           # 整體回覆偶爾很快
    c = [rhythm.crisis_delay(rng) for _ in range(20000)]
    assert 1.0 <= min(c) and max(c) <= 5.0


def test_called_away_only_in_ordinary_moments():
    """被叫走只在一般閒聊/問句：難過、危機時不會。"""
    rng = random.Random(2)
    ctx = {"char": _char("xiaoyu"), "local_hour": 20, "heat_gap_s": 60.0, "silence_s": 20.0, "batch_text": "唉"}
    st, rel = CharacterState("xiaoyu"), Relationship("xiaoyu", 1, affection=50)
    for _ in range(3000):
        t = decide.plan_reply_timing(FREE, st, rel, Appraisal(user_emotion="難過"), rng, CFG, ctx)
        assert "called_away" not in t.reasons and t.delay_s < 200
        t = decide.plan_reply_timing(FREE, st, rel, Appraisal(distress_level=0.9), rng, CFG, ctx)
        assert t.delay_s <= 5.0


# ---------------------------------------------------------------- 2. 按表情
def test_react_delay_shape():
    """按表情前的閱讀延遲：多半 2–20 秒、中位數幾秒，偶爾拖到幾十秒以上（長尾），不會秒按。"""
    rng = random.Random(5)
    ds = [rhythm.react_delay("哈哈哈哈", rng) for _ in range(20000)]
    assert min(ds) >= 1.2
    assert 3.0 < statistics.median(ds) < 9.0
    inside = sum(2.0 <= d <= 20.0 for d in ds) / len(ds)
    assert 0.8 < inside < 0.97
    assert 0.03 < sum(d > 30 for d in ds) / len(ds) < 0.1
    assert max(ds) < 300.0


def test_late_ack_react_share_about_ten_percent():
    """晚回時先按表情：舊版約 36%，現在約一成；先回短句約 6%。"""
    for cid in ("xiaoyu", "boyu", "yiheng"):
        rs = decide.reply_style(_char(cid))
        rng = random.Random(cid)
        c = Counter(decide.late_ack(rs, rng) for _ in range(20000))
        react = c["react"] / 20000
        assert 0.05 < react < 0.13, (cid, react)
        assert c["short_ack"] / 20000 < 0.08
    s = _sample(False, 30000, 13)
    late = [t for t, _ in s if t.mode in ("late", "very_late")]
    share = sum(t.ack == "react" for t in late) / len(late)
    assert 0.05 < share < 0.15, share
    assert all(t.seen_marker == (t.ack is not None) for t in late)


async def test_free_react_waits_reading_time(env):
    """有空時只按表情：先等一段閱讀時間才按（舊版一律秒按）。"""
    env.appraisal = Appraisal(reply_need="react", react_emoji="😂")
    p = env.make()
    s = FakeSender()
    t0 = env.clock.now()
    await p.respond(CHAR, [msg(7, "哈哈哈")], s)
    assert s.reacts == [(7, "😂")]
    assert env.clock.now() - t0 >= 1.2
    assert "react_delayed" in await decisions(env)


async def test_late_ack_react_also_delayed(env, monkeypatch):
    """晚回前先按表情：也要等閱讀時間（不是排好晚回就秒按）。"""
    p = setup(env, monkeypatch, late_t(ack="react"))
    s = FakeSender()
    t0 = env.clock.now()
    await p.respond(CHAR, [msg(7, "在幹嘛")], s)
    assert len(s.reacts) == 1 and s.reacts[0][0] == 7
    assert env.clock.now() - t0 >= 1.2
    assert "late_ack_react_delayed" in await decisions(env)


# ---------------------------------------------------------------- 3. 均勻分佈 → 有形狀的分佈
def test_addendum_delay_shaped_with_soft_cap():
    """「對了」補話前的停頓：舊版均勻 20–60 秒（兩端硬邊界、中間平的）。現在多半 20–60 秒、兩邊有尾巴、軟上限。"""
    rng = random.Random(8)
    ds = [T.addendum_delay(rng) for _ in range(20000)]
    assert 28 < statistics.median(ds) < 40
    assert 0.03 < sum(d < 20 for d in ds) / len(ds) < 0.2
    assert 0.03 < sum(d > 60 for d in ds) / len(ds) < 0.2
    assert max(ds) <= T.ADDENDUM_SOFT[0] + T.ADDENDUM_SOFT[1]
    # 不是平的：中間那段比兩端密得多
    mid = sum(30 <= d < 40 for d in ds)
    edge = sum(50 <= d < 60 for d in ds)
    assert mid > 1.5 * edge
    # 尾端不堆積在同一個值
    top = max(ds)
    assert sum(d >= top - 1.0 for d in ds) / len(ds) < 0.005


def test_crisis_delay_shaped_keeps_five_second_cap():
    """危機秒回：上限 5 秒照舊，但不是均勻分佈（多半兩秒左右），也不會堆在 1 或 5 秒。"""
    rng = random.Random(4)
    ds = [rhythm.crisis_delay(rng) for _ in range(20000)]
    assert all(1.0 <= d <= 5.0 for d in ds)
    assert 1.8 < statistics.median(ds) < 2.7
    q = [sum(a <= d < a + 1 for d in ds) for a in (1, 2, 3, 4)]
    assert q[0] > 1.3 * q[3] and q[1] > 2 * q[3]              # 均勻分佈四格會差不多
    assert sum(d in (1.0, 5.0) for d in ds) / len(ds) < 0.002
    # plan_reply_timing / reply_delay 的危機路徑也用同一個分佈
    ap = Appraisal(distress_level=0.9)
    sleep = Activity("sleep", 0.0, 0, "idle")
    for _ in range(500):
        t = decide.plan_reply_timing(sleep, CharacterState("x"), Relationship("x", 1), ap, rng, CFG)
        assert 1.0 <= t.delay_s <= 5.0 and t.woken
        assert 1.0 <= decide.reply_delay(FREE, CharacterState("x"), Relationship("x", 1), ap, rng, CFG) <= 5.0


# ---------------------------------------------------------------- 4. short 字數軟上限
def test_short_char_limit_is_soft():
    """short 每則 19 字是斷崖（約 5% 剛好卡在上限）。現在每次的上限帶隨機，最常見的長度也只佔一小部分。"""
    rng = random.Random(6)
    mult = 1.3
    per = int(PLAN_LIMITS["short"][1] * mult)
    lens = Counter()
    for _ in range(6000):
        n = rng.randint(per - 4, per * 2)
        text = "".join(rng.choice("我你他是的了在有不這那就也都很好吃去看想說要會到人天今明") for _ in range(n))
        for b in _cap([text], "short", mult, None, rng):
            lens[len(b)] += 1
    total = sum(lens.values())
    assert max(lens) > per                                     # 有時候多寫幾個字
    assert min(lens) < per                                     # 有時候早一點收
    assert lens[per] / total < 0.13            # 全部都超過上限的極端輸入；舊版是 100% 卡在 per
    assert max(lens.values()) / total < 0.14                   # 沒有單一長度吃掉一大塊
    top = max(lens)
    assert sum(v for k, v in lens.items() if k >= top - 3) / total < 0.08   # 寫實的輸入（botdetect B）約 0.1%
    # 沒給 rng 時照舊（舊呼叫端不受影響）
    assert len(_cap(["欸" * 40], "short", mult, None)[0]) == per


def test_soft_char_limit_range():
    rng = random.Random(1)
    vals = [rhythm.soft_char_limit(19, rng) for _ in range(5000)]
    assert min(vals) >= round(19 * rhythm.SOFT_LIMIT_FROM) and max(vals) <= round(19 * rhythm.SOFT_LIMIT_TO)
    assert 18 <= statistics.median(vals) <= 21
