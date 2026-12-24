"""時間節奏：區間打字速度、構思時間、氣泡間停頓、軟上限、起床到看手機、重抽避免邊界堆積。"""
import random
import statistics

from companion.behavior import decide
from companion.behavior.rhythm import (WAKE_PHONE_MAX_S, bounded_lognormal, read_delay, soft_cap, tailed_delay,
                                       wake_due, wake_phone_delay, wake_phone_median_min)
from companion.behavior.typing import (_DEFAULT_CPS, COMPOSE_MAX, TYPING_ROOM, TYPING_SOFT_CAP, _cps_range, bubble_gap, compose_delay,
                                      typing_delay)
from companion.state.schedule import Scheduler
from companion.types import CharacterState, Obj


def _char(cps, **extra):
    return Obj({"id": "c", "speech_style": {"typing_cps": cps}, **extra})


ST = CharacterState("c", energy=0.8)


# ---------------------------------------------------------------- 打字
def test_typing_cps_interval_and_single_number_compat():
    rng = random.Random(1)
    text = "今天下班要不要一起去吃那家拉麵"
    slow = [typing_delay(text, _char([2.0, 2.5]), ST, rng) for _ in range(400)]
    fast = [typing_delay(text, _char([8.0, 9.0]), ST, rng) for _ in range(400)]
    single = [typing_delay(text, _char(5.0), ST, rng) for _ in range(400)]   # 舊格式：單一數字
    wide = [typing_delay(text, _char([2.0, 9.0]), ST, rng) for _ in range(400)]
    assert statistics.median(slow) > statistics.median(single) > statistics.median(fast)
    # 單一數字也有雜訊（不再是同一個值），區間越寬分散越大
    assert len({round(d, 3) for d in single}) > 300
    assert statistics.pstdev(wide) > statistics.pstdev(single)


def test_typing_soft_cap_not_pinned_at_cap():
    rng = random.Random(2)
    long_text = "欸" * 120
    ds = [typing_delay(long_text, _char([3.0, 5.0]), CharacterState("c", energy=0.2), rng) for _ in range(500)]
    assert all(TYPING_SOFT_CAP < d < TYPING_SOFT_CAP + TYPING_ROOM for d in ds)   # 超過軟上限但有合理上限
    assert sum(1 for d in ds if abs(d - TYPING_SOFT_CAP) < 1e-6) == 0             # 不會剛好卡在軟上限
    assert len({round(d, 2) for d in ds}) > 200
    # 軟上限本身：單調遞增、增長遞減、漸近 cap+room
    xs = [10, 15, 20, 30, 60, 80]
    ys = [soft_cap(x, 15, 10) for x in xs]
    assert ys == sorted(ys) and ys[0] == 10 and ys[-1] < 25
    assert (ys[3] - ys[2]) < (30 - 20)


def test_compose_delay_scales_with_length_and_has_tail():
    rng = random.Random(3)
    short = [compose_delay("嗯", _char(5), ST, rng) for _ in range(1000)]
    long_ = [compose_delay("欸" * 80, _char(5), ST, rng) for _ in range(1000)]
    tired = [compose_delay("欸" * 80, _char(5), CharacterState("c", energy=0.0), rng) for _ in range(1000)]
    assert statistics.median(short) < statistics.median(long_) < statistics.median(tired)
    med = statistics.median(long_)
    assert max(long_) > 2.5 * med                 # 長尾：偶爾想很久
    assert all(0.3 <= d <= 8.0 for d in short + long_ + tired)   # 上限約 8 秒


def test_compose_delay_short_and_weakly_tied_to_length():
    """構思時間：上限約 8 秒、多半一兩秒；跟字數只是弱相關（200 字的中位數不到 1 字的 2.5 倍）。"""
    rng = random.Random(31)
    med = {n: statistics.median(compose_delay("欸" * n, _char(5), ST, rng) for _ in range(2000)) for n in (1, 50, 200)}
    assert med[1] < med[50] < med[200]
    assert med[200] < 2.5 * med[1] and med[200] < 3.5
    many = [compose_delay("欸" * 150, _char(5), CharacterState("c", energy=0.0), rng) for _ in range(3000)]
    assert max(many) <= COMPOSE_MAX and statistics.median(many) < 4.0


def test_typing_cps_string_parsing(caplog):
    assert _cps_range(_char("4.5")) == (4.5, 4.5)
    assert _cps_range(_char("3-6")) == (3.0, 6.0)
    assert _cps_range(_char("6, 3")) == (3.0, 6.0)
    assert _cps_range(_char("2.5~4")) == (2.5, 4.0)
    assert _cps_range(_char([2, 5])) == (2.0, 5.0)
    assert _cps_range(_char(7)) == (7.0, 7.0)
    assert _cps_range(_char(["4"])) == (4.0, 4.0)
    with caplog.at_level("WARNING"):
        assert _cps_range(_char("很快")) == _DEFAULT_CPS
        assert _cps_range(_char("0")) == _DEFAULT_CPS
    assert "typing_cps" in caplog.text
    # 字串區間真的有用到（不是被當成預設）
    rng = random.Random(32)
    text = "今天下班要不要一起去吃那家拉麵"
    slow = statistics.median(typing_delay(text, _char("1-1.5"), ST, rng) for _ in range(300))
    fast = statistics.median(typing_delay(text, _char("9-10"), ST, rng) for _ in range(300))
    assert slow > 2 * fast


def test_soft_cap_no_spike_near_asymptote():
    """遠超過軟上限的值不會全擠在 cap+room 附近：150 字很慢的打字，最後 1 秒不到三成；讀 400 字也不會一律 12.00。"""
    rng = random.Random(33)
    ds = [typing_delay("欸" * 150, _char([1.5, 2.5]), CharacterState("c", energy=0.5), rng) for _ in range(3000)]
    top = TYPING_SOFT_CAP + TYPING_ROOM
    assert all(TYPING_SOFT_CAP < d < top for d in ds)
    assert sum(1 for d in ds if top - 1.0 <= d <= top) / len(ds) < 0.3
    assert statistics.pstdev(ds) > 0.7
    rd = [read_delay("一" * 400, rng) for _ in range(1000)]
    assert all(8.0 < d <= 12.0 for d in rd)
    assert sum(1 for d in rd if d >= 11.99) / len(rd) < 0.1 and statistics.pstdev(rd) > 0.3
    # 不給 rng 時行為不變（確定性）
    assert soft_cap(40, 15, 10) == soft_cap(40, 15, 10)


def test_bubble_gap_varies_with_tail():
    rng = random.Random(4)
    gs = [bubble_gap(rng) for _ in range(2000)]
    assert 0.4 < statistics.median(gs) < 1.2
    assert min(gs) >= 0.15 and max(gs) < 25
    assert max(gs) > 4 * statistics.median(gs)
    assert len({round(g, 3) for g in gs}) > 800


def test_read_delay_proportional_and_small():
    rng = random.Random(5)
    assert read_delay("", rng) == 0.0
    ten = [read_delay("一" * 10, rng) for _ in range(300)]
    assert all(0.3 <= d <= 0.8 for d in ten)
    assert statistics.mean(read_delay("一" * 60, rng) for _ in range(300)) > 4 * statistics.mean(ten)
    assert read_delay("一" * 5000, rng) <= 12.0


# ---------------------------------------------------------------- 起床
def test_wake_phone_delay_median_and_cap():
    rng = random.Random(6)
    ch = Obj({"id": "c", "temperament": {"sociability": 0.5}})
    ds = [wake_phone_delay(ch, rng) for _ in range(3000)]
    med_min = statistics.median(ds) / 60
    assert 10 <= med_min <= 40
    assert max(ds) <= WAKE_PHONE_MAX_S and min(ds) >= 60
    assert sum(1 for d in ds if d == WAKE_PHONE_MAX_S) == 0       # 重抽：不會堆在上限
    # 依角色不同：愛社交的早看手機；可用 reply_style.wake_phone_min 指定
    social = Obj({"temperament": {"sociability": 1.0}})
    loner = Obj({"temperament": {"sociability": 0.0}})
    assert wake_phone_median_min(social) == 10 and wake_phone_median_min(loner) == 40
    assert wake_phone_median_min(Obj({"reply_style": {"wake_phone_min": 25}})) == 25


def test_wake_due_staggers_users_and_is_deterministic():
    ch = Obj({"id": "xiaoyu", "temperament": {"sociability": 0.5}})
    wake = 1_800_000_000.0
    dues = [wake_due(ch, uid, wake) for uid in range(1, 21)]
    assert all(d > wake + 60 for d in dues)
    assert len({round(d) for d in dues}) == 20                    # 每個人錯開，不同一刻全回
    assert max(dues) - min(dues) > 60
    assert wake_due(ch, 3, wake) == wake_due(ch, 3, wake)        # 同人同次起床重排 → 時間不變
    assert wake_due(ch, 3, wake) != wake_due(ch, 3, wake + 86400)  # 不同天不一樣


def test_weekend_wake_jitter_larger():
    sched = {"jitter_min": 20, "weekday": [{"start": "01:00", "end": "09:00", "activity": "sleep"}]}
    blk = sched["weekday"][0]
    assert Scheduler._block_jitter(sched, blk, "weekday") == 20
    assert Scheduler._block_jitter(sched, blk, "weekend") == 30
    assert Scheduler._block_jitter({**sched, "weekend_jitter_scale": 2}, blk, "weekend") == 40
    # 時段自己的 jitter_min 優先；假日有自己的時段表就照寫的
    own = {"start": "04:00", "end": "12:30", "activity": "sleep", "jitter_min": 60}
    assert Scheduler._block_jitter({"jitter_min": 20, "weekend": [own]}, own, "weekend") == 60
    assert Scheduler._block_jitter({"jitter_min": 20}, {**own, "jitter_min": 45}, "weekday") == 45
    assert Scheduler._block_jitter({"jitter_min": 0}, blk, "weekend") == 0       # 0 永遠是 0


# ---------------------------------------------------------------- 分佈：不在邊界堆積
def test_bounded_lognormal_no_boundary_pileup():
    rng = random.Random(7)
    xs = [bounded_lognormal(rng, 9.0, 0.6, 3.0, 40.0) for _ in range(20000)]
    assert all(3.0 <= x <= 40.0 for x in xs)
    at_edge = sum(1 for x in xs if x in (3.0, 40.0))
    assert at_edge / len(xs) < 0.001
    # 對照：直接 clamp 會在下限堆出約 3% 的尖峰
    rng = random.Random(7)
    clamped = [max(3.0, min(40.0, 9.0 * 2.718281828 ** rng.gauss(0, 0.6))) for _ in range(20000)]
    assert sum(1 for x in clamped if x in (3.0, 40.0)) / len(clamped) > 0.02


def test_tier_delay_no_boundary_pileup():
    rng = random.Random(8)
    for tier in ("now", "soon", "late", "very_late"):
        lo, hi = decide.tier_bounds(tier)
        ds = [decide._tier_delay(tier, rng, None, sigma_mult=1.3) for _ in range(5000)]
        assert all(lo <= d <= hi for d in ds)
        assert sum(1 for d in ds if d in (lo, hi)) / len(ds) < 0.002


def test_tailed_delay_replaces_uniform():
    rng = random.Random(9)
    ds = [tailed_delay(rng, 2.0, 12.0) for _ in range(5000)]
    assert 4.0 < statistics.median(ds) < 5.8                      # 幾何平均 ≈ 4.9
    inside = sum(1 for d in ds if 2.0 <= d <= 12.0) / len(ds)
    assert 0.8 < inside < 0.97
    assert sum(1 for d in ds if d > 12.0) > 0                      # 有尾巴
    assert min(ds) >= 1.2 and max(ds) <= 30.0
    assert sum(1 for d in ds if d in (1.2, 30.0)) / len(ds) < 0.002
