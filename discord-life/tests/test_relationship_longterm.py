"""關係數值與心事的長期曲線（一年後還像人）。

一年模擬是統計測試：固定亂數種子，只看大方向（多久接近 90、會不會到頂、淺互動的天花板、心事說完的時間）。
"""
import asyncio
import random
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from companion.behavior import life
from companion.config import load_characters, load_config
from companion.state import relationship as R
from companion.state.relationship import RelationshipStore
from companion.types import Appraisal
from state_helpers import FakeClock, FakeDB, make_char, ts

TZ = ZoneInfo("Asia/Taipei")
DAY = 86400.0
DEEP = ["我今天在公司被老闆唸了一頓，其實有點難過", "跟你說，我最近一直在想要不要換工作", "哈哈今天吃到超好吃的拉麵，排了半小時",
        "我媽又打來問我什麼時候結婚，好煩喔", "下班好累，想直接躺平", "你今天在幹嘛"]
SHORT = ["嗯", "哈哈", "喔", "好喔", "嗯嗯"]


def run(c):
    return asyncio.run(c)


def mk():
    db, clock = FakeDB(), FakeClock(ts(2027, 1, 1, 21))
    store = RelationshipStore(db, clock)
    turns = {"n": 0}

    async def recent_turns(cid, uid):
        return turns["n"]
    store._recent_turns = recent_turns
    return store, clock, db, turns


def deep_ap(text):
    deep = "跟你說" in text or "難過" in text or "煩" in text
    return Appraisal(reply_need="deep" if deep else "normal", intensity=0.4 if deep else 0.2,
                     affection_delta=0.6 if deep else 0.3)


async def simulate(char, profile, days=365, seed=0, per_day=12):
    """照 profile 模擬一年；回傳每天結束時的 (affection, trust, familiarity, stage) 與心事說出的日子。
    心事的判斷照 _secret_turn 的規則（解鎖門檻、兩段間隔、每輪機率、對方有在分享）。"""
    store, clock, _, turns = mk()
    rng = random.Random(seed)
    secrets = life.secrets_of(char)
    told, last_told, last_try = {}, 0.0, 0.0
    series = []
    start = date(2027, 1, 1)
    for day in range(days):
        d = start + timedelta(days=day)
        active, n = True, per_day
        if profile == "weekly":
            active = d.weekday() in (2, 5)
        elif profile == "light":
            active, n = rng.random() < 0.4, 8
        elif profile == "ghost":
            active = day < 90 or day >= 300
        base = datetime(d.year, d.month, d.day, 21, 0, tzinfo=TZ).timestamp()
        if active:
            for i in range(n):
                clock.t = base + i * 90
                turns["n"] = min(i // 2, 5)
                if profile == "short":
                    text, ap = rng.choice(SHORT), Appraisal(reply_need="short", intensity=0.05)
                else:
                    text = rng.choice(DEEP)
                    ap = deep_ap(text)
                rel = await store.on_interaction(char, 1, ap, text=text)
                nxt = next((s for s in secrets if s["id"] not in told), None)
                if nxt and life.secret_unlocked(nxt, rel) and i >= 6 and ap.reply_need != "short":
                    gap_ok = not last_told or clock.t - last_told >= life.secret_gap_s(rel)
                    if gap_ok and clock.t - last_try >= life.SECRET_TRY_S:
                        p = life.secret_chance(21, deep=ap.reply_need == "deep", lean=False,
                                               reciprocity=life.reciprocity_mult(True, False))
                        if rng.random() < p:
                            told[nxt["id"]], last_told, last_try = day, clock.t, clock.t
        else:
            clock.t = base
            await store.update_longing(char, 1)
        r = await store.get(char.id, 1)
        series.append((r.affection, r.trust, r.familiarity, r.stage))
    return series, told


@pytest.fixture(scope="module")
def xiaoyu():
    return load_characters(load_config())["xiaoyu"]


def first_day(series, pred):
    return next((i for i, x in enumerate(series) if pred(x)), None)


# ================================================================ 單元：邊際遞減與淺互動天花板
def test_growth_factor_diminishes():
    f = [R.growth_factor("aff", v) for v in (0, 20, 50, 80, 95, 100)]
    assert f == sorted(f, reverse=True) and f[0] == 1.0 and f[-1] == 0.0
    assert R.growth_factor("trust", 90) < 0.05


def test_depth_ceiling_for_shallow_chat():
    shallow = R.interaction_depth("嗯", Appraisal(reply_need="short", intensity=0.05), turns=5)
    deep = R.interaction_depth("跟你說，我其實最近工作壓力很大，老闆一直改需求", Appraisal(intensity=0.4))
    assert 40 <= R.depth_ceiling("fam", shallow) <= 50
    assert R.depth_ceiling("trust", shallow) < 45            # 光靠短句到不了 close 的信任門檻
    assert R.depth_ceiling("fam", deep) == 100.0
    assert R.ceiling_room("fam", 46, shallow) == 0.0 and R.ceiling_room("fam", 20, shallow) == 1.0


# ================================================================ 舊資料相容：已經 100 的人不會被打下來
def test_legacy_maxed_relationship_falls_slowly():
    store, clock, db, _ = mk()
    ch = make_char(stance="普通的上班族")
    run(store.get("mei", 1))
    run(db.execute("UPDATE relationships SET affection=100, trust=100, familiarity=100, stage='close', "
                   f"last_interaction_at={clock.now() - 3600} WHERE character_id='mei' AND user_id=1"))
    rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[0]), text=DEEP[0]))
    assert rel.affection > 99.9 and rel.trust > 99.9 and rel.familiarity > 99.9 and rel.stage == "close"
    for _ in range(30):                                      # 每天照常認真聊
        clock.advance(DAY)
        rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text=DEEP[1]))
    for k in ("affection", "trust", "familiarity"):
        v = getattr(rel, k)
        assert 95.0 <= v < 98.5, k                           # 慢慢回落，不是平線也不是一次打下來
    assert rel.stage == "close"


# ================================================================ 自然起伏：一陣子沒深聊，好感微降
def test_affection_drifts_without_deep_talk():
    store, clock, db, _ = mk()
    ch = make_char(stance="普通的上班族")
    run(store.get("mei", 1))
    run(store.on_interaction(ch, 1, deep_ap(DEEP[0]), text=DEEP[0]))
    run(db.execute("UPDATE relationships SET affection=70, trust=60, familiarity=60 WHERE character_id='mei' AND user_id=1"))
    rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text=DEEP[1]))     # 深聊一次
    a0 = rel.affection
    for _ in range(10):                                      # 之後十天每天只回「嗯」
        clock.advance(DAY)
        rel = run(store.on_interaction(ch, 1, Appraisal(reply_need="short"), text="嗯"))
    assert a0 - 4.0 < rel.affection < a0 - 1.0               # 微降，不是崩掉
    for _ in range(200):
        clock.advance(DAY)
        rel = run(store.on_interaction(ch, 1, Appraisal(reply_need="short"), text="嗯"))
    assert rel.affection >= a0 * R.DRIFT_FLOOR_RATIO - 0.5   # 有底線


def test_update_longing_alone_does_not_drift_within_two_weeks():
    store, clock, db, _ = mk()
    ch = make_char()
    run(store.on_interaction(ch, 1, Appraisal()))
    a = run(store.get("mei", 1)).affection
    clock.advance(10 * DAY)
    assert run(store.update_longing(ch, 1)).affection == a


# ================================================================ 久別重逢：補回來比當初累積慢
def test_reunion_recovers_slower_than_first_time():
    def gain_over_week(gap_days):
        store, clock, db, _ = mk()
        ch = make_char(stance="普通的上班族")
        run(store.on_interaction(ch, 1, deep_ap(DEEP[0]), text=DEEP[0]))
        run(db.execute("UPDATE relationships SET affection=55, trust=55, familiarity=55 WHERE character_id='mei' AND user_id=1"))
        run(store.on_interaction(ch, 1, deep_ap(DEEP[0]), text=DEEP[0]))
        clock.advance(gap_days * DAY)
        run(store.update_longing(ch, 1))
        run(db.execute("UPDATE relationships SET affection=55, trust=55, familiarity=55 WHERE character_id='mei' AND user_id=1"))
        before = run(store.get("mei", 1))
        for _ in range(7):
            for i in range(12):
                clock.advance(90)
                rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[i % 2]), text=DEEP[i % 2]))
            clock.advance(DAY - 12 * 90)
        return rel.familiarity - before.familiarity, rel.trust - before.trust
    fam_back, trust_back = gain_over_week(60)
    fam_cont, trust_cont = gain_over_week(1)
    assert fam_back < fam_cont * 0.7 and trust_back < trust_cont * 0.7


# ================================================================ 一年模擬（統計）
def test_year_engaged_daily_reaches_90_slowly_and_never_tops_out(xiaoyu):
    series, told = run(simulate(xiaoyu, "engaged"))
    for k in range(3):
        d90 = first_day(series, lambda x: x[k] >= 88)
        assert d90 is None or d90 >= 150, (k, d90)                # 半年左右才接近 90
        assert series[119][k] < 88                                # 四個月還沒到
        assert series[270][k] >= 78                               # 九個月時已經很高
        assert max(x[k] for x in series) < 97                     # 一整年都沒到頂（不是平線）
        assert series[364][k] > series[180][k]                    # 後半年還在動
    assert series[364][3] == "close"


def test_year_short_replies_never_become_close(xiaoyu):
    series, _ = run(simulate(xiaoyu, "short"))
    assert all(x[3] != "close" for x in series)
    assert max(x[2] for x in series) <= 50                       # 熟悉度有天花板
    assert max(x[1] for x in series) < 45


def test_year_light_profile_has_visible_ups_and_downs(xiaoyu):
    series, _ = run(simulate(xiaoyu, "light"))
    aff = [x[0] for x in series]
    drops = [i for i in range(127, 365) if aff[i] < aff[i - 7] - 0.3]
    assert len(drops) >= 5                                       # 半年後還看得到起伏
    assert max(aff) < 85


def test_year_ghost_and_return_recovers_slowly(xiaoyu):
    series, _ = run(simulate(xiaoyu, "ghost"))
    low, peak = series[299][0], series[89][0]
    assert low < peak - 10                                       # 失聯半年明顯淡掉
    assert series[306][0] < low + 4                              # 回來一週不會馬上補回去
    assert series[364][0] < peak                                 # 兩個月也還沒回到原本


def test_year_secrets_pace_engaged(xiaoyu):
    series, told = run(simulate(xiaoyu, "engaged"))
    days = [told.get(s["id"]) for s in life.secrets_of(xiaoyu)]
    assert len(days) == 5 and None not in days, told
    assert 120 <= days[-1] <= 240, days                          # 每天認真聊：四到八個月說完
    assert all(b - a >= 21 for a, b in zip(days, days[1:])), days  # 兩段之間至少三週


def test_year_secrets_pace_twice_a_week(xiaoyu):
    _, told = run(simulate(xiaoyu, "weekly", per_day=15))
    assert 2 <= len(told) <= 3, told                             # 每週聊兩次：一年說出兩三段


def test_secret_gap_scales_with_depth():
    from companion.types import Relationship
    shallow = Relationship("c", 1, trust=30, familiarity=30)
    deep = Relationship("c", 1, trust=95, familiarity=95)
    g1, g2 = life.secret_gap_s(shallow) / DAY, life.secret_gap_s(deep) / DAY
    assert 21 <= g2 < g1 <= 45
