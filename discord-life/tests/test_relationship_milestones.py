"""close 之後的質變里程碑：解鎖條件、一年模擬的解鎖時間分佈、失聯後收起親密提示、舊資料重算。"""
import asyncio
import json
import random
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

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
START = ts(2027, 1, 1, 21)


def run(c):
    return asyncio.run(c)


def mk():
    db, clock = FakeDB(), FakeClock(START)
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
    """回傳 {里程碑: 第幾天解鎖}、每天結束時的階段、store/clock（之後可以接著測）。"""
    store, clock, _, turns = mk()
    rng = random.Random(seed)
    unlocked, stages = {}, []
    start = date(2027, 1, 1)
    for day in range(days):
        d = start + timedelta(days=day)
        active, n = True, per_day
        if profile == "weekly":
            active = d.weekday() in (2, 5)
        elif profile == "light":
            active, n = rng.random() < 0.4, 8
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
        else:
            clock.t = base
            rel = await store.update_longing(char, 1)
        for name in getattr(rel, "milestones", {}) or {}:
            unlocked.setdefault(name, day)
        stages.append(rel.stage)
    return unlocked, stages, store, clock


@pytest.fixture(scope="module")
def xiaoyu():
    return load_characters(load_config())["xiaoyu"]


@pytest.fixture(scope="module")
def engaged_year(xiaoyu):
    return run(simulate(xiaoyu, "engaged"))


# ================================================================ 一年模擬（統計）
def test_year_daily_unlocks_spread_between_day_60_and_300(engaged_year):
    unlocked, stages, _, _ = engaged_year
    close_day = stages.index("close")
    days = sorted(unlocked.values())
    assert len(days) >= 4                                   # 會說我們、糗事、梗、直說…陸續出現
    assert all(60 <= d <= 300 for d in days), unlocked
    assert all(d >= close_day for d in days)                # 都在 close 之後
    assert days[-1] - days[0] >= 120                        # 分散，不是一次全部解鎖
    gaps = [b - a for a, b in zip(days, days[1:])]
    assert max(gaps) <= 90                                  # close 之後的半年裡一直有新東西
    assert {"joke", "honest", "we", "vulnerable", "anniversary"} <= set(unlocked)


def test_year_short_replies_unlock_nothing(xiaoyu):
    unlocked, stages, _, _ = run(simulate(xiaoyu, "short"))
    assert unlocked == {} and "close" not in stages


@pytest.mark.parametrize("profile", ["weekly", "light"])
def test_year_intermittent_unlocks_slower(xiaoyu, engaged_year, profile):
    fast, _, _, _ = engaged_year
    slow, _, _, _ = run(simulate(xiaoyu, profile, seed=1))
    assert len(slow) < len(fast)
    for name, d in slow.items():
        assert d > fast[name], (name, d, fast[name])


# ================================================================ 失聯後收起親密提示
def test_long_absence_hides_intimate_hints_then_restores(xiaoyu, engaged_year):
    unlocked, _, store, clock = engaged_year
    assert "we" in unlocked and "joke" in unlocked
    clock.t += 70 * DAY                                     # 失聯 70 天
    rel = run(store.update_longing(xiaoyu, 1))
    desc = store.describe(xiaoyu, rel)
    assert "我們" not in desc and "梗" not in desc
    assert set(rel.milestones) >= {"we", "joke"}            # 已解鎖的不會因為數值回落而消失
    rel = run(store.on_interaction(xiaoyu, 1, deep_ap(DEEP[1]), text=DEEP[1]))     # 回來了，先別裝熟
    for _ in range(40):
        assert "我們" not in store.describe(xiaoyu, rel) and "梗" not in store.describe(xiaoyu, rel)
        clock.t += 3600
    clock.t += R.MS_COOL_DAYS * DAY
    rel = run(store.on_interaction(xiaoyu, 1, deep_ap(DEEP[1]), text=DEEP[1]))
    seen = set()
    for _ in range(6):                                      # 輪替幾天，親密提示回來了
        seen.add(store.describe(xiaoyu, rel))
        clock.t += DAY
    assert any("我們" in s or "梗" in s for s in seen)


# ================================================================ 提示內容
def test_hints_short_fresh_first_and_rotate():
    now = START
    un = {n: now - 100 * DAY for n in R.MILESTONES}
    hints = R.milestone_hints(un, now)
    assert len(hints) == R.MS_MAX_HINTS and sum(len(h) for h in hints) <= 50    # 約 ≤60 token
    un["we"] = now - DAY                                    # 剛解鎖：用明顯一點的說法、排第一
    assert R.milestone_hints(un, now)[0] == R.MS_HINTS["we"][1]
    un["we"] = now - 100 * DAY
    days = {tuple(R.milestone_hints(un, now + i * DAY)) for i in range(6)}
    assert len(days) >= 3                                   # 每天輪替，不會一直講同一句
    assert R.milestone_hints({}, now) == []
    assert all("我們" not in h for h in R.milestone_hints({"we": now - 9 * DAY}, now, tension=0.5))


def test_describe_without_milestones_unchanged():
    store, clock, _, _ = mk()
    ch = make_char()
    rel = run(store.on_interaction(ch, 1, Appraisal(), text="你好"))
    assert rel.milestones == {}
    assert store.describe(ch, rel) == "你們才剛認識，還不熟，保持禮貌和一點距離"


# ================================================================ 解鎖條件
def _close(store, db, ch, **ms):
    run(store.on_interaction(ch, 1, deep_ap(DEEP[0]), text=DEEP[0]))
    run(db.execute("UPDATE relationships SET affection=80, trust=80, familiarity=80, stage='close', msg_count=2000 "
                   "WHERE character_id='mei' AND user_id=1"))
    d = {"v": 1, "first_at": store.clock.now(), "deep_days": 0, "day": "", "day_deep": 0, "fun": 0, "vuln": 0,
         "fight_at": 0.0, "made_up": 0, "made_up_at": 0.0, "cool_until": 0.0, "unlocked": {}}
    d.update(ms)
    run(db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", ("relms:mei:1", json.dumps(d))))


def test_requires_close_stage_and_persists_after_drop():
    store, clock, db, _ = mk()
    ch = make_char(stance="普通的上班族")
    _close(store, db, ch, deep_days=200, fun=50, vuln=50, first_at=clock.now() - 200 * DAY)
    rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text=DEEP[1]))
    assert {"joke", "honest", "we", "anniversary"} <= set(rel.milestones)
    assert "vulnerable" not in rel.milestones               # 認真聊的天數還不夠
    run(db.execute("UPDATE relationships SET affection=30, trust=30, familiarity=30, stage='stranger' "
                   "WHERE character_id='mei' AND user_id=1"))
    rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text=DEEP[1]))
    assert {"joke", "honest", "we", "anniversary"} <= set(rel.milestones)


def test_not_close_never_unlocks():
    store, clock, db, _ = mk()
    ch = make_char()
    _close(store, db, ch, deep_days=300, fun=99, vuln=99, first_at=clock.now() - 300 * DAY)
    run(db.execute("UPDATE relationships SET affection=40, trust=40, familiarity=40, stage='acquaintance' "
                   "WHERE character_id='mei' AND user_id=1"))
    rel = run(store.on_interaction(ch, 1, Appraisal(reply_need="short"), text="嗯"))
    assert rel.milestones == {}


def test_fight_then_make_up_unlocks_steady():
    store, clock, db, _ = mk()
    ch = make_char(stance="普通的上班族")
    run(db.execute("ALTER TABLE relationships ADD COLUMN tension REAL"))
    _close(store, db, ch, deep_days=80)

    def tension(v):
        run(db.execute("UPDATE relationships SET tension=? WHERE character_id='mei' AND user_id=1", (v,)))
    tension(0.6)                                            # 吵起來
    run(store.on_interaction(ch, 1, Appraisal(affection_delta=-1.0, directed_hostility=0.6), text="你很煩欸"))
    clock.advance(3600)
    tension(0.0)                                            # 道歉和好
    rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text="對不起啦，剛剛是我太衝了"))
    assert "steady" not in rel.milestones                   # 剛和好還沒穩
    clock.advance(R.MS_STEADY_AFTER_DAYS * DAY + 60)
    rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text=DEEP[1]))
    assert "steady" in rel.milestones
    ms = json.loads(run(db.fetchone("SELECT value FROM kv WHERE key='relms:mei:1'"))["value"])
    assert ms["made_up"] == 1


def test_tension_that_just_fades_is_not_making_up():
    store, clock, db, _ = mk()
    ch = make_char(stance="普通的上班族")
    run(db.execute("ALTER TABLE relationships ADD COLUMN tension REAL"))
    _close(store, db, ch, deep_days=80)
    run(db.execute("UPDATE relationships SET tension=0.6 WHERE character_id='mei' AND user_id=1"))
    run(store.on_interaction(ch, 1, Appraisal(affection_delta=-1.0), text="隨便你"))
    run(db.execute("UPDATE relationships SET tension=0 WHERE character_id='mei' AND user_id=1"))
    clock.advance((R.MS_MAKEUP_WINDOW_DAYS + 5) * DAY)      # 冷處理好幾天，氣自己消了
    for _ in range(20):
        rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text=DEEP[1]))
        clock.advance(DAY)
    assert "steady" not in rel.milestones


def test_trust_dip_counts_as_making_up():
    store, clock, db, _ = mk()
    ch = make_char(stance="普通的上班族")
    _close(store, db, ch, deep_days=80)
    run(store.trust_dip(ch, 1, 5.0))
    clock.advance(R.MS_STEADY_AFTER_DAYS * DAY + 60)
    rel = run(store.on_interaction(ch, 1, deep_ap(DEEP[1]), text=DEEP[1]))
    assert "steady" in rel.milestones


# ================================================================ 舊資料相容：沒有紀錄的人照條件重算
def test_legacy_backfill_from_messages():
    store, clock, db, _ = mk()
    ch = make_char(stance="普通的上班族")
    run(db.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, author_id INTEGER, "
                   "role TEXT, content TEXT, created_at REAL, scope_key TEXT)"))
    rows = []
    for day in range(200):                                  # 過去 200 天每天認真聊幾句
        t0 = clock.now() - (200 - day) * DAY
        for i, text in enumerate(DEEP[:4]):
            rows.append(("mei", 1, "user", text, t0 + i * 60, "dm:1"))
    run(db.executemany("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                       "VALUES (?,?,?,?,?,?)", rows))
    run(store.get("mei", 1))
    run(db.execute("UPDATE relationships SET affection=85, trust=85, familiarity=85, stage='close', msg_count=800, "
                   f"last_interaction_at={clock.now() - 3600} WHERE character_id='mei' AND user_id=1"))
    run(db.execute("DELETE FROM kv WHERE key='relms:mei:1'"))
    rel = run(store.get("mei", 1))
    assert {"joke", "honest", "we", "anniversary"} <= set(rel.milestones)
    ms = json.loads(run(db.fetchone("SELECT value FROM kv WHERE key='relms:mei:1'"))["value"])
    assert 190 <= ms["deep_days"] <= 200 and ms["first_at"] < clock.now() - 199 * DAY


def test_legacy_without_messages_estimates_from_msg_count():
    store, clock, db, _ = mk()
    run(store.get("mei", 1))
    run(db.execute("UPDATE relationships SET affection=85, trust=85, familiarity=85, stage='close', msg_count=4000, "
                   f"last_interaction_at={clock.now() - 3600} WHERE character_id='mei' AND user_id=1"))
    rel = run(store.get("mei", 1))
    assert len(rel.milestones) >= 3
    run(store.get("mei", 2))
    run(db.execute("UPDATE relationships SET stage='acquaintance', msg_count=4000 WHERE user_id=2"))
    assert run(store.get("mei", 2)).milestones == {}       # 沒親近過的舊使用者：不粗估
