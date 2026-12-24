"""每日額度用「乘過邊際遞減之後的實際變化量」扣，正向、負向各自有上限（審查員 t_rel.py 實測改寫）。

以前先用乘之前的量扣額度、而且正負互抵：同一天先聊得很好（額度用光、實際只加一點點）再吵架，
好感一天掉 5.4、信任掉 1.9（上限 3 / 1.5）；每 60 天吵一次，一年後好感停在 75（不吵 93.6）。"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from companion.state.relationship import CAPS, NEG_CAPS, RelationshipStore
from companion.types import Appraisal
from state_helpers import FakeClock, FakeDB, make_char, ts

TZ = ZoneInfo("Asia/Taipei")
DEEP = "我今天在公司被老闆唸了一頓，其實有點難過，跟你說我最近一直在想要不要換工作"
HOST = "你很煩欸，閉嘴啦，跟你講話真的很浪費時間"


def ap_pos():
    return Appraisal(reply_need="deep", intensity=0.4, affection_delta=0.6)


def ap_neg():
    return Appraisal(reply_need="normal", intensity=0.6, affection_delta=-2.0, directed_hostility=0.5)


def _store(start=None):
    db, clock = FakeDB(), FakeClock(ts(2027, 1, 1, 21))
    st = RelationshipStore(db, clock)

    async def turns(c, u):
        return 3
    st._recent_turns = turns
    if start:
        a, t, f = start
        db.c.execute("INSERT INTO relationships VALUES(?,?,?,?,?,0,'close',NULL,?,500,NULL)",
                     ("mei", 1, a, t, f, clock.t - 86400))
        db.c.commit()
    return st, clock


async def _simulate(profile: str, days: int = 365, start=None):
    """回傳 (年底的 rel, 單日最大好感跌幅, 單日最大信任跌幅)。"""
    st, clock = _store(start)
    ch = make_char()
    prev, max_aff_drop, max_trust_drop, rel = None, 0.0, 0.0, None
    for day in range(days):
        d = date(2027, 1, 1) + timedelta(days=day)
        base = datetime(d.year, d.month, d.day, 21, tzinfo=TZ).timestamp()
        if profile == "quarrel" and day % 60 in (30, 31, 32):
            acts = ["p"] * 6 + ["n"] * 6        # 同一天先聊得很好、再吵架
        else:
            acts = ["p"] * 10
        start_of_day = None
        for i, a in enumerate(acts):
            clock.t = base + i * 90
            if start_of_day is None:
                cur = await st.get("mei", 1)
                start_of_day = (cur.affection, cur.trust)
            rel = await st.on_interaction(ch, 1, ap_pos() if a == "p" else ap_neg(), text=DEEP if a == "p" else HOST)
        if prev is not None:
            max_aff_drop = max(max_aff_drop, start_of_day[0] - rel.affection)
            max_trust_drop = max(max_trust_drop, start_of_day[1] - rel.trust)
        prev = rel
    return rel, max_aff_drop, max_trust_drop


def test_good_then_quarrel_same_day_respects_negative_caps():
    async def go():
        st, clock = _store(start=(80.0, 80.0, 80.0))
        ch = make_char()
        for i in range(6):
            clock.advance(90)
            await st.on_interaction(ch, 1, ap_pos(), text=DEEP)
        mid = await st.get("mei", 1)
        for i in range(20):
            clock.advance(90)
            rel = await st.on_interaction(ch, 1, ap_neg(), text=HOST)
        assert mid.affection - rel.affection <= NEG_CAPS["aff"] + 1e-6
        assert mid.trust - rel.trust <= NEG_CAPS["trust"] + 1e-6
        assert 80.0 - rel.affection <= NEG_CAPS["aff"] + 1e-6      # 整天淨跌幅也不超過上限
    asyncio.run(go())


def test_positive_cap_counts_actual_gain_after_diminishing():
    async def go():
        st, clock = _store()
        ch = make_char()
        for _ in range(300):
            clock.advance(20)          # 同一天內（21:00 起 100 分鐘）
            rel = await st.on_interaction(ch, 1, ap_pos(), text=DEEP)
        assert rel.affection - 20.0 <= CAPS["aff"] + 1e-6
        assert rel.trust - 20.0 <= CAPS["trust"] + 1e-6
        raw = await st.db.fetchone("SELECT value FROM kv WHERE key='relcap:mei:1'")
        import json
        used = json.loads(raw["value"])
        assert abs(used["aff"] - (rel.affection - 20.0)) < 1e-6        # 扣掉的就是實際加上去的
    asyncio.run(go())


def test_legacy_relcap_net_format_still_read():
    async def go():
        st, clock = _store(start=(60.0, 60.0, 60.0))
        today = datetime.fromtimestamp(clock.now(), TZ).date().isoformat()
        import json
        # 舊格式：當天淨變化 −2.5（負向額度只剩 0.5）
        await st.db.execute("INSERT INTO kv VALUES('relcap:mei:1', ?)",
                            (json.dumps({"date": today, "aff": -2.5, "trust": 0.0, "fam": 0.0}),))
        rel = None
        for _ in range(10):
            clock.advance(60)
            rel = await st.on_interaction(make_char(), 1, ap_neg(), text=HOST)
        assert 60.0 - rel.affection <= 0.5 + 1e-6
    asyncio.run(go())


def test_year_simulation_occasional_quarrels_not_dragged_down():
    """每 60 天連吵三天（每天先好後吵）：一年後好感應該在 80 幾，不能被拖到 75；單日跌幅不超過上限。"""
    daily, d_drop, _ = asyncio.run(_simulate("daily"))
    quarrel, q_aff_drop, q_trust_drop = asyncio.run(_simulate("quarrel"))
    assert daily.affection > 90
    assert q_aff_drop <= NEG_CAPS["aff"] + 1e-6 and q_trust_drop <= NEG_CAPS["trust"] + 1e-6
    assert 80.0 <= quarrel.affection < daily.affection, quarrel.affection
    assert quarrel.trust >= 84.0
