"""心事互惠、角色自己的錯與記仇、信任/好感看互動品質、主動私訊跨角色總量上限。"""
from __future__ import annotations

import json

import pytest

from companion.behavior import life
from companion.state import quarrel as q
from companion.state.quarrel import TensionEngine
from companion.state.relationship import (DECAY_FLOOR_BY_KEY, RelationshipStore, affection_change, interaction_depth,
                                          trust_gain)
from companion.types import Appraisal, Relationship
from human_helpers import FakeSender, ScriptLLM, appraisal_json, decisions, dm_msg, make_char, make_ctx, ts

DAY = 86400.0


# ================================================================ 1. 心事互惠
def test_secret_unlock_uses_discounted_trust():
    s = {"id": "a", "text": "x", "when": {"trust": 30, "familiarity": 10}}
    rel = Relationship("c1", 1, trust=35, familiarity=20)
    assert life.secret_unlocked(s, rel)
    rel.trust_dip = 8.0          # 剛和好：信任打折後只剩 27
    assert not life.secret_unlocked(s, rel)


def test_secret_chance_night_and_lean_and_reciprocity():
    day = life.secret_chance(15, deep=False, lean=False)
    night = life.secret_chance(23, deep=False, lean=False)
    assert night == pytest.approx(day * 1.3)                       # 深夜只多一點點，不再加倍
    assert life.secret_chance(23, deep=False, lean=True) == pytest.approx(day)   # 已經很依賴：深夜不加
    assert life.reciprocity_mult(True, False) > 1.0 > life.reciprocity_mult(False, True)
    assert life.reciprocity_mult(False, False) == 1.0
    assert life.secret_chance(15, deep=False, lean=False, reciprocity=life.reciprocity_mult(True, False)) > day


async def test_user_shared_signals(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    ctx = make_ctx(db, clock, arcs=False, special=False)
    c = make_char()
    p = ctx.pipeline
    assert await p._user_shared(c, 1, 0) == (False, False)          # 還沒說過心事：不算單方面
    assert await p._user_shared(c, 1, 1) == (False, True)           # 說過心事、對方從沒分享：單方面
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('c1',1,'user','其實我最近一直很怕被裁員，沒跟別人說',?,'dm:1')", (clock.now() - 2 * DAY,))
    assert await p._user_shared(c, 1, 1) == (False, False)           # 一則還不夠（門檻 2 則），但已不算單方面
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('c1',1,'user','今天又被主管罵了',?,'dm:1')", (clock.now() - DAY,))
    assert await p._user_shared(c, 1, 1) == (True, False)
    clock.advance(10 * DAY)                                          # 超過一週：不算最近，但一個月內有分享過
    assert await p._user_shared(c, 1, 1) == (False, False)
    await db.execute("INSERT INTO memories(character_id,subject_user_id,category,content,sensitivity,created_at) "
                     "VALUES('c1',1,'fact','對方的家人最近住院','private',?)", (clock.now() - DAY,))
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('c1',1,'user','我最近壓力好大',?,'dm:1')", (clock.now() - DAY,))
    assert await p._user_shared(c, 1, 1) == (True, False)            # 記憶抽取標成 private 的也算一則
    await db.execute("INSERT INTO memories(character_id,subject_user_id,category,content,sensitivity,created_at) "
                     "VALUES('c2',1,'self','角色自己的事','private',?)", (clock.now(),))
    assert await p._user_shared(make_char(id="c2"), 1, 1) == (False, True)   # 角色自己的 self 記憶不算對方分享


# ================================================================ 2. 角色自己的錯、記仇影響道歉
async def mk_eng(db, clock, grudge=0.4):
    clock.t = ts(2026, 12, 21, 14)
    ch = make_char(id="c1", temperament={"grudge": grudge})
    await db.execute("INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
                     "stage,nickname,last_interaction_at,msg_count) VALUES ('c1',1,50,40,30,0,'close','',0,10)")
    return TensionEngine(db, clock), ch


async def test_grudge_slows_apology(db, clock):
    left = {}
    for g in (0.4, 0.9):
        eng, ch = await mk_eng(db, clock, g)
        await db.execute("DELETE FROM kv")
        await eng.set(ch, 1, 0.7)
        up = await eng.on_appraisal(ch, 1, Appraisal(apology=True, affection_delta=0.5, intensity=0.3), "對不起，剛剛是我太衝了")
        left[g] = up.after
    assert left[0.4] == pytest.approx(0.7 * q.SINCERE_KEEP, abs=0.01)     # 預設記仇維持原本比例
    assert left[0.9] > left[0.4] * 1.3                                      # 記仇高的消得慢
    assert q.apology_keep(0.3, 0.0) < 0.3 < q.apology_keep(0.3, 1.0) <= 0.95


class Rng:
    def __init__(self, v):
        self.v = v

    def random(self):
        return self.v


async def add_followup(db, clock, overdue_h=60, cat="event"):
    await db.execute("INSERT INTO memories(character_id,subject_user_id,category,content,sensitivity,created_at,due_at,"
                     "followup_question,followup_done) VALUES('c1',1,?,'週五要去面試','normal',?,?,'面試結果如何',0)",
                     (cat, clock.now() - 5 * DAY, clock.now() - overdue_h * 3600))


async def test_own_fault_is_rare_and_does_not_raise_tension(db, clock):
    eng, ch = await mk_eng(db, clock)
    await add_followup(db, clock, overdue_h=10)
    assert await eng.check_own_fault(ch, 1, Rng(0.0)) == ""              # 才過期沒多久：不算忘了
    await db.execute("DELETE FROM memories")
    await add_followup(db, clock)
    assert await eng.check_own_fault(ch, 1, Rng(0.99)) == ""             # 機率很低：這次沒想起來
    assert await eng.check_own_fault(ch, 1, Rng(0.0)) == ""              # 同一條只擲一次
    await db.execute("DELETE FROM memories")
    await db.execute("DELETE FROM kv")
    await add_followup(db, clock)
    what = await eng.check_own_fault(ch, 1, Rng(0.0))
    assert "面試" in what and await eng.current(ch, 1) == 0.0           # 是角色的錯：對方沒有被氣
    assert await eng.take_own_fault(ch, 1) == what
    assert await eng.take_own_fault(ch, 1) == ""                         # 道歉一次就好
    row = await db.fetchone("SELECT followup_done FROM memories")
    assert row["followup_done"] == 1
    await db.execute("DELETE FROM kv WHERE key LIKE 'ownfault_seen:%'")
    await db.execute("UPDATE memories SET followup_done=0")
    assert await eng.check_own_fault(ch, 1, Rng(0.0)) == ""              # 冷卻中：不會一直犯錯
    await add_followup(db, clock, cat="promise")                          # 對方答應的事不算角色的錯
    clock.advance(11 * DAY)
    await db.execute("DELETE FROM memories WHERE category!='promise'")
    assert await eng.check_own_fault(ch, 1, Rng(0.0)) == ""


async def test_own_fault_apology_hint_next_turn_not_when_sad(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), arcs=False, special=False)
    ch = make_char()
    await db.execute("INSERT INTO kv(key,value) VALUES('ownfault:c1:1',?)",
                     (json.dumps({"pending": 1, "at": clock.now(), "what": "你忘了問對方面試的結果"}),))

    async def turn(text, mid, **ap):
        ctx.llm.replies, ctx.llm.appraisals = ["嗯嗯"], [appraisal_json(**ap)]
        n = len(ctx.llm.calls)
        await ctx.pipeline.respond(ch, [dm_msg(mid, text, created=clock.now())], FakeSender())
        chats = [c for c in ctx.llm.calls[n:] if c["purpose"] == "chat"]
        return chats[0]["messages"][0]["content"] if chats else ""

    p = await turn("我今天好難過 想哭", 1, distress_level=0.6, valence_impact=-0.7)
    assert "自己的疏忽" not in p                                          # 對方難過：先不說
    clock.advance(600)
    p = await turn("剛下班 今天吃了牛肉麵", 2)
    assert "自己的疏忽" in p and "面試" in p and "own_fault_apology" in await decisions(db)
    clock.advance(600)
    assert "自己的疏忽" not in await turn("你在幹嘛", 3)


# ================================================================ 3. 信任與好感看互動品質
def test_trust_and_affection_follow_depth():
    shallow, deep = interaction_depth("嗯"), interaction_depth("跟你說，我其實最近工作壓力很大，老闆一直改需求，回家都累到不想講話")
    assert trust_gain(shallow) < 0.01 < 0.08 < trust_gain(deep)
    assert affection_change(1.0, shallow) < affection_change(1.0, deep) / 3
    assert affection_change(-1.0, shallow) < 0                            # 負向不因為短句就打折


def mk_store():
    from state_helpers import FakeClock, FakeDB
    db, clock = FakeDB(), FakeClock(ts(2026, 12, 21, 12))
    return RelationshipStore(db, clock), clock, db


async def test_shallow_chat_barely_grows_trust_and_affection():
    store, clock, _ = mk_store()
    ch = make_char(id="mei")
    a = await store.get("mei", 1)
    t0, f0 = a.trust, a.affection
    for _ in range(10):
        r = await store.on_interaction(ch, 1, Appraisal(affection_delta=0.3), text="嗯嗯")
    assert r.trust - t0 < 0.1 and r.affection - f0 < 0.6
    store2, _, _ = mk_store()
    for _ in range(10):
        r2 = await store2.on_interaction(ch, 1, Appraisal(affection_delta=0.3, intensity=0.5),
                                         text="我小時候住在台南，其實一直很想回去，最近工作好累常常想起巷口那家鍋燒意麵")
    assert r2.trust - t0 > 5 * (r.trust - t0) and r2.affection - f0 > 2 * (r.affection - f0)


async def test_trust_decays_slowly_with_floor():
    store, clock, db = mk_store()
    ch = make_char(id="mei")
    await store.get("mei", 1)
    await store.on_interaction(ch, 1, Appraisal())
    await db.execute("UPDATE relationships SET trust=60 WHERE character_id='mei' AND user_id=1")
    await store.on_interaction(ch, 1, Appraisal())          # 記下歷史最高
    peak = (await store.get("mei", 1)).trust
    clock.advance(24 * DAY)                                   # 第 24 天：衰減約 10 天
    rel = await store.update_longing(ch, 1)
    assert peak - 1.0 < rel.trust < peak                      # 非常慢
    clock.advance(2000 * DAY)
    rel = await store.update_longing(ch, 1)
    assert rel.trust == pytest.approx(peak * DECAY_FLOOR_BY_KEY["trust"])


# ================================================================ 4. 主動私訊跨角色總量上限
async def test_proactive_total_cap_across_characters(db, clock):
    clock.t = ts(2026, 12, 21, 20)
    ctx = make_ctx(db, clock, ScriptLLM(), arcs=False, special=False)
    p, ch = ctx.pipeline, make_char()
    day_start = ts(2026, 12, 21)
    lean = {"v": False}

    async def is_lean(char, uid):
        return lean["v"]
    p._is_lean = is_lean
    for i, cid in enumerate(("c1", "c2", "c3")):              # 三個不同角色各送了一則
        await db.execute("INSERT INTO decision_log(ts,character_id,user_id,decision,detail_json) VALUES(?,?,1,?, '{}')",
                         (day_start + 3600 * (i + 1), cid, "proactive_sent:share_life"))
    assert await p._proactive_total_ok(1, day_start, 4, ch)              # 合計 3 < 4
    assert not await p._proactive_total_ok(1, day_start, 3, ch)      # 上限 3：滿了
    p.__dict__["_proactive_inflight"] = {1: 1}                           # 有一則正在送：也算
    assert not await p._proactive_total_ok(1, day_start, 4, ch)
    p.__dict__["_proactive_inflight"] = {}
    lean["v"] = True                                                     # 偵測到依賴：上限減半
    assert not await p._proactive_total_ok(1, day_start, 4, ch)
    assert await p._proactive_total_ok(2, day_start, 4, ch)              # 別的使用者不受影響


async def test_followup_fallback_respects_lean(db, clock):
    clock.t = ts(2026, 12, 21, 20)
    ctx = make_ctx(db, clock, ScriptLLM(["欸 今天店裡超多人"] * 2), arcs=False, special=False)
    p, ch = ctx.pipeline, make_char()

    async def yes(char, uid):
        return True
    p._is_lean = yes
    await p.proactive(ch, 1, "follow_up", FakeSender())
    d = await decisions(db)
    assert "proactive_sent:share_life" in d and "proactive_sent:miss_you" not in d

    async def no(char, uid):
        return False
    p._is_lean = no
    await p.proactive(ch, 1, "follow_up", FakeSender())
    assert "proactive_sent:miss_you" in await decisions(db)
