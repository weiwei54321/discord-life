"""角色自己的小失誤：記錯被糾正、誤會意思、狀態差時回短之後補解釋、忘了追問的道歉說法輪換、加總頻率上限。"""
from __future__ import annotations

import json

from companion.state import quarrel as q
from companion.types import Appraisal, CharacterState, Relationship
from human_helpers import FakeSender, ScriptLLM, appraisal_json, decisions, dm_msg, make_char, make_ctx, ts

DAY = 86400.0


class Rng:
    def __init__(self, v):
        self.v = v
        self.n = 0

    def random(self):
        self.n += 1
        return self.v


async def _msg(db, role, text, at, uid=1):
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('c1',?,?,?,?,?)", (uid, role, text, at, f"dm:{uid}"))


async def _eng(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    return q.TensionEngine(db, clock), make_char(id="c1")


# ================================================================ 1/2. 被糾正、被說誤會（偵測）
def test_slip_reaction_detects_corrections_and_misreads():
    for t in ("不是啦，是週四", "我是說我妹不是我姊", "不是週三，是週四", "是禮拜四才對", "你記錯了啦", "搞錯了吧"):
        assert q.slip_reaction(t) == "correction", t
    for t in ("我不是那個意思", "你誤會了啦", "欸你想歪了", "我沒有那個意思啦"):
        assert q.slip_reaction(t) == "misread", t
    for t in ("今天好累", "不是啦 是因為我很忙", "沒有啦 在上班", "我不是很想去", "不是吧 你在幹嘛", "", "我意思是說明天"):
        assert q.slip_reaction(t) == "", t


def test_correction_and_misread_wording_varies():
    cs = {q.correction_hint(i) for i in range(4)}
    ms = {q.misread_hint(i) for i in range(4)}
    assert len(cs) == 4 and len(ms) == 4
    assert all("不要過度道歉" in c and "硬拗" in c for c in cs)
    assert all("確認" in m and "不要辯解" in m for m in ms)


async def _turn(ctx, ch, text, mid, **ap):
    ctx.llm.replies.append("嗯嗯")
    ctx.llm.appraisals.append(appraisal_json(**ap))
    n = len(ctx.llm.calls)
    ctx.clock.t += 30
    await ctx.pipeline.respond(ch, [dm_msg(mid, text, created=ctx.clock.now())], FakeSender())
    chats = [c for c in ctx.llm.calls[n:] if c["purpose"] == "chat"]
    return chats[0]["messages"][0]["content"] if chats else ""


async def test_pipeline_correction_hint_even_for_strangers_and_varies(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), arcs=False, special=False)
    ch = make_char()
    await _msg(db, "user", "我週四要去看牙醫", clock.now() - 120)
    await _msg(db, "assistant", "週三看牙醫加油", clock.now() - 60)
    p1 = await _turn(ctx, ch, "不是啦，是週四", 1)
    assert "糾正你" in p1 and "slip_correction" in await decisions(db)     # 陌生人也照樣承認：回應型不受限制
    p2 = await _turn(ctx, ch, "你記錯了啦 是週四", 2)
    ex = [e for e in q.CORRECTION_EXAMPLES if e in p1], [e for e in q.CORRECTION_EXAMPLES if e in p2]
    assert ex[0] and ex[1] and ex[0] != ex[1]                               # 連續兩次的範例說法不一樣
    p3 = await _turn(ctx, ch, "我不是那個意思", 3, distress_level=0.8)
    assert "誤會" in p3 and "確認" in p3                                    # 危機中也照樣先確認（回應型）
    ctx.mem.correct_async = lambda *a, **k: None                            # 有記憶更正：pipeline 自己加承認提示
    p5 = await _turn(ctx, ch, "不是啦，是週四", 5)
    assert "喔對欸，我記錯了" in p5 and "換個說法" in p5 and "糾正你" not in p5   # 只補一句變化，不重複整段
    p4 = await _turn(ctx, ch, "今天吃了牛肉麵", 4)
    assert "糾正你" not in p4 and "誤會他的意思" not in p4


async def test_correction_needs_recent_own_message(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), arcs=False, special=False)
    p = await _turn(ctx, make_char(), "不是啦，是週四", 1)
    assert "糾正你" not in p                                                # 角色根本還沒說過話：不是在糾正角色


# ================================================================ 忘了追問：道歉說法輪換
def test_own_fault_wording_has_variants():
    hs = [q.own_fault_hint("你忘了問面試結果", i) for i in range(4)]
    assert len(set(hs)) == 4
    for h in hs:
        assert "面試" in h and "自己的疏忽" in h and "不要過度自責" in h and "反過來安慰你" in h
    assert q.own_fault_hint("x", 4) == hs[0].replace("你忘了問面試結果", "x")   # 輪完一圈再從頭
    assert q.own_fault_hint("") == ""


async def test_own_fault_apology_rotates_across_times(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), arcs=False, special=False)
    ch = make_char()
    seen = []
    for i in range(3):
        await db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES('ownfault:c1:1',?)",
                         (json.dumps({"pending": 1, "at": clock.now(), "what": "你忘了問對方面試的結果"}),))
        p = await _turn(ctx, ch, "剛下班 今天吃了牛肉麵", 10 + i)
        hit = [j for j in range(4) if q.own_fault_hint("你忘了問對方面試的結果", j) in p]
        assert len(hit) == 1
        seen.append(hit[0])
        clock.advance(3600)
    assert seen == [0, 1, 2]                                               # 每次換一種說法


# ================================================================ 加總頻率上限
async def test_slip_budget_caps_monthly_total(db, clock):
    eng, _ = await _eng(db, clock)
    assert await eng.slip_room("c1", 1)
    await eng.note_slip("c1", 1, "own_fault")
    assert not await eng.slip_room("c1", 1)                                # 才剛犯過：至少隔一週
    clock.advance(8 * DAY)
    assert await eng.slip_room("c1", 1)
    await eng.note_slip("c1", 1, "curt")
    clock.advance(8 * DAY)
    assert not await eng.slip_room("c1", 1)                                # 30 天內已經兩次
    clock.advance(15 * DAY)                                                # 第一次已經超過 30 天
    assert await eng.slip_room("c1", 1)
    await eng.note_slip("c1", 2, "curt")
    clock.advance(10 * DAY)
    assert await eng.slip_room("c1", 2) and not await eng.slip_room("c1", 2, kind="curt", gap_days=q.CURT_GAP_D)
    assert await eng.slip_room("c2", 1) and await eng.slip_room("c1", 3)   # 各自分開算


async def test_own_fault_respects_global_budget(db, clock):
    eng, ch = await _eng(db, clock)
    await db.execute("INSERT INTO memories(character_id,subject_user_id,category,content,sensitivity,created_at,due_at,"
                     "followup_question,followup_done) VALUES('c1',1,'event','週五要去面試','normal',?,?,'面試結果',0)",
                     (clock.now() - 5 * DAY, clock.now() - 60 * 3600))
    await eng.note_slip("c1", 1, "curt")
    assert await eng.check_own_fault(ch, 1, Rng(0.0)) == ""               # 剛犯過別的錯：這次不算
    clock.advance(8 * DAY)
    await db.execute("UPDATE memories SET due_at=?", (clock.now() - 60 * 3600,))
    assert await eng.check_own_fault(ch, 1, Rng(0.0))
    assert [x["kind"] for x in await eng._slips("c1", 1)] == ["curt", "own_fault"]


# ================================================================ 3. 狀態差時回短，之後補解釋
def test_low_mood_reason():
    assert q.low_mood_reason(CharacterState("c1")) == ""
    assert q.low_mood_reason(CharacterState("c1", sickness=0.6)) == "sick"
    assert q.low_mood_reason(CharacterState("c1", energy=0.1)) == "tired"
    assert q.low_mood_reason(CharacterState("c1", sleepiness=0.8)) == "tired"
    assert q.low_mood_reason(CharacterState("c1", irritability=0.7)) == "irritable"
    assert q.low_mood_reason(None) == ""


def test_curt_explain_wording_varies_and_no_self_pity():
    hs = {q.curt_explain_hint("tired", "嗯 還好", i) for i in range(4)}
    assert len(hs) == 4
    for h in hs:
        assert "有點累" in h and "嗯 還好" in h and "不要過度道歉" in h and "反過來安慰你" in h
    assert "不是針對你" in q.curt_explain_hint("tired", "嗯", 0)


async def _curt_setup(db, clock, eng, ch, reply="嗯 還好"):
    await eng.note_low_mood(ch, 1, "tired")
    clock.advance(10)
    await _msg(db, "user", "今天去面試了 好緊張喔", clock.now())
    clock.advance(10)
    await _msg(db, "assistant", reply, clock.now())
    clock.advance(3 * 3600)


async def test_curt_explain_triggers_only_after_verified_curt_reply(db, clock):
    eng, ch = await _eng(db, clock)
    await _curt_setup(db, clock, eng, ch, reply="是喔 我也有點累 今天上班一直被叫去開會 好想下班喔你呢")
    assert await eng.take_curt_explain(ch, 1, Rng(0.0)) == {}              # 其實沒有回很短：不能亂道歉
    await _curt_setup(db, clock, eng, ch)
    rng = Rng(0.99)
    assert await eng.take_curt_explain(ch, 1, rng) == {} and rng.n == 1    # 機率很低：這次沒說
    assert await eng.take_curt_explain(ch, 1, Rng(0.0)) == {}              # 同一筆只擲一次
    await db.execute("DELETE FROM messages")
    await _curt_setup(db, clock, eng, ch)
    got = await eng.take_curt_explain(ch, 1, Rng(0.0))
    assert got == {"why": "tired", "reply": "嗯 還好"}
    assert await eng.current(ch, 1) == 0.0                                 # 是角色的錯：不動 tension


async def test_curt_explain_at_most_once_per_14_days(db, clock):
    eng, ch = await _eng(db, clock)
    await _curt_setup(db, clock, eng, ch)
    assert await eng.take_curt_explain(ch, 1, Rng(0.0))
    for days in (8, 4):                                                    # 第 8、12 天：還在 14 天內
        clock.advance(days * DAY)
        await db.execute("DELETE FROM messages")
        await _curt_setup(db, clock, eng, ch)
        assert await eng.take_curt_explain(ch, 1, Rng(0.0)) == {}
    clock.advance(3 * DAY)                                                 # 第 15 天
    await db.execute("DELETE FROM messages")
    await _curt_setup(db, clock, eng, ch)
    assert await eng.take_curt_explain(ch, 1, Rng(0.0))


async def test_curt_explain_ignores_short_reply_to_minimal_or_expired(db, clock):
    eng, ch = await _eng(db, clock)
    await eng.note_low_mood(ch, 1, "tired")
    clock.advance(10)
    await _msg(db, "user", "嗯", clock.now())
    clock.advance(10)
    await _msg(db, "assistant", "嗯嗯", clock.now())
    assert await eng.take_curt_explain(ch, 1, Rng(0.0)) == {}              # 對方只回嗯，角色回短很正常
    await db.execute("DELETE FROM messages")
    await _curt_setup(db, clock, eng, ch)
    clock.advance(q.CURT_WINDOW_H * 3600)
    assert await eng.take_curt_explain(ch, 1, Rng(0.0)) == {}              # 太久了就不提


async def test_note_low_mood_keeps_earliest(db, clock):
    eng, ch = await _eng(db, clock)
    await eng.note_low_mood(ch, 1, "tired")
    t0 = clock.now()
    clock.advance(3600)
    await eng.note_low_mood(ch, 1, "irritable")
    d = json.loads((await db.fetchone("SELECT value FROM kv WHERE key='lowmood:c1:1'"))["value"])
    assert d["at"] == t0 and d["why"] == "tired"


# ================================================================ human.py：關係淺、危機時不主動犯錯
async def _hctx(db, clock, stage="close"):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), arcs=False, special=False)
    return ctx, make_char(), Relationship("c1", 1, stage=stage)


async def _slip_hints(ctx, ch, rel, text="今天吃了牛肉麵", state=None, **ap):
    p = ctx.pipeline
    p.__dict__.setdefault("_turn_state", {})["c1"] = (state or CharacterState("c1"), ctx.clock.now())
    return await p._slip_hints(ch, 1, rel, Appraisal(**ap), "normal", False, "dm:1", text, apologized=False)


async def test_low_mood_hint_and_curt_explain_through_human(db, clock):
    ctx, ch, rel = await _hctx(db, clock)
    hs = await _slip_hints(ctx, ch, rel, state=CharacterState("c1", energy=0.1), text="今天去面試了 好緊張喔")
    assert any("回得比平常短" in h for h in hs)
    assert await db.fetchone("SELECT 1 AS x FROM kv WHERE key='lowmood:c1:1'")
    hs = await _slip_hints(ctx, ch, rel, state=CharacterState("c1", energy=0.1), text="跟你說 我終於考上了",)
    assert not any("回得比平常短" in h for h in hs)                         # 對方在分享重要的事：不冷淡
    await _msg(db, "user", "今天去面試了 好緊張喔", clock.now() + 1)
    await _msg(db, "assistant", "嗯 加油", clock.now() + 2)
    clock.advance(4 * 3600)
    ctx.rng = Rng(0.0)
    hs = await _slip_hints(ctx, ch, rel)                                     # 狀態恢復了
    assert any("不要過度道歉" in h and "嗯 加油" in h for h in hs)
    assert "slip_curt_explain" in await decisions(db)


async def test_no_proactive_slip_for_strangers_or_after_crisis(db, clock):
    ctx, ch, rel = await _hctx(db, clock, stage="stranger")
    p = ctx.pipeline
    assert not await p._slip_ok(ch, 1, rel)                                 # 關係太淺
    rel.stage = "acquaintance"
    assert await p._slip_ok(ch, 1, rel)
    rel.stage = "close"
    await p._tension_update(ch, 1, rel, Appraisal(distress_level=0.8), "我真的撐不下去了", in_guild=False, mode="normal")
    assert not await p._slip_ok(ch, 1, rel)                                 # 剛經歷危機
    clock.advance(8 * DAY)
    assert await p._slip_ok(ch, 1, rel)
    await p._tension_update(ch, 1, rel, Appraisal(distress_level=0.6), "今天好難過", in_guild=False, mode="normal")
    assert await p._slip_ok(ch, 1, rel)                                     # 只是難過不算危機


async def test_curt_explain_blocked_in_crisis_and_for_strangers(db, clock):
    for stage, distress in (("stranger", 0.0), ("close", 0.8)):
        await db.execute("DELETE FROM kv")
        await db.execute("DELETE FROM messages")
        ctx, ch, rel = await _hctx(db, clock, stage=stage)
        await ctx.tension.note_low_mood(ch, 1, "tired")
        await _msg(db, "user", "今天去面試了 好緊張喔", clock.now() + 1)
        await _msg(db, "assistant", "嗯 加油", clock.now() + 2)
        clock.advance(3600)
        ctx.rng = Rng(0.0)
        hs = await _slip_hints(ctx, ch, rel, distress_level=distress)
        assert not any("不要過度道歉" in h for h in hs), stage
        assert await db.fetchone("SELECT 1 AS x FROM kv WHERE key='lowmood:c1:1'")   # 沒擲骰，留著


async def test_own_fault_tick_skips_strangers(db, clock):
    ctx, ch, rel = await _hctx(db, clock, stage="stranger")
    await db.execute("INSERT INTO memories(character_id,subject_user_id,category,content,sensitivity,created_at,due_at,"
                     "followup_question,followup_done) VALUES('c1',1,'event','週五要去面試','normal',?,?,'面試結果',0)",
                     (clock.now() - 5 * DAY, clock.now() - 60 * 3600))
    ctx.rng = Rng(0.0)
    await ctx.pipeline._tension_tick(ch, 1, rel)
    assert not await db.fetchone("SELECT 1 AS x FROM kv WHERE key='ownfault:c1:1'")
    rel.stage = "close"
    await ctx.pipeline._tension_tick(ch, 1, rel)
    assert await db.fetchone("SELECT 1 AS x FROM kv WHERE key='ownfault:c1:1'")
