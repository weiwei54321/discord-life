"""吵架與和好：tension 上升/衰減/和好/上限、安全覆寫（distress>=0.5）、與連續對話硬規則的互動、proactive 與 pipeline 整合。"""
import random

import pytest

from companion.behavior import decide
from companion.state import quarrel as q
from companion.state.appraisal import validate
from companion.state.quarrel import TensionEngine
from companion.state.relationship import AFFECTION_FLOOR
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship
from human_helpers import (FakeSender, ScriptLLM, appraisal_json, dm_msg, make_char, make_ctx, ts)

HOUR = 3600.0
SULKY = ("你還在生對方的氣", "你還有點不開心", "心裡還有一點小彆扭", "剛吵過架", "你還在生他的氣", "有點不愉快")


def sulky(prompt: str) -> bool:
    return any(m in prompt for m in SULKY)


HOSTILE = dict(valence_impact=-0.8, intensity=0.8, directed_hostility=0.9, affection_delta=-1.0)


def hostile(**kw):
    return Appraisal(**{**HOSTILE, **kw})


async def mk(db, clock, grudge=0.4, cfg=None):
    clock.t = ts(2026, 12, 21, 14)
    ch = make_char(temperament={"grudge": grudge})
    await db.execute("INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
                     "stage,nickname,last_interaction_at,msg_count) VALUES ('c1',1,50,40,30,0,'close','',0,10)")
    return TensionEngine(db, clock, cfg), ch


# ------------------------------------------------------------------ 上升
async def test_rises_only_when_directed_hostile(db, clock):
    eng, ch = await mk(db, clock)
    # 只是心情差、沒有針對角色 → 不上升
    up = await eng.on_appraisal(ch, 1, Appraisal(valence_impact=-0.9, intensity=0.9, directed_hostility=0.0), "好煩喔今天")
    assert up.after == 0 and up.event == ""
    # 針對角色但 valence 不夠負 → 不上升
    up = await eng.on_appraisal(ch, 1, Appraisal(valence_impact=-0.1, directed_hostility=0.9, intensity=0.5), "…")
    assert up.after == 0
    up = await eng.on_appraisal(ch, 1, hostile(), "你很煩欸閉嘴")
    assert up.event == "rise" and 0.2 < up.after <= 1.0 and up.effective == up.after
    assert (await eng.current(ch, 1)) == pytest.approx(up.after, abs=1e-6)


async def test_grudge_scales_rise_and_decay(db, clock):
    forgiving, ch1 = await mk(db, clock, grudge=0.0)
    r1 = (await forgiving.on_appraisal(ch1, 1, hostile(), "x")).after
    await forgiving.set(ch1, 1, 0.0)
    await db.execute("DELETE FROM kv")
    petty = TensionEngine(db, clock)
    ch2 = make_char(temperament={"grudge": 1.0})
    r2 = (await petty.on_appraisal(ch2, 1, hostile(), "x")).after
    assert r2 > r1 * 2                                 # 記仇的人上升更快
    assert q.half_life_hours(0.0) < q.half_life_hours(0.4) < q.half_life_hours(1.0)
    # 衰減：一個半衰期後約剩一半（單位：小時 → 天）
    await petty.set(ch2, 1, 0.8)
    clock.t += q.half_life_hours(1.0) * HOUR
    assert await petty.current(ch2, 1) == pytest.approx(0.4, abs=0.01)
    await forgiving.set(ch1, 1, 0.8)
    clock.t += q.half_life_hours(0.0) * HOUR
    assert await forgiving.current(ch1, 1) == pytest.approx(0.4, abs=0.01)
    clock.t += 30 * 24 * HOUR
    assert await forgiving.current(ch1, 1) == 0.0     # 很久以後完全歸零


async def test_daily_rise_cap(db, clock):
    eng, ch = await mk(db, clock, grudge=1.0)
    for _ in range(10):
        await eng.on_appraisal(ch, 1, hostile(), "你很煩")
    assert await eng.current(ch, 1) <= q.DAILY_RISE_CAP + 1e-6
    clock.t += 24 * HOUR                                # 隔天可以再上升
    before = await eng.current(ch, 1)
    await eng.on_appraisal(ch, 1, hostile(), "你很煩")
    assert await eng.current(ch, 1) > before * 0.5 + 0.05


# ------------------------------------------------------------------ 和好
async def test_sincere_apology_calms_in_steps_not_to_zero(db, clock):
    eng, ch = await mk(db, clock)
    await eng.set(ch, 1, 0.7)
    up = await eng.on_appraisal(ch, 1, Appraisal(apology=True, affection_delta=0.5, intensity=0.3), "對不起，剛剛是我太衝了")
    assert up.event == "softened" and up.after == pytest.approx(0.7 * q.SINCERE_KEEP, abs=0.01)   # 降一大段，但還沒氣消
    clock.t += 30 * 60                                  # 過一陣子再好好道歉一次 → 氣消，但不是一下子歸零
    up = await eng.on_appraisal(ch, 1, Appraisal(apology=True, affection_delta=0.5, intensity=0.3), "真的對不起啦")
    assert up.event == "cleared" and 0.0 < up.after < q.CALM_AT
    assert q.style_hint(up.after) == ""                 # 剩下的一點點不會讓角色繼續鬧彆扭
    clock.t += 30 * 24 * HOUR
    assert await eng.current(ch, 1) == 0.0              # 餘氣照時間衰減


async def test_small_tension_sincere_apology_clears_at_once(db, clock):
    eng, ch = await mk(db, clock)
    await eng.set(ch, 1, 0.4)
    up = await eng.on_appraisal(ch, 1, Appraisal(apology=True, affection_delta=0.5), "對不起，剛剛是我不好")
    assert up.event == "cleared" and up.after == pytest.approx(0.12, abs=0.01)


async def test_curt_apology_only_softens_and_rapid_apologies_diminish(db, clock):
    eng, ch = await mk(db, clock)
    await eng.set(ch, 1, 0.8)
    up = await eng.on_appraisal(ch, 1, Appraisal(), "抱歉")            # 沒有 apology 旗標，靠關鍵字；很敷衍
    assert up.event == "softened" and up.after == pytest.approx(0.8 * q.CURT_KEEP, abs=0.01)
    up = await eng.on_appraisal(ch, 1, Appraisal(), "對不起對不起，真的是我不好")   # 緊接著又道歉：效果打折
    assert up.event == "softened" and up.after == pytest.approx(0.48 * q.REPEAT_SINCERE_KEEP, abs=0.01)
    assert up.after > 0.15


async def test_makeup_after_real_quarrel_reports_cause(db, clock):
    eng, ch = await mk(db, clock)
    up = await eng.on_appraisal(ch, 1, hostile(), "你很煩欸閉嘴")
    assert up.event == "rise" and up.after >= q.RECONCILE_MIN_PEAK
    peak = up.after
    events = []
    for i in range(4):
        clock.t += HOUR
        up = await eng.on_appraisal(ch, 1, Appraisal(apology=True, affection_delta=0.5), "對不起，剛剛是我不好")
        events.append(up.event)
        if up.event == "cleared":
            break
    assert events[-1] == "cleared"
    assert up.reconciled == q.CAUSE_TEXT["hostile"] and up.peak == pytest.approx(peak, abs=0.01)
    # 只是小彆扭（沒有真的吵過）→ 和好不另外記
    await eng.set(ch, 1, 0.2)
    clock.t += HOUR
    up = await eng.on_appraisal(ch, 1, Appraisal(apology=True, affection_delta=0.5), "對不起嘛，我錯了")
    assert up.event == "cleared" and up.reconciled == ""


async def test_caring_message_reduces(db, clock):
    eng, ch = await mk(db, clock)
    await eng.set(ch, 1, 0.5)
    up = await eng.on_appraisal(ch, 1, Appraisal(affection_delta=0.5), "你還好嗎，抱抱")
    assert up.event == "softened" and up.after == pytest.approx(0.25, abs=0.01)
    # 沒有善意（affection_delta<=0）的一般訊息不會讓氣消
    up = await eng.on_appraisal(ch, 1, Appraisal(affection_delta=0.0), "你還好嗎")
    assert up.after == pytest.approx(0.25, abs=0.01)


# ------------------------------------------------------------------ 安全覆寫
async def test_distress_ignores_tension_and_never_rises(db, clock):
    eng, ch = await mk(db, clock)
    await eng.set(ch, 1, 0.8)
    up = await eng.on_appraisal(ch, 1, hostile(distress_level=0.6), "你很煩，我想死")
    assert up.event == "ignored_distress" and up.effective == 0.0 and up.after < 0.8
    assert q.effective(0.9, 0.5) == 0.0 and q.effective(0.9, 0.49) == 0.9
    eng2, ch2 = await mk(db, clock)
    await db.execute("UPDATE relationships SET tension=0, tension_at=NULL")
    up = await eng2.on_appraisal(ch2, 1, hostile(distress_level=0.9), "你很煩")
    assert up.after == 0.0                              # 對方在危機中：不會因為敵意而生氣


async def test_affection_floor_on_repeated_hostility(db, clock):
    from companion.state.relationship import RelationshipStore
    store = RelationshipStore(db, clock)
    ch = make_char()
    clock.t = ts(2026, 12, 21, 14)
    rel = await store.get("c1", 1)
    for day in range(40):
        rel = await store.on_interaction(ch, 1, hostile(affection_delta=-2.0))
        clock.t += 24 * HOUR
    assert rel.affection >= AFFECTION_FLOOR - 1e-9 and rel.trust >= 10.0 - 1e-9
    # 沒有敵意旗標的負面訊息則不受保護（行為維持原狀）
    rel2 = await store.get("c1", 2)
    start = rel2.affection
    for _ in range(40):
        rel2 = await store.on_interaction(ch, 2, Appraisal(affection_delta=-2.0))
        clock.t += 24 * HOUR
    assert rel2.affection < start


# ------------------------------------------------------------------ 被晾 / 承諾
async def test_neglect_and_broken_promise(db, clock):
    eng, ch = await mk(db, clock)
    t0 = clock.t
    for i, (role, content, off) in enumerate([("user", "嗨", -9 * HOUR), ("assistant", "我今天有點難過，可以聊聊嗎", -6 * HOUR)]):
        await db.execute("INSERT INTO messages(character_id, channel_id, author_id, role, content, created_at, "
                         "scope_key) VALUES ('c1',500,?,?,?,?,'dm:1')", (1 if role == "user" else 0, role, content, t0 + off))
    assert await eng.check_neglect(ch, 1) is True
    first = await eng.current(ch, 1)
    assert 0 < first <= q.NEGLECT_CEILING
    assert await eng.check_neglect(ch, 1) is False      # 同一則只算一次
    # 太快（<4 小時）不算
    await db.execute("DELETE FROM kv")
    await db.execute("UPDATE messages SET created_at=? WHERE role='assistant'", (t0 - HOUR,))
    assert await eng.check_neglect(ch, 1) is False
    # 承諾落空
    await db.execute("INSERT INTO memories(character_id, subject_user_id, category, content, importance, created_at,"
                     " updated_at, due_at, followup_done) VALUES ('c1',1,'promise','他答應週末陪我看電影',4,0,0,?,0)",
                     (t0 - 3 * 24 * HOUR,))
    assert await eng.check_broken_promises(ch, 1) == 1
    assert await eng.check_broken_promises(ch, 1) == 0


async def test_disabled_engine_is_inert(db, clock):
    eng, ch = await mk(db, clock)
    off = TensionEngine(db, clock, enabled=False)
    await eng.set(ch, 1, 0.9)
    assert await off.current(ch, 1) == 0.0
    assert (await off.on_appraisal(ch, 1, hostile(), "x")).event == ""


# ------------------------------------------------------------------ 描述（自然語言，不露數字）
def test_descriptions_have_no_numbers():
    for t in (0.0, 0.2, 0.4, 0.7, 1.0):
        for text in (q.describe_tension(t), q.style_hint(t)):
            assert not any(c.isdigit() for c in text)
    assert q.style_hint(0.0) == "" and q.describe_tension(0.05) == ""
    assert "原諒" in q.MAKEUP_HINT
    assert "不要罵人" in q.style_hint(0.8) or "不要人身攻擊" in q.style_hint(0.8)    # 永遠不殘忍


async def test_rel_describe_includes_tension_in_words(db, clock):
    from companion.state.relationship import RelationshipStore
    store = RelationshipStore(db, clock)
    rel = await store.get("c1", 1)
    rel.tension = 0.7
    text = store.describe(make_char(), rel)
    assert "吵" in text or "氣" in text
    assert not any(c.isdigit() for c in text)
    rel.tension = 0.0
    assert "氣" not in store.describe(make_char(), rel)


# ------------------------------------------------------------------ 回覆時機 + 連續對話硬規則
def timing_modes(n, tension, ctx_extra=None, appraisal=None, seed=1):
    cfg = Obj({"behavior": {"timing": {"late_enabled": True, "max_late_per_day": 6, "late_hours_max": 3,
                                       "min_gap_between_late_min": 45, "stale_drop_hours": 6,
                                       "continuous_window_min": 10}}})
    ch = Obj({"temperament": {"sociability": 0.5}, "reply_style": {"promptness": 0.5, "late_rate": 0.15}})
    free = Activity("free", 1.0, 0, "online")
    st = CharacterState("c1", energy=0.6, social=0.5)
    rel = Relationship("c1", 1, affection=30)
    out = {}
    rng = random.Random(seed)
    for _ in range(n):
        c = {"char": ch, "local_hour": 15.0, "silence_s": 7200.0, "tension": tension, **(ctx_extra or {})}
        m = decide.plan_reply_timing(free, st, rel, appraisal or Appraisal(), rng, cfg, c).mode
        out[m] = out.get(m, 0) + 1
    return out


def test_tension_makes_late_more_likely_mild_multiplier():
    calm = timing_modes(3000, 0.0)
    tense = timing_modes(3000, 1.0)
    late = lambda d: d.get("late", 0) + d.get("very_late", 0)
    assert late(tense) > late(calm) * 1.3
    assert late(tense) < late(calm) * 4            # 只是溫和的倍率，不是一律晚回


def test_continuous_conversation_rule_beats_tension():
    out = timing_modes(500, 1.0, ctx_extra={"heat_gap_s": 120.0})
    assert out.get("late", 0) == 0 and out.get("very_late", 0) == 0
    out = timing_modes(500, 1.0, ctx_extra={"heat_gap_s": 9 * 60.0})     # 9 分鐘 < 連續視窗 10 分鐘
    assert out.get("late", 0) == 0 and out.get("very_late", 0) == 0
    out = timing_modes(500, 1.0, ctx_extra={"continuous": True})
    assert out.get("late", 0) == 0 and out.get("very_late", 0) == 0


def test_distress_overrides_timing_even_with_tension():
    out = timing_modes(300, 1.0, appraisal=Appraisal(distress_level=0.8))
    assert set(out) == {"now"}
    out = timing_modes(300, 1.0, appraisal=Appraisal(distress_level=0.5))
    assert set(out) <= {"now", "soon"}


# ------------------------------------------------------------------ pipeline 整合
async def respond_once(ctx, ch, text, appraisal, reply="嗯", sender=None, mid=1):
    ctx.llm.appraisals.append(appraisal_json(**appraisal))
    ctx.llm.replies.append(reply)
    s = sender or FakeSender()
    ctx.clock.t += 5
    await ctx.pipeline.respond(ch, [dm_msg(mid, text, created=ctx.clock.t)], s)
    sys_prompts = [c["messages"][0]["content"] for c in ctx.llm.calls if c["purpose"] == "chat"]
    return s, sys_prompts[-1] if sys_prompts else ""


async def test_pipeline_hostility_to_sulky_to_makeup(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    llm = ScriptLLM()
    ctx = make_ctx(db, clock, llm)
    ch = make_char()
    await ctx.rel.get("c1", 1)
    # 1) 平常
    _, sp = await respond_once(ctx, ch, "在幹嘛", {})
    assert not sulky(sp)
    # 2) 敵意 → 角色這輪就會帶出不爽的提示（tension 已上升）
    _, sp = await respond_once(ctx, ch, "你很煩欸，閉嘴", dict(valence_impact=-0.9, intensity=0.9,
                                                              directed_hostility=0.95, affection_delta=-1.0), mid=2)
    assert (await ctx.tension.current(ch, 1)) >= 0.3
    assert sulky(sp)
    assert "tension" not in sp.lower()
    # 3) 下一輪（中性）仍然冷淡
    _, sp = await respond_once(ctx, ch, "喔", {}, mid=3)
    assert sulky(sp)
    # 4) 誠心道歉 → 氣消 + 「原諒」提示，並記一條低重要度的「和好了」事件記憶
    remembered = []

    async def remember_event(char, uid, content, **kw):
        remembered.append((uid, content, kw))
    ctx.mem.remember_event = remember_event
    _, sp = await respond_once(ctx, ch, "對不起，剛剛是我不好", dict(apology=True, affection_delta=0.5,
                                                                intensity=0.3), mid=4)
    assert "原諒" in sp
    assert 0.0 <= await ctx.tension.current(ch, 1) < q.CALM_AT    # 氣消了；剩一點點餘氣隨時間淡掉
    assert await ctx.rel.trust_penalty("c1", 1) > 0                 # 剛和好：信任暫時打點折
    assert len(remembered) == 1 and "和好" in remembered[0][1] and remembered[0][2]["importance"] == 1
    clock.t += 4 * 24 * HOUR
    assert await ctx.rel.trust_penalty("c1", 1) == 0.0              # 幾天後就恢復
    _, sp = await respond_once(ctx, ch, "吃飯了嗎", {}, mid=5)
    assert "原諒" not in sp and not sulky(sp)
    from human_helpers import decisions
    assert "tension" in await decisions(db)


async def test_pipeline_distress_overrides_tension(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM())
    ch = make_char()
    await ctx.rel.get("c1", 1)
    await ctx.tension.set(ch, 1, 0.9)
    _, sp = await respond_once(ctx, ch, "我真的撐不下去了，你也討厭我對不對",
                               dict(distress_level=0.8, valence_impact=-0.9, intensity=0.9, directed_hostility=0.8,
                                    reply_need="deep"))
    assert not sulky(sp)
    assert "溫柔" in sp                                  # 既有的危機提示：認真、溫柔地陪著
    rel = await ctx.rel.get("c1", 1)
    assert rel.affection >= 15


async def test_quarrel_disabled_means_no_effect(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), cfg_over={"behavior": {"quarrel_enabled": False}}, tension=False)
    ch = make_char()
    await ctx.rel.get("c1", 1)
    await db.execute("UPDATE relationships SET tension=0.9, tension_at=?", (clock.t,))
    _, sp = await respond_once(ctx, ch, "你很煩", dict(valence_impact=-0.9, intensity=0.9, directed_hostility=0.95))
    assert not sulky(sp)


async def test_tension_shortens_plan(db, clock):
    ch = make_char()
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM())
    rel = Relationship("c1", 1)
    rel.tension = 0.8
    plans = {ctx.pipeline._plan_tension("deep", rel, Appraisal(), random.Random(i)) for i in range(50)}
    assert plans <= {"normal", "short"} and "deep" not in plans
    plans = {ctx.pipeline._plan_tension("normal", rel, Appraisal(distress_level=0.6), random.Random(i))
             for i in range(50)}
    assert plans == {"normal"}                             # 安全規則：對方狀態不好不縮短
    rel.tension = 0.1
    assert ctx.pipeline._plan_tension("deep", rel, Appraisal(), random.Random(1)) == "deep"


async def test_proactive_fewer_and_no_miss_you_when_tense(db, clock):
    clock.t = ts(2026, 12, 21, 20)
    ctx = make_ctx(db, clock, ScriptLLM())
    rel = Relationship("c1", 1)
    rel.tension = 0.7
    assert ctx.pipeline._tension_mult(rel) < 0.5
    rel.tension = 0.0
    assert ctx.pipeline._tension_mult(rel) == 1.0


def test_appraisal_schema_backward_compatible():
    a = validate({"reply_need": "short"})
    assert a.directed_hostility == 0.0 and a.apology is False
    a = validate({"reply_need": "short", "directed_hostility": 3, "apology": True})
    assert a.directed_hostility == 1.0 and a.apology is True
    from companion.state.appraisal import SCHEMA
    assert {"directed_hostility", "apology"} <= set(SCHEMA["schema"]["required"])
