"""防重複、共同回憶、狀態列顯示。"""
from __future__ import annotations

import random
from types import SimpleNamespace as NS

import pytest

from companion.behavior import repetition as rep
from companion.memory import milestones
from companion.state.engine import StateEngine, describe_state, interaction_deltas, presence_status
from companion.types import CharacterState, Msg, Relationship
from human_helpers import FakeSender, ScriptLLM, appraisal_json, dm_msg, make_char, make_ctx, ts
from test_special_days import seed_rel


# ------------------------------------------------------------------ 純函式
def test_openers_and_phrases_detected():
    msgs = ["欸我剛下班", "欸你吃了嗎", "欸今天好冷", "我覺得可以試試看啊", "這家我覺得可以試試", "那我覺得可以試試喔"]
    h = rep.style_hint(msgs)
    assert "欸" in h and "我覺得可以試試" in h
    assert rep.style_hint(["早安", "剛到家", "晚點說", "好啊走", "笑死", "貓又在鬧"]) == ""
    assert rep.style_hint([]) == ""


def test_ignore_names_and_user_words():
    msgs = ["小明明明來了", "小明明明早安", "小明明明晚安", "我去洗澡", "吃飯囉"]
    assert "小明明明" not in rep.style_hint(msgs, ignore=("小明明明",))


def test_is_repeat():
    old = ["今天上班真的累到不行，好想回家躺平", "晚安"]
    assert rep.is_repeat("今天上班真的累到不行，好想回家躺平！", old)
    assert not rep.is_repeat("晚安", old)                       # 短句重複很正常
    assert not rep.is_repeat("剛剛煮了咖哩，意外地好吃欸", old)
    assert rep.is_repeat("欸你在幹嘛\n今天上班真的累到不行，好想回家躺平", old)
    assert not rep.is_repeat("[[S1]]", old)


def test_told_events_and_states():
    ev = "去逛夜市，吃了好多東西"
    assert rep.already_told(ev, ["剛剛去逛夜市超爽"])
    assert not rep.already_told(ev, ["剛剛在畫圖"])
    out = rep.mark_told([ev, "洗衣機壞了"], ["剛剛去逛夜市超爽"])
    assert "說過" in out[0] and out[1] == "洗衣機壞了"
    assert rep.told_states(["hunger", "stress"], ["肚子好餓喔"]) == ["餓"]
    assert rep.asked_to_repeat("你剛剛說什麼") and not rep.asked_to_repeat("你在幹嘛")


# ------------------------------------------------------------------ 回覆流程
async def _say(db, clock, texts, scope="dm:1", age=600.0):
    for i, t in enumerate(texts):
        await db.execute("INSERT INTO messages(character_id, channel_id, author_id, role, content, created_at, scope_key)"
                         " VALUES ('c1',500,0,'assistant',?,?,?)", (t, clock.t - age + i, scope))


def _msg(clock, text, mid=9001):
    return Msg(discord_id=mid, channel_id=500, guild_id=None, author_id=1, author_name="阿明", content=text,
               created_at=clock.t)


REPEATED = "今天上班真的累到不行，好想回家躺平"


async def _reply(db, clock, replies, *, appraisal=None, text="你今天過得怎樣啊", said=(REPEATED,), **cfg):
    clock.t = ts(2026, 12, 22, 15)
    llm = ScriptLLM(replies=replies, appraisals=[{"reply_need": "normal", **(appraisal or {})}])
    ctx = make_ctx(db, clock, llm, **cfg)
    await seed_rel(db)
    await _say(db, clock, list(said))
    sender = FakeSender()
    await ctx.pipeline.respond(make_char(), [_msg(clock, text)], sender)
    return llm, sender, [c for c in llm.calls if c["purpose"] == "chat"]


async def test_repeated_reply_is_retried_once(db, clock):
    _llm, sender, chats = await _reply(db, clock, [REPEATED, "剛剛貓把杯子推下桌了"])
    assert len(chats) == 2 and "已經說過" in chats[1]["messages"][0]["content"]
    assert sender.sent and "貓" in "".join(sender.sent) and "躺平" not in "".join(sender.sent)


async def test_no_retry_when_fresh_asked_again_serious_or_disabled(db, clock):
    _l, _s, chats = await _reply(db, clock, ["剛剛貓把杯子推下桌了"])
    assert len(chats) == 1


@pytest.mark.parametrize("kw", [
    dict(text="你剛剛說什麼"),
    dict(appraisal={"distress_level": 0.9}),
    dict(cfg_over={"behavior": {"avoid_repeat": False}}),
])
async def test_no_retry_cases(db, clock, kw):
    _l, sender, chats = await _reply(db, clock, [REPEATED, "別的"], **kw)
    assert len(chats) == 1 and sender.sent


async def test_other_scope_does_not_leak(db, clock):
    """跟別人私訊說過的話，不會出現在這個人的提示裡。"""
    await db.execute("INSERT INTO messages(character_id, channel_id, author_id, role, content, created_at, scope_key)"
                     " VALUES ('c1',501,0,'assistant','我最喜歡小美煮的湯',?, 'dm:2')", (ts(2026, 12, 22, 14),))
    _l, _s, chats = await _reply(db, clock, ["我最喜歡小美煮的湯"])
    assert len(chats) == 1 and "小美" not in chats[0]["messages"][0]["content"]


# ------------------------------------------------------------------ 共同回憶
async def _mem(db, content, when, *, cat="event", imp=3, sens="normal", uid=1, emo="開心", sup=None):
    await db.execute(
        "INSERT INTO memories(character_id, subject_user_id, category, content, importance, sensitivity, emotion,"
        " created_at, superseded_by) VALUES ('c1',?,?,?,?,?,?,?,?)", (uid, cat, content, imp, sens, emo, when, sup))


async def _milestone(db, clock, days, *, memories=True):
    first = ts(2026, 9, 1, 12)
    await db.execute("INSERT INTO messages(character_id, channel_id, author_id, role, content, created_at, scope_key)"
                     " VALUES ('c1',500,1,'user','hi',?,'dm:1')", (first,))
    await seed_rel(db)
    if memories:
        await _mem(db, "他說第一次養貓，取名叫麻糬", first + 86400)
        await _mem(db, "一起笑他把鹽當成糖", first + 86400 * 14, cat="joke")
        await _mem(db, "他媽媽住院了", first + 86400 * 15, sens="private")
        await _mem(db, "他被主管罵哭", first + 86400 * 16, emo="難過")
        await _mem(db, "舊的說法", first + 86400 * 17, sup=1)
        await _mem(db, "別人的祕密", first + 86400 * 18, uid=2)
    clock.t = first + days * 86400
    llm = ScriptLLM(replies=["今天剛好認識一個月欸\n你那時候還在煩惱貓要叫什麼\n結果現在麻糬都比你有名"])
    ctx = make_ctx(db, clock, llm)
    ctx.rng = random.Random(1)
    sender = FakeSender()
    for _ in range(40):
        await ctx.pipeline.tick_proactive(make_char(), lambda uid: sender)
        if sender.sent:
            break
    return llm, sender


@pytest.mark.parametrize("days", [30, 100])
async def test_milestone_uses_shared_memories(db, clock, days):
    llm, sender = await _milestone(db, clock, days)
    p = llm.calls[-1]["messages"][0]["content"]
    assert f"認識滿 {days} 天" in p and "麻糬" in p and "鹽當成糖" in p and "160 字" in p
    for no in ("住院", "罵哭", "舊的說法", "別人的祕密"):
        assert no not in p
    assert len(sender.sent) == 3
    n = len(sender.sent)
    assert await db.fetchone("SELECT 1 AS x FROM kv WHERE key LIKE 'sd:c1:1:anniversary:%'")
    assert n == 3


async def test_milestone_without_memories_stays_short(db, clock):
    llm, sender = await _milestone(db, clock, 30, memories=False)
    p = llm.calls[-1]["messages"][0]["content"]
    assert "認識滿 30 天" in p and "160 字" not in p and sender.sent


def test_milestone_days_config():
    cfg = lambda v: NS(get=lambda k, d=None: {"milestone_days": v} if v is not None else {})  # noqa: E731
    assert milestones.milestone_days(cfg(None)) == milestones.DEFAULT_DAYS
    assert milestones.milestone_days(cfg([50, "7", "x", -1])) == (7, 50)
    assert milestones.milestone_days(cfg([])) == ()


# ------------------------------------------------------------------ 新狀態
def test_new_states_react_to_conversation():
    praise = NS(valence_impact=0.8, intensity=0.8, affection_delta=1.5)
    d = interaction_deltas(praise)
    assert d["touched"] > 0 and d["shy"] > 0 and d["insecure"] < 0
    assert interaction_deltas(NS(directed_hostility=0.9))["insecure"] > 0
    assert interaction_deltas(NS(distress_level=0.9))["playful"] < 0


async def test_cold_in_winter_hot_in_summer(db, clock):
    ctx = make_ctx(db, clock, ScriptLLM())
    eng: StateEngine = ctx.state
    jan, jul = (eng.extra_baseline(make_char(), t) for t in (ts(2026, 1, 15, 22), ts(2026, 7, 15, 14)))
    assert jan["chilly"] > jul["chilly"] and jul["sweaty"] > jan["sweaty"]


def test_presence_status_public_only_and_sticky():
    st = CharacterState("c1")
    assert presence_status(st) == ""
    st.loneliness = st.insecure = st.anxiety = 0.95
    assert presence_status(st) == ""                          # 情緒不公開
    st.hunger = 0.8
    label = presence_status(st)
    assert "餓" in label
    st.hunger = 0.6
    assert presence_status(st, label) == label and presence_status(st) == ""


def test_describe_new_states_no_digits():
    s = describe_state(CharacterState("c1", shy=0.9), Relationship("c1", 1))
    assert "害羞" in s and not any(ch.isdigit() for ch in s)
