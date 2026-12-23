"""角色自己的看法（不什麼都附和）＋ 被敷衍時的小失落：yaml/提示詞/appraisal 欄位/每輪提示/張力/安全規則。"""
import random

import pytest
import yaml

from companion.behavior import opinion as op
from companion.prompt.builder import _chat_rules, _static_part, build_chat_messages
from companion.state import quarrel as q
from companion.state.appraisal import SCHEMA, SYSTEM_PROMPT, validate
from companion.types import Activity, Appraisal, Obj, Relationship
from human_helpers import (FakeSender, ScriptLLM, StubRng, appraisal_json, decisions, dm_msg, make_char, make_ctx,
                           ts)

HOUR = 3600.0
OPS = [{"text": "不吃香菜，覺得吃起來像肥皂", "keys": ["香菜"]}, "芋頭派，芋圓芋泥都愛"]


def seeking(topic="", **kw) -> Appraisal:
    return validate(appraisal_json(seeks_agreement=True, opinion_topic=topic, **kw))


def opi_char(**temp):
    return make_char(opinions=OPS, temperament={"grudge": 0.4, "assertiveness": 0.9, **temp})


def close_rel(**kw) -> Relationship:
    return Relationship("c1", 1, affection=55, trust=45, familiarity=40, stage="close", **kw)


# ================================================================== 看法：資料與提示詞
def test_opinions_parse_dict_and_plain_string():
    ops = op.opinions_of(opi_char())
    assert ops[0] == {"text": "不吃香菜，覺得吃起來像肥皂", "keys": ["香菜"]}
    assert ops[1]["text"] == "芋頭派，芋圓芋泥都愛" and "芋頭" in ops[1]["keys"]     # 沒寫 keys → 自動切詞
    assert op.opinions_of(make_char()) == [] and op.opinions_of(None) == []
    assert op.assertiveness_of(opi_char()) == 0.9 and op.assertiveness_of(make_char()) == 0.5
    assert op.assertiveness_of(make_char(temperament={"assertiveness": 7})) == 1.0


@pytest.mark.parametrize("cid", ["xiaoyu", "ahqing", "boyu", "yiheng", "yunjie", "_template"])
def test_every_character_has_opinions_and_assertiveness(cid):
    d = yaml.safe_load(open(f"characters/{cid}.yaml", encoding="utf-8"))
    ops = op.opinions_of(Obj(d))
    assert (4 if cid == "_template" else 6) <= len(ops) <= 10
    for o in ops:
        assert o["keys"] and all(isinstance(k, str) and k for k in o["keys"])
        assert len(o["text"]) <= 40 and not any(c.isdigit() for c in o["text"].replace("FPS", ""))
    a = d["temperament"]["assertiveness"]
    assert 0.0 <= float(a) <= 1.0
    assert 0.0 <= float(d["temperament"].get("mimicry", 0.5)) <= 1.0   # 學說話（mimic.py）的欄位


def test_assertiveness_matches_personality():
    a = {c: yaml.safe_load(open(f"characters/{c}.yaml", encoding="utf-8"))["temperament"]["assertiveness"]
         for c in ("xiaoyu", "ahqing", "boyu", "yiheng", "yunjie")}
    assert a["xiaoyu"] < a["boyu"] < a["yunjie"] < a["yiheng"] < a["ahqing"]   # 不擅長拒絕的小雨最低、直爽的阿晴最高


def test_static_prompt_has_opinions_and_is_stable():
    cfg = Obj({"safety": {"crisis_resources": "1925"}})
    ch = opi_char()
    s1, s2 = _static_part(cfg, ch, False), _static_part(cfg, ch, False)
    assert s1 == s2                                    # 只依角色檔：prompt cache 不受影響
    assert "## 你的喜好和看法" in s1 and "不吃香菜" in s1 and "芋頭派" in s1
    assert op.assertive_line(0.9) in s1 and "0.9" not in s1
    assert s1.index("你感興趣的事") < s1.index("你的喜好和看法") < s1.index("說話規則")
    plain = _static_part(cfg, make_char(), False)
    assert "你的喜好和看法" not in plain
    msgs = build_chat_messages(
        cfg=cfg, char=ch, user_name="阿明", profile="", memories=[], diary="", followups=[], state_desc="",
        rel_desc="", activity=Activity("free", 1.0, 0, "online"), today_events=[], now_local=__import__(
            "datetime").datetime(2026, 1, 2, 21, 0), plan="short", hints=["X"], history=[], batch_text="嗨",
        in_guild=False, tool_enabled=False)
    assert msgs[0]["content"].startswith(s1)


def test_assertive_line_levels_have_no_numbers():
    lines = {op.assertive_line(a) for a in (0.1, 0.5, 0.9)}
    assert len(lines) == 3 and not any(ch.isdigit() for ln in lines for ch in ln)


def test_chat_rule_says_you_dont_have_to_agree():
    r = _chat_rules()
    assert "不用什麼都附和" in r and "不要刻薄" in r and "不要否定對方的心情" in r


# ================================================================== 看法：appraisal 欄位
def test_appraisal_schema_has_opinion_fields_and_is_backward_compatible():
    req = set(SCHEMA["schema"]["required"])
    assert {"seeks_agreement", "opinion_topic"} <= req == set(SCHEMA["schema"]["properties"])
    assert "seeks_agreement" in SYSTEM_PROMPT.format(name="小雨")
    a = validate({"reply_need": "short"})              # 舊格式 → 預設值
    assert a.seeks_agreement is False and a.opinion_topic == ""
    a = validate({"reply_need": "normal", "seeks_agreement": True, "opinion_topic": "  香菜  " + "x" * 40})
    assert a.seeks_agreement is True and a.opinion_topic.startswith("香菜") and len(a.opinion_topic) <= 20
    a = validate({"reply_need": "normal", "seeks_agreement": "yes", "opinion_topic": "香菜"})
    assert a.seeks_agreement is False and a.opinion_topic == ""      # 只有真的 true 才算
    assert getattr(Appraisal(), "seeks_agreement", False) is False      # 預設 Appraisal 也能安全讀


def test_seek_keywords_fallback_and_feelings_never():
    assert op.seeks_agreement(Appraisal(), "欸你覺得香菜好吃嗎")
    assert op.seeks_agreement(Appraisal(), "我們去吃麻辣鍋好不好")
    assert not op.seeks_agreement(Appraisal(), "你還好不好")           # 關心不是在徵求附和
    assert not op.seeks_agreement(Appraisal(), "今天好冷")
    assert op.opinion_blocked(Appraisal(), close_rel(), "我覺得我好失敗") == "feelings"
    assert op.opinion_blocked(Appraisal(user_emotion="難過"), close_rel(), "你覺得呢") == "feelings"
    assert op.opinion_blocked(Appraisal(), close_rel(), "我想停藥你覺得呢") == "sensitive"
    assert op.opinion_blocked(Appraisal(), close_rel(), "我下個月要結婚了你覺得呢") == "sensitive"
    assert op.opinion_blocked(Appraisal(distress_level=0.5), close_rel(), "香菜") == "distress"
    assert op.opinion_blocked(Appraisal(apology=True), close_rel(), "香菜") == "quarrel"
    assert op.opinion_blocked(Appraisal(), close_rel(tension=0.4), "香菜") == "tension"
    assert op.opinion_blocked(Appraisal(), close_rel(), "香菜超好吃對吧") == ""


def test_matching_opinion_by_keyword_or_topic():
    ops = op.opinions_of(opi_char())
    assert op.matching_opinion(ops, "香菜超好吃對吧")["keys"] == ["香菜"]
    assert op.matching_opinion(ops, "你覺得那個綠綠的好吃嗎", topic="香菜")["keys"] == ["香菜"]
    assert op.matching_opinion(ops, "芋圓加芋泥是不是超讚")["text"].startswith("芋頭派")
    assert op.matching_opinion(ops, "你覺得珍奶好喝嗎") is None


# ================================================================== 看法：每輪提示
async def setup_ctx(db, clock, rng_values=(), **cfg_behavior):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), cfg_over={"behavior": cfg_behavior} if cfg_behavior else None)
    ctx.rng = StubRng(0, rng_values)
    return ctx


async def test_conflict_fires_with_opinion_line(db, clock):
    ctx = await setup_ctx(db, clock, [0.0])
    hints = await ctx.pipeline._opinion_hints(opi_char(), 1, close_rel(), seeking("香菜"), "香菜超好吃對吧", "normal",
                                              False)
    assert len(hints) == 1 and "這次不用附和" in hints[0] and "不吃香菜" in hints[0]
    assert "不要刻薄" in hints[0] and not any(c.isdigit() for c in hints[0])
    assert "opinion" in await decisions(db)


async def test_conflict_probability_scales_with_assertiveness(db, clock):
    ctx = await setup_ctx(db, clock, [0.7])
    meek = opi_char(assertiveness=0.1)           # p = (0.45+0.05)*1.0 = 0.5
    assert await ctx.pipeline._opinion_hints(meek, 1, close_rel(), seeking("香菜"), "香菜超好吃對吧", "normal",
                                             False) == []
    ctx.rng = StubRng(0, [0.7])
    bold = opi_char(assertiveness=1.0)           # p = 0.9
    assert await ctx.pipeline._opinion_hints(bold, 1, close_rel(), seeking("香菜"), "香菜超好吃對吧", "normal",
                                             False)


async def test_random_pushback_uses_assertiveness_and_familiarity(db, clock):
    ctx = await setup_ctx(db, clock, [0.4])
    ch = opi_char()                               # close：p = 0.5*0.9*1.0 = 0.45
    hints = await ctx.pipeline._opinion_hints(ch, 1, close_rel(), seeking("週末爬山"), "我打算週末去爬山", "normal",
                                              False)
    assert hints == [op.OPINION_HINT]
    ctx.rng = StubRng(0, [0.2])                  # stranger：p = 0.5*0.9*0.35 ≈ 0.16
    stranger = Relationship("c1", 2, stage="stranger")
    assert await ctx.pipeline._opinion_hints(ch, 2, stranger, seeking("爬山"), "我打算週末去爬山", "normal",
                                             False) == []


async def test_cooldowns(db, clock):
    ctx = await setup_ctx(db, clock, [0.0] * 10)
    ch, rel = opi_char(), close_rel()
    p = ctx.pipeline
    assert await p._opinion_hints(ch, 1, rel, seeking("香菜"), "香菜超好吃對吧", "normal", False)
    clock.t += 60
    assert await p._opinion_hints(ch, 1, rel, seeking("芋頭"), "芋泥是不是超讚", "normal", False) == []   # 太密
    clock.t += op.OPINION_CONFLICT_GAP_S
    assert await p._opinion_hints(ch, 1, rel, seeking("芋頭"), "芋泥是不是超讚", "normal", False)        # 換一件事可以
    clock.t += op.OPINION_CONFLICT_GAP_S
    # 同一件事剛槓過：當作一般話題，要等隨機的冷卻
    assert await p._opinion_hints(ch, 1, rel, seeking("芋頭"), "芋泥是不是超讚", "normal", False) == []
    clock.t += op.OPINION_GAP_S
    assert await p._opinion_hints(ch, 1, rel, seeking("芋頭"), "芋泥是不是超讚", "normal", False) == [op.OPINION_HINT]


async def test_never_when_unsafe_or_not_seeking_and_rng_untouched(db, clock):
    ctx = await setup_ctx(db, clock)
    ch, rel, p = opi_char(), close_rel(), ctx.pipeline
    state = ctx.rng.getstate()
    cases = [
        (seeking("香菜", distress_level=0.6), "香菜超好吃對吧", "normal", rel),
        (seeking("香菜", user_emotion="沮喪"), "香菜超好吃對吧", "normal", rel),
        (seeking("香菜"), "我覺得我好失敗 連香菜都不敢吃", "normal", rel),
        (seeking("香菜", apology=True), "對不起啦 香菜超好吃對吧", "normal", rel),
        (seeking("香菜"), "香菜超好吃對吧", "normal", close_rel(tension=0.5)),
        (seeking("香菜"), "香菜超好吃對吧", "chime", rel),
        (validate(appraisal_json()), "香菜", "normal", rel),            # 沒在等附和、也沒關鍵字
    ]
    for a, text, mode, r in cases:
        assert await p._opinion_hints(ch, 1, r, a, text, mode, False) == [], text
    assert await p._opinion_hints(make_char(), 1, rel, seeking("香菜"), "香菜超好吃對吧", "normal", False) == []
    assert ctx.rng.getstate() == state                # 不做的時候不動亂數（不影響其他功能的隨機）
    ctx2 = await setup_ctx(db, clock, [0.0], opinion_rate=0)
    assert await ctx2.pipeline._opinion_hints(ch, 1, rel, seeking("香菜"), "香菜超好吃對吧", "normal", False) == []


async def test_human_hints_uses_turn_text_from_tension_update(db, clock):
    ctx = await setup_ctx(db, clock, [0.0])
    ch, rel = opi_char(), close_rel()
    a = seeking("香菜")
    up = await ctx.pipeline._tension_update(ch, 1, rel, a, "香菜超好吃對吧", in_guild=False, mode="normal")
    hints = await ctx.pipeline._human_hints(ch, 1, rel, a, "normal", False, "dm:1", up)
    assert any("這次不用附和" in h for h in hints)


async def test_pipeline_prompt_gets_opinion_hint_but_not_in_distress(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), seed=3)
    ch = opi_char(assertiveness=1.0)
    await db.execute("INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
                     "stage,nickname,last_interaction_at,msg_count) VALUES ('c1',1,55,45,40,0,'close','',0,10)")

    async def turn(text, mid, **ap):
        ctx.llm.appraisals.append(appraisal_json(**ap))
        ctx.llm.replies.append("才不要")
        clock.t += op.OPINION_SAME_GAP_S + 60
        await ctx.pipeline.respond(ch, [dm_msg(mid, text, created=clock.t)], FakeSender())
        sps = [c["messages"][0]["content"] for c in ctx.llm.calls if c["purpose"] == "chat"]
        return sps[-1] if sps else ""

    for i in range(3):
        sp = await turn("我覺得我好難過 香菜超好吃對吧", 10 + i, seeks_agreement=True, opinion_topic="香菜",
                        distress_level=0.6, reply_need="normal")
        assert "這次不用附和" not in sp
    got = [await turn("香菜超好吃對吧", 20 + i, seeks_agreement=True, opinion_topic="香菜", reply_need="normal")
           for i in range(6)]
    assert any("這次不用附和" in sp and "不吃香菜" in sp for sp in got)
    assert all("## 你的喜好和看法" in sp for sp in got if sp)


# ================================================================== 被敷衍：判斷
@pytest.mark.parametrize("text,ok", [
    ("嗯", True), ("喔", True), ("好", True), ("ok", True), ("OK", True), ("👍", True), ("👍🏻", True), ("喔。", True),
    ("是喔", True), ("嗯\n喔", True), ("😐", True), ("<:pepe:123456>", True),
    ("嗯嗯", False), ("哈哈", False), ("😂", False), ("🥺", False), ("好喔", False), ("嗯 在忙", False), ("", False),
])
def test_is_minimal_reply(text, ok):
    assert q.is_minimal_reply(text) is ok


@pytest.mark.parametrize("turn,w", [
    ("我今天終於把那幅畫畫完了！花了三天欸", q.BRUSHOFF_STRONG),     # 心裡話/很開心的分享
    ("我剛看到一隻超胖的橘貓在巷口睡覺", 1.0),                         # 一般分享
    ("你今天過得怎樣？", 1.0),                                          # 開放式問題
    ("你吃飽了嗎", 0.0),                                                # 是非題：「嗯」就是答案
    ("我畫完了\n你要看嗎", 0.0),
    ("記得帶傘喔 晚點會下雨", 0.0),                                      # 叮嚀：「好」是答應
    ("晚安～\n好好睡", 0.0),                                            # 道別
    ("在幹嘛", 0.0),                                                    # 太短
])
def test_brushoff_weight(turn, w):
    assert q.brushoff_weight(turn) == w


def test_brushoff_hint_mild_and_no_numbers():
    assert q.brushoff_hint(0) == ""
    for lv in (1, 2):
        h = q.brushoff_hint(lv)
        assert "你在忙喔" in h and "不要明講生氣" in h and not any(c.isdigit() for c in h)
    assert q.BRUSHOFF_CEILING <= 0.25 < 0.35         # 只有一點點失落：到不了「冷淡」的程度


async def add(db, role, content, at, scope="dm:1"):
    await db.execute("INSERT INTO messages(character_id, channel_id, author_id, role, content, created_at, scope_key) "
                     "VALUES ('c1',500,?,?,?,?,?)", (1 if role == "user" else 0, role, content, at, scope))


async def mk_engine(db, clock, grudge=0.4):
    clock.t = ts(2026, 12, 21, 14)
    await db.execute("INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
                     "stage,nickname,last_interaction_at,msg_count) VALUES ('c1',1,55,45,40,0,'close','',0,10)")
    return q.TensionEngine(db, clock), make_char(temperament={"grudge": grudge})


async def test_check_brushoff_rises_once_and_caps(db, clock):
    eng, ch = await mk_engine(db, clock)
    t = clock.t
    await add(db, "user", "在幹嘛", t - 600)
    await add(db, "assistant", "我今天終於把那幅畫畫完了！花了三天欸", t - 300)
    await add(db, "user", "嗯", t - 5)
    bo = await eng.check_brushoff(ch, 1, "嗯")
    assert bo.level == 2 and bo.heartfelt and not bo.streak
    assert 0 < bo.after <= q.BRUSHOFF_CEILING
    assert (await eng.check_brushoff(ch, 1, "嗯")).level == 0      # 同一則只算一次
    for i in range(12):                                           # 一直被敷衍也只會到上限
        clock.t += 120
        await add(db, "assistant", f"跟你說我剛剛在巷口看到第{i}隻貓在睡覺", clock.t - 60)
        await add(db, "user", "喔", clock.t - 1)
        await eng.check_brushoff(ch, 1, "喔")
    assert await eng.current(ch, 1) <= q.BRUSHOFF_CEILING + 1e-9
    assert q.style_hint(await eng.current(ch, 1)) in ("", q.style_hint(0.2))   # 頂多「一點小彆扭」


async def test_check_brushoff_streak_and_grudge(db, clock):
    eng, ch = await mk_engine(db, clock, grudge=0.0)
    t = clock.t
    await add(db, "assistant", "我剛看到一隻超胖的橘貓在巷口睡覺", t - 900)
    await add(db, "user", "喔", t - 800)
    bo1 = await eng.check_brushoff(ch, 1, "喔")
    assert bo1.level == 1
    await add(db, "assistant", "樓下新開了一間滷味店 看起來不錯", t - 600)
    await add(db, "user", "嗯", t - 5)
    bo2 = await eng.check_brushoff(ch, 1, "嗯")
    assert bo2.level == 2 and bo2.streak                        # 連續兩次
    rise_low = bo1.after - bo1.before
    eng2, ch2 = await mk_engine(db, clock, grudge=1.0)
    await db.execute("UPDATE relationships SET tension=0")
    await db.execute("DELETE FROM kv")
    await db.execute("DELETE FROM messages")
    await add(db, "assistant", "我剛看到一隻超胖的橘貓在巷口睡覺", clock.t - 60)
    await add(db, "user", "喔", clock.t - 5)
    bo3 = await eng2.check_brushoff(ch2, 1, "喔")
    assert bo3.level == 1 and (bo3.after - bo3.before) > rise_low * 2   # 記仇的人比較在意


@pytest.mark.parametrize("setup,why", [
    ([("assistant", "你吃飽了嗎", -60)], "not_a_share"),
    ([("assistant", "記得帶傘喔 晚點會下雨", -60)], "not_a_share"),
    ([("assistant", "我剛看到一隻超胖的橘貓在巷口睡覺", -4 * HOUR)], "old"),
    ([("user", "我在上班 等等回你", -1800), ("assistant", "我剛看到一隻超胖的橘貓在巷口睡覺", -60)], "busy"),
    ([("user", "嗨", -120)], "no_turn"),
])
async def test_check_brushoff_skips(db, clock, setup, why):
    eng, ch = await mk_engine(db, clock)
    for role, content, off in setup:
        await add(db, role, content, clock.t + off)
    await add(db, "user", "嗯", clock.t - 2)
    bo = await eng.check_brushoff(ch, 1, "嗯")
    assert bo.level == 0 and bo.why == why
    assert await eng.current(ch, 1) == 0.0


# ================================================================== 被敷衍：接到 _tension_update / 提示
async def brush_setup(db, clock, hour=14, stage="close", **cfg_behavior):
    clock.t = ts(2026, 12, 21, hour)
    ctx = make_ctx(db, clock, ScriptLLM(), cfg_over={"behavior": cfg_behavior} if cfg_behavior else None)
    await db.execute("INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
                     f"stage,nickname,last_interaction_at,msg_count) VALUES ('c1',1,55,45,40,0,'{stage}','',0,10)")
    await add(db, "assistant", "我今天終於把那幅畫畫完了！花了三天欸", clock.t - 120)
    await add(db, "user", "嗯", clock.t - 2)
    return ctx, make_char(), await ctx.rel.get("c1", 1)


async def test_tension_update_brushoff_and_hint(db, clock):
    ctx, ch, rel = await brush_setup(db, clock)
    a = validate(appraisal_json(reply_need="short"))
    up = await ctx.pipeline._tension_update(ch, 1, rel, a, "嗯", in_guild=False, mode="normal")
    assert up.event == "brushoff" and up.brushoff == 2 and 0 < rel.tension <= q.BRUSHOFF_CEILING
    ds = await decisions(db)
    assert "brushoff" in ds and "tension" in ds
    hints = await ctx.pipeline._human_hints(ch, 1, rel, a, "normal", False, "dm:1", up)
    assert q.BRUSHOFF_HINT_STRONG in hints
    assert not any("這次不用附和" in h for h in hints)


@pytest.mark.parametrize("kw,app,guild,mode", [
    ({}, dict(distress_level=0.6), False, "normal"),
    ({}, dict(apology=True), False, "normal"),
    ({}, {}, True, "normal"),
    ({}, {}, False, "late"),
    ({"hour": 23}, {}, False, "normal"),                  # 深夜大家都在收尾
    ({"hour": 2}, {}, False, "normal"),
    ({"stage": "stranger"}, {}, False, "normal"),
    ({"brushoff_enabled": False}, {}, False, "normal"),
])
async def test_no_brushoff_when(db, clock, kw, app, guild, mode):
    ctx, ch, rel = await brush_setup(db, clock, **kw)
    a = validate(appraisal_json(reply_need="short", **app))
    up = await ctx.pipeline._tension_update(ch, 1, rel, a, "嗯", in_guild=guild, mode=mode)
    assert up is None or up.event != "brushoff"
    assert "brushoff" not in await decisions(db)
    hints = await ctx.pipeline._human_hints(ch, 1, rel, a, mode, guild, "dm:1", up)
    assert q.BRUSHOFF_HINT not in hints and q.BRUSHOFF_HINT_STRONG not in hints


async def test_brushoff_sometimes_breaks_silence(db, clock):
    ctx, ch, rel = await brush_setup(db, clock)
    ctx.rng = StubRng(0, [0.0])
    a = validate(appraisal_json(reply_need="none"))
    await ctx.pipeline._tension_update(ch, 1, rel, a, "嗯", in_guild=False, mode="normal")
    assert a.reply_need == "short"                         # 忍不住輕輕問一句
    await db.execute("DELETE FROM kv")
    ctx.rng = StubRng(0, [0.99])
    b = validate(appraisal_json(reply_need="none"))
    await ctx.pipeline._tension_update(ch, 1, rel, b, "嗯", in_guild=False, mode="normal")
    assert b.reply_need == "none"                          # 或是就不回了（也是一種在意）


async def test_pipeline_brushoff_reaches_prompt(db, clock):
    ctx, ch, _rel = await brush_setup(db, clock)
    await db.execute("DELETE FROM messages WHERE role='user'")     # 讓 pipeline 自己記這則「嗯」
    ctx.llm.appraisals.append(appraisal_json(reply_need="short"))
    ctx.llm.replies.append("你在忙喔")
    await ctx.pipeline.respond(ch, [dm_msg(1, "嗯", created=clock.t)], FakeSender())
    sps = [c["messages"][0]["content"] for c in ctx.llm.calls if c["purpose"] == "chat"]
    assert sps and "你在忙喔" in sps[-1] and "不要明講生氣" in sps[-1]
    assert 0 < await ctx.tension.current(ch, 1) <= q.BRUSHOFF_CEILING


def test_rng_free_helpers_are_deterministic():
    r = random.Random(1)
    s = r.getstate()
    q.is_minimal_reply("嗯")
    q.brushoff_weight("我剛看到一隻超胖的橘貓在巷口睡覺")
    assert r.getstate() == s
