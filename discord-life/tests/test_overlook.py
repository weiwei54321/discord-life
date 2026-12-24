"""漏看訊息：連發好幾則時偶爾漏看中間一兩則，之後不忙時才發現、補一句。"""
from __future__ import annotations

import json
import re

import pytest

from companion.behavior import overlook as O
from companion.behavior.overlook import OverlookMixin
from companion.memory import store
from companion.pipeline import Pipeline
from companion.types import Activity, Appraisal, CharacterState, Msg, Relationship
from human_helpers import ScriptLLM, StubRng, FakeSender, appraisal_json, decisions, make_char, make_ctx

INTEGRATED = issubclass(Pipeline, OverlookMixin)


class OP(Pipeline, OverlookMixin):      # 還沒整合進 Pipeline 時，測試自己掛上去（整合後也不衝突）
    pass


FREE = Activity(name="free", availability=1.0, until=0.0, presence="online")
WORK = Activity(name="work", availability=0.3, until=0.0, presence="dnd")
REST = CharacterState("c1")
DM = "dm:1"


def msg(mid, text, *, uid=1, guild=None, channel=500, **kw):
    return Msg(discord_id=mid, channel_id=channel, guild_id=guild, author_id=uid, author_name="阿明", content=text,
               created_at=0.0, is_dm=guild is None, **kw)


def batch3():
    return [msg(1, "我剛下班"), msg(2, "家裡的貓又在亂叫"), msg(3, "你在幹嘛")]


def setup(db, clock, values=(), **cfg):
    ctx = make_ctx(db, clock, cfg_over={"behavior": cfg} if cfg else None)
    ctx.rng = StubRng(values=values)
    return ctx, OP(ctx), make_char()


async def details(db, name):
    rows = await db.fetchall("SELECT detail_json FROM decision_log WHERE decision=? ORDER BY id", (name,))
    return [json.loads(r["detail_json"]) for r in rows]


async def log_batch(ctx, char, batch, scope=DM):
    for m in batch:
        await store.log_message(ctx.db, ctx.clock, character_id=char.id, guild_id=m.guild_id, channel_id=m.channel_id,
                                author_id=m.author_id, role="user", content=m.content, discord_msg_id=m.discord_id,
                                scope_key=scope)


async def hide_cat(ctx, p, char):
    """跑一次漏看（第 2 則）並當作回覆已送出。"""
    b = batch3()
    await log_batch(ctx, char, b)
    ctx.rng.values = [0.0, 0.9]
    vis, hid = await p._overlook_pick(char, 1, b, Appraisal(), FREE, REST, "normal", False)
    assert [m.discord_id for m in hid] == [2]
    await p._overlook_sent(char, 1, DM, hid, ["好喔"])
    return vis, hid


# ================================================================ 純函式
@pytest.mark.parametrize("text,kw,why", [
    ("家裡的貓又在亂叫", {}, ""),
    ("今天吃了拉麵", {}, ""),
    ("看這個", {"attachments": 1}, "media"),
    ("看這個", {"files": [{"ref": "f1"}]}, "media"),
    ("https://example.com/a", {}, "media"),
    ("小雨你看", {}, "name"),
    ("等等提醒我倒垃圾", {}, "reminder"),
    ("我們八點見", {}, "reminder"),
    ("今天好想哭", {}, "serious"),
    ("你是不是在生氣", {}, "serious"),
    ("幫我查一下天氣", {}, "ask"),
    ("你覺得這件好看嗎", {}, "ask"),
    ("我先去洗澡", {}, "bye"),
    ("哈哈哈哈", {}, "trivial"),
    ("好喔～", {}, "trivial"),
    ("真的假的哈哈", {}, "trivial"),
    ("今天" + "超級無敵" * 20, {}, "long"),
    ("", {}, "empty"),
])
def test_miss_reason(text, kw, why):
    m = msg(5, text, **kw)
    assert O.miss_reason(m, 1, 3, make_char(), in_guild=False) == why


def test_last_keep_and_guild_mention_never_missed():
    c = make_char()
    assert O.miss_reason(msg(5, "家裡的貓又在亂叫"), 2, 3, c, in_guild=False) == "last"
    assert O.miss_reason(msg(5, "家裡的貓又在亂叫"), 1, 3, c, in_guild=False, keep_ids={5}) == "keep"
    m = msg(5, "家裡的貓又在亂叫", guild=9, mentioned=True)
    assert O.miss_reason(m, 1, 3, c, in_guild=True) == "name"
    assert O.miss_reason(msg(5, "家裡的貓又在亂叫", mentioned=True), 1, 3, c, in_guild=False) == ""   # 私訊一律 mentioned


def test_weights_prefer_short_middle_lines():
    assert O.miss_weight("貓在叫", 1) > O.miss_weight("貓在叫", 0)
    assert O.miss_weight("貓在叫", 1) > O.miss_weight("今天回家的路上看到一隻很胖的橘貓一直跟著我走", 1)
    assert O.miss_weight("你吃飯了嗎", 1) < O.miss_weight("我吃飽了", 1)


def test_probability_grows_with_batch_fatigue_and_busyness():
    p3 = O.overlook_probability(3, 0.15, REST, FREE)
    assert p3 == pytest.approx(0.15)
    assert O.overlook_probability(5, 0.15, REST, FREE) > p3
    assert O.overlook_probability(3, 0.15, REST, WORK) > p3
    tired = CharacterState("c1", energy=0.1, sleepiness=0.9)
    assert O.overlook_probability(3, 0.15, tired, FREE) > p3
    assert O.overlook_probability(8, 0.15, tired, WORK) == O.MAX_P
    assert O.overlook_probability(1, 0.15, REST, FREE) == 0.0
    assert O.overlook_probability(3, 0.0, REST, FREE) == 0.0


def test_complaint_and_repeat_detection():
    for t in ("你都不理我", "你沒看到我剛剛說的嗎", "已讀不回喔", "我剛剛說的呢", "理我啦"):
        assert O.ignored_complaint(t), t
    for t in ("今天天氣好", "你有看到我的貓嗎", "好想睡"):
        assert not O.ignored_complaint(t), t
    assert O.repeated("家裡的貓又在亂叫", ["欸 家裡的貓又在亂叫啦"])
    assert O.repeated("家裡的貓又在亂叫", ["家裡貓又在亂叫"])
    assert not O.repeated("家裡的貓又在亂叫", ["今天好冷", "貓"])


def test_notice_hint_is_natural_language():
    now = 10_000.0
    h = O.notice_hint([{"text": "家裡的貓又在亂叫", "ts": now - 60}], now=now)
    assert "「家裡的貓又在亂叫」" in h and "剛剛" in h and "欸剛剛沒看到你說" in h
    assert not re.search(r"\d", h)
    late = O.notice_hint([{"text": "a" * 80, "ts": now - 3 * 3600}], now=now, complained=True)
    assert "抱歉" in late and "早一點的時候" in late and "…" in late


# ================================================================ 漏看
@pytest.mark.asyncio
async def test_pick_hides_a_middle_line_and_logs(db, clock):
    ctx, p, c = setup(db, clock, [0.0, 0.9])
    vis, hid = await p._overlook_pick(c, 1, batch3(), Appraisal(), FREE, REST, "normal", False)
    assert [m.discord_id for m in vis] == [1, 3] and [m.discord_id for m in hid] == [2]
    d = (await details(db, "overlook"))[0]
    assert d["idx"] == [1] and d["hidden"] == [2] and d["mode"] == "normal" and d["p"] == pytest.approx(O.DEFAULT_OVERLOOK_RATE)
    assert "家裡的貓" not in p._batch_text(vis, False)


@pytest.mark.asyncio
async def test_pick_respects_probability(db, clock):
    ctx, p, c = setup(db, clock, [0.99])
    vis, hid = await p._overlook_pick(c, 1, batch3(), Appraisal(), FREE, REST, "normal", False)
    assert hid == [] and len(vis) == 3 and ctx.rng.values == []
    assert "overlook" not in await decisions(db)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["wake", "chime", "distress", "apology", "deep", "tension", "complaint", "reminder",
                                  "heavy", "unsafe_only", "single"])
async def test_pick_never_when_unsafe_and_does_not_touch_rng(db, clock, case):
    ctx, p, c = setup(db, clock, [0.0, 0.0, 0.0])
    b, ap, mode, rel = batch3(), Appraisal(), "normal", None
    if case in ("wake", "chime"):
        mode = case
    elif case == "distress":
        ap = Appraisal(distress_level=0.5)
    elif case == "apology":
        ap = Appraisal(apology=True)
    elif case == "deep":
        ap = Appraisal(reply_need="deep")
    elif case == "tension":
        rel = Relationship("c1", 1, tension=0.5)
    elif case == "complaint":
        b[0].content = "你都不理我"
    elif case == "reminder":
        b[0].content = "等等提醒我倒垃圾"
    elif case == "heavy":
        b[0].content = "今天被罵好想哭"
    elif case == "unsafe_only":
        b = [msg(1, "看", attachments=1), msg(2, "小雨在嗎"), msg(4, "https://x.tw"), msg(3, "你在幹嘛")]
    elif case == "single":
        b = [msg(1, "家裡的貓又在亂叫")]
    vis, hid = await p._overlook_pick(c, 1, b, ap, FREE, REST, mode, False, rel=rel)
    assert hid == [] and len(vis) == len(b)
    assert ctx.rng.values == [0.0, 0.0, 0.0]          # 沒抽亂數：不影響其他行為


@pytest.mark.asyncio
async def test_keep_ids_protect_the_reply_target(db, clock):
    ctx, p, c = setup(db, clock, [0.0, 0.9])
    vis, hid = await p._overlook_pick(c, 1, batch3(), Appraisal(), FREE, REST, "late", False, keep_ids={2})
    assert [m.discord_id for m in hid] == [1]


@pytest.mark.asyncio
async def test_big_batch_can_miss_two(db, clock):
    ctx, p, c = setup(db, clock, [0.0, 0.1, 0.0, 0.0])
    b = [msg(i, t) for i, t in enumerate(["剛到家", "外面好冷", "貓在睡", "我買了雞排", "好香", "你在幹嘛"], 1)]
    vis, hid = await p._overlook_pick(c, 1, b, Appraisal(), FREE, REST, "normal", False)
    assert len(hid) == 2 and b[-1] in vis and len(vis) == 4


@pytest.mark.asyncio
async def test_recent_complaint_lowers_the_chance(db, clock):
    ctx, p, c = setup(db, clock, [0.05, 0.9])
    vis, hid = await p._overlook_pick(c, 1, batch3(), Appraisal(), FREE, REST, "normal", False)
    assert len(hid) == 1                                  # 0.05 < 0.08（預設 overlook_rate）
    ctx2, p2, _ = setup(db, clock, [0.05, 0.9])
    await db.execute("DELETE FROM decision_log")
    await log_batch(ctx2, c, [msg(70, "你剛剛都不理我")])
    vis, hid = await p2._overlook_pick(c, 1, [msg(11, "我剛下班"), msg(12, "家裡的貓又在亂叫"), msg(13, "你在幹嘛")],
                                       Appraisal(), FREE, REST, "normal", False)
    assert hid == []                                      # 0.05 >= 0.08 × 0.2


@pytest.mark.asyncio
async def test_pending_and_cooldown_block_new_misses(db, clock):
    ctx, p, c = setup(db, clock)
    await hide_cat(ctx, p, c)
    ctx.rng.values = [0.0, 0.0]
    b = [msg(21, "剛到家"), msg(22, "外面好冷"), msg(23, "你在幹嘛")]
    assert (await p._overlook_pick(c, 1, b, Appraisal(), FREE, REST, "normal", False))[1] == []   # 還沒發現上一個
    await p._kv_del(p._overlook_key(c, DM))
    assert (await p._overlook_pick(c, 1, b, Appraisal(), FREE, REST, "normal", False))[1] == []   # 冷卻中
    clock.advance(121 * 60)
    ctx.rng.values = [0.0, 0.0]
    assert len((await p._overlook_pick(c, 1, b, Appraisal(), FREE, REST, "normal", False))[1]) == 1


@pytest.mark.asyncio
async def test_force_skips_chance_but_not_safety(db, clock):
    ctx, p, c = setup(db, clock, [0.99, 0.9])
    p.force_overlook("c1", 1)
    vis, hid = await p._overlook_pick(c, 1, batch3(), Appraisal(distress_level=0.8), FREE, REST, "normal", False)
    assert hid == []
    vis, hid = await p._overlook_pick(c, 1, batch3(), Appraisal(), FREE, REST, "normal", False)
    assert len(hid) == 1 and (await details(db, "overlook"))[0]["forced"] is True
    assert not p._overlook_forced("c1", 1)                # 用一次就清掉


# ================================================================ 記錄、隱藏、發現
@pytest.mark.asyncio
async def test_only_recorded_when_the_reply_was_sent(db, clock):
    ctx, p, c = setup(db, clock, [0.0, 0.9])
    b = batch3()
    vis, hid = await p._overlook_pick(c, 1, b, Appraisal(), FREE, REST, "normal", False)
    await p._overlook_sent(c, 1, DM, hid, [])
    assert await p._overlook_hidden_ids(c, DM) == set()
    await p._overlook_sent(c, 1, DM, hid, ["好喔"])
    assert await p._overlook_hidden_ids(c, DM) == {2}


@pytest.mark.asyncio
async def test_noticed_on_a_later_free_turn(db, clock):
    ctx, p, c = setup(db, clock)
    await hide_cat(ctx, p, c)
    assert (await store.recent_messages(db, c.id, DM, 10))[1]["content"] == "家裡的貓又在亂叫"   # 資料庫完整
    clock.advance(300)
    ctx.rng.values = [0.0]
    hints = await p._overlook_hints(c, 1, DM, "好累喔", "normal", appraisal=Appraisal(), activity=FREE)
    assert len(hints) == 1 and "「家裡的貓又在亂叫」" in hints[0] and "剛剛" in hints[0]
    assert await p._overlook_hidden_ids(c, DM) == {2}      # 這輪還是看不到原句（提示已經引述了）
    await p._overlook_sent(c, 1, DM, [], ["欸剛剛沒看到你說貓在叫"])
    assert await p._overlook_hidden_ids(c, DM) == set()
    assert (await details(db, "overlook_noticed"))[0]["ids"] == [2]


@pytest.mark.asyncio
async def test_not_noticed_while_busy_distressed_or_unlucky(db, clock):
    ctx, p, c = setup(db, clock)
    await hide_cat(ctx, p, c)
    ctx.rng.values = [0.0]
    assert await p._overlook_hints(c, 1, DM, "在嗎", "normal", appraisal=Appraisal(), activity=WORK) == []
    assert await p._overlook_hints(c, 1, DM, "在嗎", "normal", appraisal=Appraisal(distress_level=0.6),
                                   activity=FREE) == []
    assert await p._overlook_hints(c, 1, DM, "在嗎", "normal", appraisal=Appraisal(), activity=FREE, busy=True) == []
    assert await p._overlook_hints(c, 1, DM, "在嗎", "wake", appraisal=Appraisal(), activity=FREE) == []
    assert ctx.rng.values == [0.0]
    ctx.rng.values = [0.99]
    assert await p._overlook_hints(c, 1, DM, "在嗎", "normal", appraisal=Appraisal(), activity=FREE) == []
    assert (await p._overlook_load(c, DM))[0]["turns"] == 1            # 下一輪更容易發現
    await p._overlook_sent(c, 1, DM, [], ["嗯"])                       # 沒發現的那輪送出去，也不會被清掉
    assert await p._overlook_hidden_ids(c, DM) == {2}
    ctx.rng.values = [0.6]                                             # 0.5 + 0.15 → 0.65
    assert len(await p._overlook_hints(c, 1, DM, "在嗎", "late", appraisal=Appraisal(), activity=FREE)) == 1


@pytest.mark.asyncio
async def test_complaint_makes_it_notice_even_when_busy(db, clock):
    ctx, p, c = setup(db, clock)
    await hide_cat(ctx, p, c)
    hints = await p._overlook_hints(c, 1, DM, "你都不理我", "normal", appraisal=Appraisal(distress_level=0.6),
                                    activity=WORK, busy=True)
    assert len(hints) == 1 and "抱歉" in hints[0] and "家裡的貓又在亂叫" in hints[0]


@pytest.mark.asyncio
async def test_expires_after_some_hours(db, clock):
    ctx, p, c = setup(db, clock)
    await hide_cat(ctx, p, c)
    clock.advance(3 * 3600 + 60)
    assert await p._overlook_hidden_ids(c, DM) == set()
    assert "overlook_expired" in await decisions(db)
    assert await p._overlook_hints(c, 1, DM, "在嗎", "normal", appraisal=Appraisal(), activity=FREE) == []


@pytest.mark.asyncio
async def test_cleared_when_the_user_says_it_again(db, clock):
    ctx, p, c = setup(db, clock)
    await hide_cat(ctx, p, c)
    clock.advance(60)
    await log_batch(ctx, c, [msg(30, "欸家裡的貓又在亂叫啦")])
    ctx.rng.values = [0.0]
    assert await p._overlook_hints(c, 1, DM, "欸家裡的貓又在亂叫啦", "normal", appraisal=Appraisal(),
                                   activity=FREE) == []
    assert await p._overlook_hidden_ids(c, DM) == set()
    assert (await details(db, "overlook_cleared"))[0]["reason"] == "repeated"
    assert ctx.rng.values == [0.0]


@pytest.mark.asyncio
async def test_dm_miss_never_shows_up_in_a_guild_prompt(db, clock):
    ctx, p, c = setup(db, clock)
    await hide_cat(ctx, p, c)
    ctx.rng.values = [0.0]
    assert await p._overlook_hints(c, 1, "ch:500", "在嗎", "normal", appraisal=Appraisal(), activity=FREE) == []
    assert await p._overlook_hidden_ids(c, "ch:500") == set()
    assert await p._overlook_hints(c, 2, DM, "在嗎", "normal", appraisal=Appraisal(), activity=FREE) == []


@pytest.mark.asyncio
async def test_guild_miss_stays_in_its_channel(db, clock):
    ctx, p, c = setup(db, clock, [0.0, 0.9])
    b = [msg(1, "我剛下班", guild=9, mentioned=False), msg(2, "家裡的貓又在亂叫", guild=9),
         msg(3, "小雨你在幹嘛", guild=9, mentioned=True)]
    vis, hid = await p._overlook_pick(c, 1, b, Appraisal(), FREE, REST, "normal", True)
    assert [m.discord_id for m in hid] == [2] and "家裡的貓" not in p._batch_text(vis, True)
    await p._overlook_sent(c, 1, "ch:500", hid, ["嗯"])
    assert await p._overlook_hidden_ids(c, "ch:500") == {2} and await p._overlook_hidden_ids(c, DM) == set()
    st = await p.overlook_status(c, "ch:500")
    assert st[0]["id"] == 2 and st[0]["uid"] == 1


@pytest.mark.asyncio
async def test_rate_zero_turns_everything_off(db, clock):
    ctx, p, c = setup(db, clock, [0.0, 0.9], overlook_rate=0)
    p.force_overlook("c1", 1)
    assert (await p._overlook_pick(c, 1, batch3(), Appraisal(), FREE, REST, "normal", False))[1] == []
    assert await p._overlook_hints(c, 1, DM, "在嗎", "normal", appraisal=Appraisal(), activity=FREE) == []


# ================================================================ 整合後（pipeline 已掛上 OverlookMixin 才跑）
@pytest.mark.asyncio
@pytest.mark.skipif(not INTEGRATED, reason="pipeline 還沒接上 OverlookMixin")
async def test_e2e_hidden_then_noticed_then_back_in_history(db, clock):
    ctx = make_ctx(db, clock, llm=ScriptLLM(), cfg_over={"behavior": {"overlook_notice_rate": 1.0,
                                                                       "timing": {"late_enabled": False}}})
    char = make_char()
    pipe = ctx.pipeline

    async def turn(batch):
        ctx.llm.replies, ctx.llm.appraisals = ["好喔"] * 3, [appraisal_json()]
        n = len(ctx.llm.calls)
        await pipe.respond(char, batch, FakeSender())
        return next(x["messages"] for x in ctx.llm.calls[n:] if x["purpose"] == "chat")

    pipe.force_overlook("c1", 1)
    now = clock.now()
    m1 = await turn([Msg(1, 500, None, 1, "阿明", "小雨我跟你說", now),         # 叫到名字：不會漏看
                     Msg(2, 500, None, 1, "阿明", "家裡的貓又在亂叫", now), Msg(3, 500, None, 1, "阿明", "你在幹嘛", now)])
    assert "家裡的貓" not in m1[-1]["content"] and "小雨我跟你說" in m1[-1]["content"]
    assert len(await store.recent_messages(db, "c1", DM, 20)) >= 4          # 三則都記進資料庫
    m2 = await turn([Msg(4, 500, None, 1, "阿明", "在嗎", clock.now())])
    assert "漏看" in m2[0]["content"] and "家裡的貓又在亂叫" in m2[0]["content"]
    assert not any("家裡的貓" in (x["content"] or "") for x in m2[1:])
    m3 = await turn([Msg(5, 500, None, 1, "阿明", "嗯嗯", clock.now())])
    assert any(x["content"] == "家裡的貓又在亂叫" for x in m3[1:-1])        # 發現之後回到對話紀錄
