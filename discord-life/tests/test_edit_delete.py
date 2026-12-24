"""注意到使用者刪除/改字：DB 標記、機率閘門、冷卻、睡覺不評論、隱私清除、改字更新與下一輪提示。"""
import json
import random
from types import SimpleNamespace as NS

import pytest

from companion.behavior.human import SENSITIVE_RE, edit_is_meaningful
from companion.memory import store
from human_helpers import (FakeSender, ScriptLLM, StubRng, appraisal_json, decisions, dm_msg, make_char, make_ctx,
                           ts)

NOTICE = {"delete": ["欸你剛剛收回了什麼"], "edit": ["你改字了喔"]}
HOUR = 3600.0


def char_with_phrases(**over):
    return make_char(notice_phrases=NOTICE, **over)


class Env:
    pass


async def setup(db, clock, *, char=None, cfg_over=None, values=(0.0, 0.5), llm=None, allowed=(1,)):
    clock.t = ts(2026, 12, 21, 14)
    e = Env()
    e.llm = llm or ScriptLLM()
    e.ctx = make_ctx(db, clock, e.llm, cfg_over=cfg_over, allowed=allowed)
    e.ctx.rng = StubRng(1, values)
    e.ctx.pipeline.ctx = e.ctx
    e.char = char or char_with_phrases()
    e.sender = FakeSender()
    e.pipe = e.ctx.pipeline
    await e.ctx.rel.get("c1", 1)
    return e


async def put_user_msg(e, mid=111, text="我剛剛看到一隻好胖的貓", *, uid=1, guild=None, age=30.0, scope=None):
    scope = scope or (f"dm:{uid}" if guild is None else "ch:500")
    row = await e.ctx.db.execute(
        "INSERT INTO messages(character_id, guild_id, channel_id, author_id, role, content, discord_msg_id, "
        "created_at, extracted, scope_key) VALUES ('c1',?,500,?,'user',?,?,?,0,?)",
        (guild, uid, text, mid, e.ctx.clock.now() - age, scope))
    return row


async def put_reply(e, text="哈哈真的假的"):
    await store.log_message(e.ctx.db, e.ctx.clock, character_id="c1", guild_id=None, channel_id=500, author_id=0,
                            role="assistant", content=text, discord_msg_id=777, scope_key="dm:1")


# ------------------------------------------------------------------ 刪除
async def test_delete_marks_and_notices_with_yaml_phrase(db, clock):
    e = await setup(db, clock, cfg_over={"privacy": {"purge_deleted_messages": False}})
    await put_user_msg(e)
    t0 = clock.t
    r = await e.pipe.handle_deleted(e.char, 500, 111, e.sender)
    assert r == "noticed" and e.sender.sent == ["欸你剛剛收回了什麼"]
    assert 60 <= clock.t - t0 <= 180                      # 1~3 分鐘後才開口
    row = await db.fetchone("SELECT * FROM messages WHERE discord_msg_id=111")
    assert row["deleted_at"] is not None and row["content"] == "我剛剛看到一隻好胖的貓"   # 關掉清除時保留在歷史
    assert "notice" in await decisions(db) and e.llm.calls == []        # 零成本：沒有呼叫模型
    assert (await db.fetchone("SELECT content FROM messages WHERE role='assistant'"))["content"] == "欸你剛剛收回了什麼"
    assert await e.pipe.handle_deleted(e.char, 500, 111, e.sender) == "dup"


async def test_delete_model_fallback_never_sees_deleted_text(db, clock):
    llm = ScriptLLM(replies=["欸你收回什麼啦"])
    e = await setup(db, clock, char=make_char(), llm=llm)       # 沒有 notice_phrases
    await put_user_msg(e, text="我跟前任復合了")
    assert await e.pipe.handle_deleted(e.char, 500, 111, e.sender) == "noticed"
    assert e.sender.sent == ["欸你收回什麼啦"]
    call = e.llm.calls[0]
    assert call["purpose"] == "notice"
    assert "前任" not in json.dumps(call["messages"], ensure_ascii=False)


async def test_gate_fail_still_marks_deleted(db, clock):
    e = await setup(db, clock, values=(0.99,))
    await put_user_msg(e)
    assert await e.pipe.handle_deleted(e.char, 500, 111, e.sender) == "gate"
    assert e.sender.sent == []
    assert (await db.fetchone("SELECT deleted_at FROM messages"))["deleted_at"] is not None


async def test_seeded_rate_is_reasonable_and_deterministic(tmp_path, clock):
    from companion.db import DB

    async def run(seed, name):
        d = await DB.open(str(tmp_path / name))
        e = await setup(d, clock, cfg_over={"behavior": {"notice_delete_rate": 0.5, "notice_cooldown_min": 0}})
        e.ctx.rng = random.Random(seed)
        n = 0
        for i in range(120):
            await put_user_msg(e, mid=1000 + i, age=5.0)
            if await e.pipe.handle_deleted(e.char, 500, 1000 + i, e.sender) == "noticed":
                n += 1
        await d.close()
        return n
    a, b = await run(7, "a.db"), await run(7, "b.db")
    assert a == b and 15 < a < 100


async def test_asleep_or_busy_never_comments(db, clock):
    sleeper = make_char(notice_phrases=NOTICE, schedule={
        "timezone": "Asia/Taipei", "jitter_min": 0,
        "weekday": [{"start": "00:00", "end": "24:00", "activity": "sleep"}],
        "weekend": [{"start": "00:00", "end": "24:00", "activity": "sleep"}]})
    e = await setup(db, clock, char=sleeper)
    await put_user_msg(e)
    assert await e.pipe.handle_deleted(e.char, 500, 111, e.sender) == "unavailable"
    worker = make_char(notice_phrases=NOTICE, schedule={
        "timezone": "Asia/Taipei", "jitter_min": 0,
        "weekday": [{"start": "00:00", "end": "24:00", "activity": "work", "availability": 0.3}],
        "weekend": [{"start": "00:00", "end": "24:00", "activity": "work", "availability": 0.3}]})
    e.char = worker
    await put_user_msg(e, mid=112)
    assert await e.pipe.handle_deleted(e.char, 500, 112, e.sender) == "unavailable"
    assert e.sender.sent == []


async def test_cooldown_between_notices(db, clock):
    e = await setup(db, clock, values=(0.0, 0.5, 0.0, 0.5, 0.0, 0.5))
    await put_user_msg(e, mid=1)
    assert await e.pipe.handle_deleted(e.char, 500, 1, e.sender) == "noticed"
    await put_user_msg(e, mid=2, age=5.0)
    assert await e.pipe.handle_deleted(e.char, 500, 2, e.sender) == "cooldown"
    clock.t += 31 * 60
    await put_user_msg(e, mid=3, age=5.0)
    assert await e.pipe.handle_deleted(e.char, 500, 3, e.sender) == "noticed"
    assert len(e.sender.sent) == 2


async def test_old_guild_sensitive_disabled_unknown_ignored(db, clock):
    e = await setup(db, clock, allowed=(1,))
    await put_user_msg(e, mid=1, age=11 * 60)
    assert await e.pipe.handle_deleted(e.char, 500, 1, e.sender) == "old"             # 超過 10 分鐘的不評論
    await put_user_msg(e, mid=2, guild=9)
    assert await e.pipe.handle_deleted(e.char, 500, 2, e.sender) == "guild"           # 只在私訊評論
    await put_user_msg(e, mid=3, text="我好想死")
    assert await e.pipe.handle_deleted(e.char, 500, 3, e.sender) == "sensitive"       # 敏感內容不碰
    assert SENSITIVE_RE.search("我的密碼是1234") and not SENSITIVE_RE.search("今天天氣好")
    assert await e.pipe.handle_deleted(e.char, 500, 999, e.sender) == "unknown"
    await put_user_msg(e, mid=4, uid=2)
    assert await e.pipe.handle_deleted(e.char, 500, 4, e.sender) == "ignored"         # 不在白名單
    assert (await db.fetchone("SELECT deleted_at FROM messages WHERE discord_msg_id=4"))["deleted_at"] is None
    assert e.sender.sent == []
    e2 = await setup(db, clock, cfg_over={"behavior": {"notice_delete_rate": 0}})
    await put_user_msg(e2, mid=5)
    assert await e2.pipe.handle_deleted(e2.char, 500, 5, e2.sender) == "disabled"


async def test_interrupted_by_new_message_skips(db, clock):
    e = await setup(db, clock)
    e.sender = FakeSender(interrupted=True)
    await put_user_msg(e)
    assert await e.pipe.handle_deleted(e.char, 500, 111, e.sender) == "interrupted"
    assert e.sender.sent == []


async def test_purge_option(db, clock):
    e = await setup(db, clock, values=(0.99,))          # 預設就清除
    await put_user_msg(e, text="這是秘密行程")
    await e.pipe.handle_deleted(e.char, 500, 111, e.sender)
    row = await db.fetchone("SELECT content, extracted, deleted_at FROM messages")
    assert row["content"] == "[已刪除]" and row["extracted"] == 1 and row["deleted_at"]
    hist = await store.recent_messages(db, "c1", "dm:1", 10)
    assert "秘密" not in json.dumps(hist, ensure_ascii=False)
    # 明確關掉清除：extracted 仍是 0、文字保留
    e2 = await setup(db, clock, cfg_over={"privacy": {"purge_deleted_messages": False}}, values=(0.99,))
    await put_user_msg(e2, mid=222, text="另一則")
    await e2.pipe.handle_deleted(e2.char, 500, 222, e2.sender)
    row = await db.fetchone("SELECT content, extracted FROM messages WHERE discord_msg_id=222")
    assert row["content"] == "另一則" and row["extracted"] == 0


async def _put_group(e, mid, uid, role, text):
    await e.ctx.db.execute(
        "INSERT INTO messages(character_id, guild_id, channel_id, author_id, role, content, discord_msg_id, "
        "created_at, extracted, scope_key) VALUES ('c1',9,500,?,?,?,?,?,0,'ch:500')",
        (uid, role, text, mid, e.ctx.clock.now() - 30))


async def test_group_other_role_deleted_is_purged(db, clock):
    """群組裡沒 @ 角色的發言存成 role='other'：收回後原文也要清掉，同頻道別人的訊息不動。"""
    e = await setup(db, clock, values=(0.99,), allowed=(1, 2))
    await _put_group(e, 333, 1, "other", "我其實欠了一屁股債")
    await _put_group(e, 334, 2, "other", "小華自己的話")
    await _put_group(e, 335, 1, "user", "@小雨 在嗎")
    await e.ctx.db.execute("INSERT INTO kv VALUES(?,?)", ("overlook:c1:ch:500", json.dumps(
        [{"id": 333, "uid": 1, "text": "我其實欠了一屁股債", "ts": clock.t},
         {"id": 334, "uid": 2, "text": "小華自己的話", "ts": clock.t}], ensure_ascii=False)))
    assert await e.pipe.handle_deleted(e.char, 500, 333, e.sender) == "guild"
    rows = {r["discord_msg_id"]: r for r in await db.fetchall("SELECT * FROM messages")}
    assert rows[333]["content"] == "[已刪除]" and rows[333]["deleted_at"] and rows[333]["extracted"] == 1
    assert rows[334]["content"] == "小華自己的話" and rows[334]["deleted_at"] is None
    assert rows[335]["content"] == "@小雨 在嗎" and rows[335]["deleted_at"] is None
    ov = json.loads((await db.fetchone("SELECT value FROM kv WHERE key='overlook:c1:ch:500'"))["value"])
    assert [i["id"] for i in ov] == [334]                 # 漏看清單裡的原文也拿掉，別人的留著
    assert await e.pipe.handle_deleted(e.char, 500, 333, e.sender) == "dup"


async def test_group_delete_limited_to_author(db, clock):
    """同一個 discord_msg_id 若出現別人名下的列（不該發生，但不能被連帶清掉）：只清作者本人的。"""
    e = await setup(db, clock, values=(0.99,), allowed=(1, 2))
    await _put_group(e, 444, 2, "other", "別人的列")
    await _put_group(e, 444, 1, "other", "他的列")
    await e.pipe.handle_deleted(e.char, 500, 444, e.sender)
    rows = {r["author_id"]: r["content"] for r in await db.fetchall("SELECT * FROM messages WHERE discord_msg_id=444")}
    assert rows == {1: "[已刪除]", 2: "別人的列"}


async def test_next_prompt_warns_not_to_quote_deleted(db, clock):
    e = await setup(db, clock, values=(0.99,))
    await put_user_msg(e, text="其實我暗戀你很久了")
    await e.pipe.handle_deleted(e.char, 500, 111, e.sender)
    e.llm.appraisals.append(appraisal_json())
    e.llm.replies.append("嗯")
    e.ctx.clock.t += 20
    await e.pipe.respond(e.char, [dm_msg(2, "在嗎", created=clock.t)], FakeSender())
    sp = next(c for c in e.llm.calls if c["purpose"] == "chat")["messages"][0]["content"]
    assert "收回了一則訊息" in sp and "不要猜或引述" in sp


# ------------------------------------------------------------------ 改字
def test_edit_meaningful_heuristic():
    assert not edit_is_meaningful("我明天去台北", "我明天去台北")
    assert not edit_is_meaningful("我明天去台北", "我明天去台北。")          # 標點
    assert not edit_is_meaningful("我今天很高心", "我今天很高興")            # 錯字
    assert not edit_is_meaningful("好喔", "好喔！")
    assert edit_is_meaningful("我明天去台北", "我明天不去台北了")
    assert edit_is_meaningful("你好", "你好，我想跟你說一件很重要的事")
    assert edit_is_meaningful("晚上吃火鍋", "算了我不想吃")


async def test_edit_minor_updates_in_place_without_hint(db, clock):
    e = await setup(db, clock)
    await put_user_msg(e, text="我今天很高心")
    r = await e.pipe.handle_edited(e.char, 500, 111, "我今天很高興", e.sender)
    assert r == "edited_minor"
    assert (await db.fetchone("SELECT content FROM messages"))["content"] == "我今天很高興"
    assert await db.fetchone("SELECT 1 AS x FROM kv WHERE key LIKE 'edithint:%'") is None
    assert e.sender.sent == []
    assert await e.pipe.handle_edited(e.char, 500, 111, "我今天很高興", e.sender) == "same"


async def test_edit_meaningful_before_reply_hints_next_prompt(db, clock):
    e = await setup(db, clock)
    await put_user_msg(e, text="我明天去台北")
    r = await e.pipe.handle_edited(e.char, 500, 111, "我明天不去台北了，臨時有事", e.sender)
    assert r == "edited_meaningful" and e.sender.sent == []          # 還沒回覆：不會「你改字了」
    assert (await db.fetchone("SELECT content FROM messages"))["content"] == "我明天不去台北了，臨時有事"
    e.llm.appraisals.append(appraisal_json())
    e.llm.replies.append("欸怎麼了")
    clock.t += 30
    await e.pipe.respond(e.char, [dm_msg(2, "你在嗎", created=clock.t)], FakeSender())
    sp = next(c for c in e.llm.calls if c["purpose"] == "chat")["messages"][0]["content"]
    assert "對方剛改了上一句為「我明天不去台北了，臨時有事」" in sp
    # 提示只用一次
    e.llm.appraisals.append(appraisal_json())
    e.llm.replies.append("好")
    await e.pipe.respond(e.char, [dm_msg(3, "喔", created=clock.t)], FakeSender())
    sp2 = [c for c in e.llm.calls if c["purpose"] == "chat"][-1]["messages"][0]["content"]
    assert "對方剛改了上一句為" not in sp2


async def test_edit_after_reply_sometimes_teases(db, clock):
    e = await setup(db, clock)
    await put_user_msg(e, text="我明天去台北")
    await put_reply(e)
    r = await e.pipe.handle_edited(e.char, 500, 111, "我明天不去台北了，臨時有事", e.sender)
    assert r == "edited_noticed" and e.sender.sent == ["你改字了喔"]
    # 閘門沒過：不吭聲
    e2 = await setup(db, clock, values=(0.99,))
    await put_user_msg(e2, mid=222, text="我明天去台北")
    await put_reply(e2)
    r = await e2.pipe.handle_edited(e2.char, 500, 222, "我明天不去台北了，臨時有事", e2.sender)
    assert r == "edited_meaningful" and e2.sender.sent == []


async def test_edit_after_five_minutes_is_not_a_big_deal(db, clock):
    e = await setup(db, clock)
    await put_user_msg(e, text="我明天去台北", age=6 * 60)
    await put_reply(e)
    r = await e.pipe.handle_edited(e.char, 500, 111, "我明天不去台北了，臨時有事", e.sender)
    assert r == "edited_minor" and e.sender.sent == []
    assert (await db.fetchone("SELECT content FROM messages WHERE role='user'"))["content"].startswith("我明天不去")


async def test_edit_of_pending_message_is_applied_to_batch(db, clock):
    e = await setup(db, clock)
    # 訊息還沒被記錄（debounce 中）：先收到改字事件
    assert await e.pipe.handle_edited(e.char, 500, 55, "改過的版本", None) == "pending_stored"
    e.llm.appraisals.append(appraisal_json())
    e.llm.replies.append("好")
    m = dm_msg(55, "舊版本", created=clock.t)
    await e.pipe.respond(e.char, [m], FakeSender())
    assert m.content == "改過的版本"
    chat = next(c for c in e.llm.calls if c["purpose"] == "chat")["messages"]
    assert chat[-1]["content"] == "改過的版本"
    assert (await db.fetchone("SELECT content FROM messages WHERE discord_msg_id=55"))["content"] == "改過的版本"


async def test_edit_of_deleted_or_foreign_message_ignored(db, clock):
    e = await setup(db, clock, values=(0.99,))
    await put_user_msg(e, mid=1)
    await e.pipe.handle_deleted(e.char, 500, 1, e.sender)
    assert await e.pipe.handle_edited(e.char, 500, 1, "新的", e.sender) == "deleted"
    await put_user_msg(e, mid=2, uid=2)
    assert await e.pipe.handle_edited(e.char, 500, 2, "新的內容很不一樣啊", e.sender) == "ignored"


# ------------------------------------------------------------------ discord 事件層（假物件）
async def make_bot(e):
    from companion.bot import CharacterBot
    bot = CharacterBot(e.ctx, e.char, debouncer=NS(submit=None), register_commands=False)
    bot._connection.user = NS(id=999)
    bot._make_notice_sender = lambda channel_id, user_id: e.sender
    return bot


def fake_msg(mid, content="x", *, uid=1, bot=False, channel=500):
    return NS(id=mid, author=NS(id=uid, bot=bot), channel=NS(id=channel), content=content)


async def test_bot_delete_events_dedupe_cached_and_raw(db, clock):
    e = await setup(db, clock)
    await put_user_msg(e)
    bot = await make_bot(e)
    await bot.on_message_delete(fake_msg(111))
    await bot.on_raw_message_delete(NS(message_id=111, channel_id=500))       # 同一事件的 raw 版本
    assert e.sender.sent == ["欸你剛剛收回了什麼"]
    # 只有 raw（沒快取）也能運作
    await put_user_msg(e, mid=222, age=5.0)
    clock.t += 31 * 60
    await put_user_msg(e, mid=223, age=5.0)
    e.ctx.rng.values = [0.0, 0.5]
    await bot.on_raw_message_delete(NS(message_id=223, channel_id=500))
    assert len(e.sender.sent) == 2
    # 機器人自己的訊息不處理
    await bot.on_message_delete(fake_msg(5, bot=True))


async def test_bot_edit_events_cached_and_raw(db, clock):
    e = await setup(db, clock)
    await put_user_msg(e, text="我明天去台北")
    await put_reply(e)
    bot = await make_bot(e)
    await bot.on_message_edit(fake_msg(111, "我明天去台北"), fake_msg(111, "我明天不去台北了，臨時有事"))
    await bot.on_raw_message_edit(NS(message_id=111, channel_id=500,
                                     data={"content": "我明天不去台北了，臨時有事", "author": {"bot": False}}))
    assert e.sender.sent == ["你改字了喔"]
    # raw 事件沒有 content（只是 embed 更新）→ 略過
    await bot.on_raw_message_edit(NS(message_id=111, channel_id=500, data={"embeds": []}))
    # 內容沒變 → 略過
    await bot.on_message_edit(fake_msg(111, "a"), fake_msg(111, "a"))
    assert len(e.sender.sent) == 1


async def test_bot_paused_ignores_events(db, clock):
    e = await setup(db, clock)
    await put_user_msg(e)
    e.ctx.paused = True
    bot = await make_bot(e)
    assert await bot.handle_human_event("delete", 500, 111) == "paused"
    assert (await db.fetchone("SELECT deleted_at FROM messages"))["deleted_at"] is None
