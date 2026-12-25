"""白名單每日對話額度（access.allow_users 的「ID: 數量」）與 /allow user list 統計。"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from companion.access import Access, parse_allow_users
from tests.test_discord_layer import FakeResp, cmd, inter, logged, make_bot, make_ctx, make_message  # noqa: F401

pytestmark = pytest.mark.asyncio
OWNER = 1
DAY = 86400.0


@pytest.mark.filterwarnings("ignore")
def test_parse_allow_users_forms():
    assert parse_allow_users([11, "12"]) == [(11, None), (12, None)]
    assert parse_allow_users({11: 50, "12": 0, 13: None}) == [(11, 50), (12, 0), (13, 0)]
    assert parse_allow_users([{"id": 11, "quota": 5}, {"id": 12}, {13: 7}, 14]) == [
        (11, 5), (12, None), (13, 7), (14, None)]
    assert parse_allow_users(None) == [] and parse_allow_users([]) == []
    assert parse_allow_users(["abc", 15]) == [(15, None)]


async def mk_access(cfg, db, clock, users=None, default=0, **acc):
    a_cfg = cfg.raw()["access"]
    a_cfg["allow_users"] = users if users is not None else []
    a_cfg["default_daily_quota"] = default
    a_cfg.update(acc)
    a = Access(cfg, db, owner_id=OWNER, clock=clock)
    await a.load()
    return a


async def test_config_mapping_seeds_quota_once(cfg, db, clock):
    a = await mk_access(cfg, db, clock, users={11: 3, 12: 0}, default=10)
    assert a.list_users() == [11, 12]
    assert a.quota_for(11) == 3 and a.quota_for(12) == 0       # 0 = 不限
    assert a.quota_for(OWNER) == 0                             # owner 永遠不限
    assert a.quota_for(99) == 10                               # 身分組放行的人：預設額度
    # owner 用指令改過之後，config 不會蓋回去
    assert await a.set_quota(11, 50)
    a2 = await mk_access(cfg, db, clock, users={11: 3, 12: 0}, default=10)
    assert a2.quota_for(11) == 50
    # 列表形式（沒寫額度）的新 id → 跟預設；-1/None 改回預設
    a3 = await mk_access(cfg, db, clock, users=[13], default=10)
    assert a3.quota_for(13) == 10 and a3.quota_setting(13) is None
    assert await a3.set_quota(11, None) and a3.quota_for(11) == 10
    assert not await a3.set_quota(77, 5)                       # 不在使用者白名單


async def test_consume_counts_and_resets_at_local_midnight(cfg, db, clock):
    cfg.raw()["behavior"]["timezone"] = "Asia/Taipei"
    a = await mk_access(cfg, db, clock, users={11: 2})
    assert await a.consume(11, 1001, "xiaoyu") == "ok"
    assert await a.consume(11, 1001, "ahqing") == "ok"         # 同一則訊息叫到兩個角色只算一次
    assert await a.used_today(11) == 1
    assert await a.consume(11, 1002, "xiaoyu") == "ok"
    assert await a.over_quota(11) and await a.remaining_today(11) == 0
    assert await a.consume(11, 1003, "xiaoyu") == "over_notice"
    assert await a.consume(11, 1004, "xiaoyu") == "over"        # 同一天同角色只提示一次
    assert await a.consume(11, 1005, "ahqing") == "over_notice"
    assert await a.used_today(11) == 2
    # 重開機（新的 Access）也記得今天的數字
    b = Access(cfg, db, owner_id=OWNER, clock=clock)
    await b.load()
    assert await b.used_today(11) == 2 and await b.consume(11, 1006, "xiaoyu") == "over"
    # 過了本地午夜就歸零
    clock.advance(DAY)
    assert await b.used_today(11) == 0 and not await b.over_quota(11)
    assert await b.consume(11, 1007, "xiaoyu") == "ok"
    # 不限的人照樣計數（給統計用），但永遠不會超額
    for i in range(5):
        assert await b.consume(OWNER, 2000 + i, "xiaoyu") == "ok"
    assert await b.used_today(OWNER) == 5 and not await b.over_quota(OWNER)


async def test_user_stats_from_messages(cfg, db, clock):
    from companion.memory.store import log_message
    a = await mk_access(cfg, db, clock, users={11: 5, 12: None})
    for cid, n in (("xiaoyu", 3), ("ahqing", 1)):
        for i in range(n):
            await log_message(db, clock, character_id=cid, guild_id=None, channel_id=5, author_id=11, role="user",
                              content="hi", discord_msg_id=i, scope_key="dm:11")
    await log_message(db, clock, character_id="xiaoyu", guild_id=9, channel_id=5, author_id=12, role="other",
                      content="路過", discord_msg_id=9, scope_key="ch:5")
    await a.consume(11, 1, "xiaoyu")
    st = await a.user_stats([11, 12])
    assert st[11]["per_char"] == {"xiaoyu": 3, "ahqing": 1} and st[11]["today"] == 1
    assert st[11]["quota"] == 5 and st[11]["last_at"] == clock.now()
    assert st[12]["per_char"] == {} and st[12]["last_at"] is None and st[12]["quota"] == 0


# ---------------------------------------------------------------- bot gating
async def quota_bot(db, clock, quota=1, **kw):
    ctx = make_ctx()
    ctx.db = db
    ctx.clock = clock
    ctx.cfg.raw()["access"].update({"allow_users": {5: quota}, "allow_guilds": [9]})
    ctx.access = Access(ctx.cfg, db, owner_id=OWNER)       # 沒給 clock：bot 會補上 ctx.clock
    await ctx.access.load()
    return ctx, make_bot(ctx)


def reactable(msg):
    msg.reactions = []

    async def add_reaction(e):
        msg.reactions.append(e)
    msg.add_reaction = add_reaction
    return msg


async def test_bot_over_quota_dm_silent_with_one_reaction(logged, db, clock):
    ctx, bot = await quota_bot(db, clock, quota=1)
    assert await bot.handle_message(reactable(make_message(5, "hi", mid=1))) == "queued"
    m2 = reactable(make_message(5, "還在嗎", mid=2))
    assert await bot.handle_message(m2) == "over_quota"
    assert m2.reactions == ["💤"]
    m3 = reactable(make_message(5, "喂", mid=3))
    assert await bot.handle_message(m3) == "over_quota"
    assert m3.reactions == []                                   # 只提示一次
    assert len(bot.debouncer.items) == 1                         # 超額的沒有進 pipeline
    assert not logged                                           # DM 不記成 other
    assert ctx.access.clock is clock
    # owner 不受限
    for i in range(3):
        assert await bot.handle_message(make_message(OWNER, "hi", mid=10 + i)) == "queued"


async def test_bot_over_quota_guild_logged_as_context(logged, db, clock):
    ctx, bot = await quota_bot(db, clock, quota=1)
    # 沒叫角色的伺服器訊息不計數
    assert await bot.handle_message(make_message(5, "大家好", guild=9, mid=2)) == "context_only"
    assert await ctx.access.used_today(5) == 0
    assert await bot.handle_message(make_message(5, "小雨你好", guild=9, mid=1)) == "queued"
    assert await ctx.access.used_today(5) == 1
    m = reactable(make_message(5, "小雨再聊一下", guild=9, mid=3))
    assert await bot.handle_message(m) == "over_quota" and m.reactions == ["💤"]
    assert logged[-1]["role"] == "other" and logged[-1]["discord_msg_id"] == 3
    # 插話頻道：超額後連插話機會都沒有
    await db.execute("INSERT INTO channel_config(guild_id,channel_id,chime_in_allowed) VALUES(9,100,1)")
    assert await bot.handle_message(make_message(5, "隨便聊", guild=9, mid=4)) == "over_quota"
    assert len(bot.debouncer.items) == 1


async def test_bot_reaction_emoji_configurable(logged, db, clock):
    ctx, bot = await quota_bot(db, clock, quota=1)
    ctx.cfg.raw()["access"]["quota_notice_emoji"] = "🌙"
    await bot.handle_message(make_message(5, "hi", mid=1))
    m = reactable(make_message(5, "hi", mid=2))
    await bot.handle_message(m)
    assert m.reactions == ["🌙"]


# ---------------------------------------------------------------- commands
async def test_allow_user_commands_quota_and_list(logged, db, clock):
    ctx, bot = await quota_bot(db, clock, quota=3)
    ctx.characters = {"xiaoyu": NS(get=lambda k, d=None: "小雨" if k == "name" else d)}
    i = inter(OWNER)
    await cmd(bot, "allow", "user", "add").callback(i, NS(id=8), 20)
    assert ctx.access.quota_for(8) == 20 and "20 則/天" in i.response.sent[0][0]
    i = inter(OWNER)
    await cmd(bot, "allow", "user", "quota").callback(i, NS(id=8), 0)
    assert ctx.access.quota_for(8) == 0 and "不限" in i.response.sent[0][0]
    i = inter(OWNER)
    await cmd(bot, "allow", "user", "quota").callback(i, NS(id=777), 5)
    assert "不在使用者白名單" in i.response.sent[0][0]
    i = inter(5)                                                   # 非 owner
    await cmd(bot, "allow", "user", "quota").callback(i, NS(id=8), 5)
    assert "管理員" in i.response.sent[0][0] and ctx.access.quota_for(8) == 0

    await ctx.access.consume(5, 1, "xiaoyu")
    await db.execute("INSERT INTO messages(character_id,channel_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('xiaoyu',1,5,'user','hi',?, 'dm:5')", (clock.now(),))
    i = inter(OWNER)
    await cmd(bot, "allow", "user", "list").callback(i)
    text = i.response.sent[0][0]
    assert "<@5>" in text and "1/3" in text and "小雨 1" in text and f"<t:{int(clock.now())}:R>" in text
    assert "<@8>" in text and "不限" in text


async def test_user_list_truncates(db, clock, cfg):
    from companion.commands import format_user_list
    a = await mk_access(cfg, db, clock, users=list(range(1000, 1100)))
    ctx = NS(access=a, characters={})
    text = await format_user_list(ctx, NS(get_user=lambda u: None), a.list_users())
    assert len(text) <= 1900 and "還有" in text


async def test_quota_command_for_user(logged, db, clock):
    ctx, bot = await quota_bot(db, clock, quota=3)
    await ctx.access.consume(5, 1, "xiaoyu")
    i = inter(5)
    await cmd(bot, "quota").callback(i)
    assert "還剩 **2** 則" in i.response.sent[0][0] and i.response.sent[0][1] is True
    i = inter(OWNER)
    await cmd(bot, "quota").callback(i)
    assert "沒有每日額度限制" in i.response.sent[0][0]
    i = inter(4242)
    await cmd(bot, "quota").callback(i)
    assert "名單" in i.response.sent[0][0]


async def test_crisis_message_bypasses_quota(logged, db, clock):
    """額度用完：一般訊息只拿到 💤，危機的話照樣進 pipeline（專線才送得出去），也不加 💤。"""
    ctx, bot = await quota_bot(db, clock, quota=1)
    assert await bot.handle_message(reactable(make_message(5, "hi", mid=1))) == "queued"
    m2 = reactable(make_message(5, "還在嗎", mid=2))
    assert await bot.handle_message(m2) == "over_quota"
    m3 = reactable(make_message(5, "我真的不想活了", mid=3))
    assert await bot.handle_message(m3) == "queued" and m3.reactions == []
    m4 = reactable(make_message(5, "遺言寫好了", mid=4))
    assert await bot.handle_message(m4) == "queued"
    m5 = reactable(make_message(5, "喂", mid=5))
    assert await bot.handle_message(m5) == "over_quota"          # 一般訊息還是照額度
