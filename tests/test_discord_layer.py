import sqlite3
import sys
import types
from types import SimpleNamespace as NS

import pytest

from companion.types import Obj


class FakeDB:
    def __init__(self):
        self.c = sqlite3.connect(":memory:")
        self.c.row_factory = sqlite3.Row
        self.c.executescript("""
        create table user_settings(user_id integer primary key, timezone text, quiet_start text, quiet_end text, proactive_on integer default 1, call_me text);
        create table channel_config(guild_id integer, channel_id integer, chime_in_allowed integer default 0, primary key(guild_id,channel_id));
        create table kv(key text primary key, value text);
        create table tool_log(id integer primary key autoincrement, ts real, character_id text, user_id integer, code text, output text, duration_ms integer);
        create table usage_log(id integer primary key autoincrement, ts real, character_id text, purpose text, model text, prompt_tokens integer, completion_tokens integer, cost real);
        """)

    async def execute(self, sql, params=()):
        cur = self.c.execute(sql, params)
        self.c.commit()
        return cur.lastrowid

    async def fetchone(self, sql, params=()):
        r = self.c.execute(sql, params).fetchone()
        return dict(r) if r else None

    async def fetchall(self, sql, params=()):
        return [dict(r) for r in self.c.execute(sql, params).fetchall()]


class FakeAccess:
    def __init__(self, owner=1, users=(), guilds=()):
        self.owner, self.users, self.guilds = owner, set(users), set(guilds)

    def is_owner(self, u): return u == self.owner
    def user_allowed(self, u, g=None): return u == self.owner or u in self.users
    def guild_allowed(self, g): return g in self.guilds

    def may_trigger(self, u, g):
        return self.user_allowed(u) if g is None else (self.guild_allowed(g) and self.user_allowed(u))

    async def add_user(self, u): self.users.add(u)
    async def remove_user(self, u): self.users.discard(u)
    async def add_guild(self, g): self.guilds.add(g)
    async def remove_guild(self, g): self.guilds.discard(g)
    def list_users(self): return list(self.users)
    def list_guilds(self): return list(self.guilds)


class FakeRel:
    def __init__(self): self.dm = {}
    async def set_dm_channel(self, cid, uid, ch): self.dm[(cid, uid)] = ch


class FakePipeline:
    def __init__(self): self.calls = []
    async def respond(self, char, batch, sender): self.calls.append(("respond", batch, sender))
    async def maybe_chime_in(self, char, batch, sender): self.calls.append(("chime", batch, sender)); return True


class FakeMem:
    def __init__(self): self.forgot = []
    async def forget_all(self, c, u): self.forgot.append(("all", u)); return 3
    async def forget(self, c, u, i): self.forgot.append((i, u)); return True
    async def list_memories(self, c, u, limit=30): return [{"id": 1, "content": "愛喝茶"}]


class FakeClock:
    speed = 1.0
    def now(self): return 1000.0
    async def sleep(self, s): pass
    def local(self, tz):
        import datetime
        return datetime.datetime(2026, 1, 1, 12, 0)


class FakeDeb:
    def __init__(self): self.items = []
    async def submit(self, key, msg, on_batch): self.items.append((key, msg, on_batch))


def make_ctx(**kw):
    cfg = Obj({"access": {"guild_context_include_others": True},
               "behavior": {"debounce_s": 0.0, "quiet_hours_default": ["01:00", "08:00"], "timezone": "Asia/Taipei"},
               "budget": {"daily_budget_usd": 0.5}})
    ctx = NS(cfg=cfg, db=FakeDB(), clock=FakeClock(), access=FakeAccess(**kw), rel=FakeRel(),
             pipeline=FakePipeline(), mem=FakeMem(), characters={}, sched=None, state=None)
    return ctx


CHAR = Obj({"id": "xiaoyu", "name": "小雨", "aliases": ["雨雨"]})
BOT_ID = 4242


@pytest.fixture
def logged(monkeypatch):
    calls = []
    async def log_message(db, clock, **kw):
        calls.append(kw); return 1
    mod = types.ModuleType("companion.memory.store")
    mod.log_message = log_message
    monkeypatch.setitem(sys.modules, "companion.memory.store", mod)
    return calls


def make_bot(ctx):
    from companion.bot import CharacterBot
    bot = CharacterBot(ctx, CHAR, debouncer=FakeDeb())
    bot._connection.user = NS(id=BOT_ID)
    return bot


def make_message(uid, content, *, guild=None, channel=100, mentions=(), reply_to_author=None, mid=1):
    ref = NS(resolved=NS(author=NS(id=reply_to_author))) if reply_to_author else None
    return NS(id=mid, author=NS(id=uid, bot=False, display_name="u"), content=content,
              channel=NS(id=channel), guild=NS(id=guild) if guild else None,
              mentions=[NS(id=i) for i in mentions], reference=ref, attachments=[])


# ---------- mention detection ----------
def test_detect_mentioned_pure():
    from companion.bot import detect_mentioned as d
    base = dict(is_dm=False, content="hi", bot_id=7, mention_ids=[], reply_author_id=None, names=["小雨"])
    assert not d(**base)
    assert d(**{**base, "is_dm": True})
    assert d(**{**base, "mention_ids": [7]})
    assert d(**{**base, "reply_author_id": 7})
    assert not d(**{**base, "reply_author_id": 8})
    assert d(**{**base, "content": "小雨你在嗎"})


@pytest.mark.asyncio
async def test_build_msg_variants():
    bot = make_bot(make_ctx(users=[5], guilds=[9]))
    m = bot.build_msg(make_message(5, f"<@{BOT_ID}> 嗨", guild=9, mentions=[BOT_ID]))
    assert m.mentioned and m.content == "嗨" and not m.is_dm
    assert bot.build_msg(make_message(5, "雨雨～", guild=9)).mentioned
    assert bot.build_msg(make_message(5, "ok", guild=9, reply_to_author=BOT_ID)).mentioned
    assert not bot.build_msg(make_message(5, "ok", guild=9)).mentioned
    assert bot.build_msg(make_message(5, "ok")).is_dm


# ---------- access gating ----------
@pytest.mark.asyncio
async def test_non_allowlisted_logged_as_other(logged):
    ctx = make_ctx(guilds=[9])
    bot = make_bot(ctx)
    r = await bot.handle_message(make_message(77, "路人訊息", guild=9))
    assert r == "logged_other"
    assert logged and logged[0]["role"] == "other" and logged[0]["scope_key"] == "ch:100"
    assert not ctx.pipeline.calls and not bot.debouncer.items


@pytest.mark.asyncio
async def test_role_allowlist_through_bot(logged, db):
    from companion.access import Access
    ctx = make_ctx()
    ctx.cfg.raw()["access"].update({"allow_guilds": [9], "allow_roles": [555]})
    ctx.access = Access(ctx.cfg, db, owner_id=1)
    await ctx.access.load()
    bot = make_bot(ctx)

    def msg(uid, roles, **kw):
        m = make_message(uid, "小雨在嗎", **kw)
        m.author.roles = [NS(id=r) for r in roles]
        return m

    assert await bot.handle_message(msg(77, [1], guild=9)) == "logged_other"      # 沒有身分組
    assert await bot.handle_message(msg(77, [1, 555], guild=9, mid=2)) == "queued"  # 有身分組
    assert await bot.handle_message(msg(77, [555], guild=10, mid=3)) == "logged_other"  # 非白名單伺服器
    assert not ctx.access.may_trigger(77, 10)
    assert await bot.handle_message(msg(77, [], mid=4)) == "ignored"               # DM 不適用
    assert await bot.handle_message(msg(77, [1], guild=9, mid=5)) == "logged_other"  # 身分組被拔


@pytest.mark.asyncio
async def test_non_allowlisted_dm_ignored(logged):
    ctx = make_ctx()
    bot = make_bot(ctx)
    assert await bot.handle_message(make_message(77, "hi")) == "ignored"
    assert not logged and not bot.debouncer.items


@pytest.mark.asyncio
async def test_dm_stores_channel_and_dispatches(logged):
    ctx = make_ctx(users=[5])
    bot = make_bot(ctx)
    assert await bot.handle_message(make_message(5, "hi", channel=555)) == "queued"
    assert ctx.rel.dm[("xiaoyu", 5)] == 555
    key, msg, cb = bot.debouncer.items[0]
    assert key == "xiaoyu:555:5" and msg.mentioned and msg.is_dm
    await cb([msg])
    assert ctx.pipeline.calls[0][0] == "respond"


@pytest.mark.asyncio
async def test_guild_unmentioned_routes(logged):
    ctx = make_ctx(users=[5], guilds=[9])
    bot = make_bot(ctx)
    # 頻道未開放插話 → 只當上下文
    assert await bot.handle_message(make_message(5, "閒聊", guild=9)) == "context_only"
    assert logged[-1]["role"] == "other" and not bot.debouncer.items
    # 開放後 → 走 chime in
    await ctx.db.execute("INSERT INTO channel_config VALUES(9,100,1)")
    assert await bot.handle_message(make_message(5, "閒聊", guild=9)) == "queued"
    _, msg, cb = bot.debouncer.items[0]
    await cb([msg])
    assert ctx.pipeline.calls[0][0] == "chime"
    # 被叫 → respond
    await bot.handle_message(make_message(5, "小雨在嗎", guild=9, mid=2))
    _, msg2, cb2 = bot.debouncer.items[1]
    await cb2([msg2])
    assert ctx.pipeline.calls[1][0] == "respond"


@pytest.mark.asyncio
async def test_paused_ignores(logged):
    ctx = make_ctx(users=[5])
    ctx.paused = True
    bot = make_bot(ctx)
    assert await bot.handle_message(make_message(5, "hi")) == "paused"
    assert not bot.debouncer.items


@pytest.mark.asyncio
async def test_on_message_ignores_bots(logged):
    ctx = make_ctx(users=[5])
    bot = make_bot(ctx)
    m = make_message(5, "hi")
    m.author.bot = True
    await bot.on_message(m)
    assert not bot.debouncer.items


# ---------- sender ----------
class FakeChannel:
    id = 100

    def __init__(self): self.sent = []
    def typing(self):
        outer = self
        class T:
            async def __aenter__(s): outer.sent.append("typing+"); return s
            async def __aexit__(s, *a): outer.sent.append("typing-")
        return T()
    async def send(self, text, **kw):
        self.sent.append((text, kw)); return NS(id=len(self.sent) + 1000)


@pytest.mark.asyncio
async def test_sender_send_typing_and_interrupt(logged):
    import discord
    from companion.bot import DiscordSender
    ctx = make_ctx(users=[5])
    bot = make_bot(ctx)
    ch = FakeChannel()
    s = DiscordSender(bot, channel=ch, user_id=5, interrupt_key=("xiaoyu", 100, 5), clock=ctx.clock)
    await s.show_typing(1.5)
    mid = await s.send("嗨", reply_to=9)
    assert ch.sent[0] == "typing+" and ch.sent[1] == "typing-"
    text, kw = ch.sent[2]
    assert text == "嗨" and mid == 1003
    assert kw["reference"].message_id == 9
    assert kw["allowed_mentions"].everyone is False
    assert not s.interrupted()
    await bot.handle_message(make_message(5, "等等", channel=100))
    assert s.interrupted()
    # 其他使用者不影響
    s2 = DiscordSender(bot, channel=ch, user_id=5, interrupt_key=("xiaoyu", 100, 5), clock=ctx.clock)
    await bot.handle_message(make_message(6, "x", channel=100))
    assert not s2.interrupted()


# ---------- commands ----------
class FakeResp:
    def __init__(self): self.sent = []
    async def send_message(self, text, ephemeral=False, **kw): self.sent.append((text, ephemeral, kw))


def inter(uid, guild=9, channel=100):
    return NS(user=NS(id=uid), guild=NS(id=guild) if guild else None, channel=NS(id=channel), response=FakeResp())


def cmd(bot, *path):
    c = bot.tree.get_command(path[0])
    for p in path[1:]:
        c = c.get_command(p)
    return c


@pytest.mark.asyncio
async def test_owner_commands_gated(logged):
    ctx = make_ctx(users=[5])
    bot = make_bot(ctx)
    i = inter(5)
    await cmd(bot, "admin", "pause").callback(i)
    assert not getattr(ctx, "paused", False)
    assert i.response.sent[0][1] is True and "管理員" in i.response.sent[0][0]
    i = inter(5)
    await cmd(bot, "allow", "user", "add").callback(i, NS(id=8))
    assert 8 not in ctx.access.users
    i = inter(1)
    await cmd(bot, "allow", "user", "add").callback(i, NS(id=8))
    assert 8 in ctx.access.users and i.response.sent[0][1] is True
    await cmd(bot, "allow", "guild", "add").callback(inter(1, guild=77), None)
    assert 77 in ctx.access.guilds
    await cmd(bot, "admin", "pause").callback(inter(1))
    assert ctx.paused is True
    await cmd(bot, "admin", "pause").callback(inter(1))
    assert ctx.paused is False


@pytest.mark.asyncio
async def test_channel_allow_deny_and_debug_cost(logged):
    ctx = make_ctx()
    bot = make_bot(ctx)
    await cmd(bot, "admin", "channel", "allow").callback(inter(1))
    row = await ctx.db.fetchone("select chime_in_allowed from channel_config where guild_id=9 and channel_id=100")
    assert row["chime_in_allowed"] == 1
    await cmd(bot, "admin", "channel", "deny").callback(inter(1))
    row = await ctx.db.fetchone("select chime_in_allowed from channel_config where guild_id=9 and channel_id=100")
    assert row["chime_in_allowed"] == 0
    await ctx.db.execute("insert into usage_log(ts,purpose,cost,prompt_tokens,completion_tokens) values(2000000000,'chat',0.01,1,1)")
    i = inter(1)
    await cmd(bot, "debug", "cost").callback(i)
    assert "chat" in i.response.sent[0][0]
    i = inter(5)
    await cmd(bot, "debug", "cost").callback(i)
    assert "管理員" in i.response.sent[0][0]


@pytest.mark.asyncio
async def test_settings_and_memory(logged):
    ctx = make_ctx(users=[5])
    bot = make_bot(ctx)
    i = inter(5)
    await cmd(bot, "settings").callback(i, proactive=False, quiet_start="23:30", timezone="Asia/Taipei", call_me="阿五")
    row = await ctx.db.fetchone("select * from user_settings where user_id=5")
    assert row["proactive_on"] == 0 and row["quiet_start"] == "23:30" and row["call_me"] == "阿五"
    i = inter(5)
    await cmd(bot, "settings").callback(i, quiet_end="25:99")
    assert "格式" in i.response.sent[0][0]
    i = inter(5)
    await cmd(bot, "memory", "list").callback(i)
    assert "愛喝茶" in i.response.sent[0][0] and i.response.sent[0][1]
    i = inter(5)
    await cmd(bot, "memory", "forget-all").callback(i)
    assert ctx.mem.forgot == []            # 需要按鈕確認
    assert i.response.sent[0][2]["view"] is not None
    # 非白名單者不能用
    i = inter(99)
    await cmd(bot, "memory", "list").callback(i)
    assert "名單" in i.response.sent[0][0]


# ---------- console ----------
@pytest.mark.asyncio
async def test_console_sender(capsys):
    from companion.console import ConsoleSender
    s = ConsoleSender("小雨", FakeClock())
    await s.show_typing(2.0)
    await s.send("嗨")
    out = capsys.readouterr().out
    assert "[小雨] 嗨" in out and "2.0s" in out
    assert not s.interrupted()
