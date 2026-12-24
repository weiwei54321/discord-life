"""群組裡像個人：角色互相看得見、認得出群友名字、潛水按表情、多人同時叫時合併回覆。"""
from __future__ import annotations

import asyncio
import random
import sqlite3
from types import SimpleNamespace as NS

import pytest

from companion.types import Activity, ChatResult, Msg, Obj
from test_pipeline_flow import CHAR, FakeSender, LowRng, decisions, env, msg  # noqa: F401  (共用 fixture)
from test_discord_layer import logged  # noqa: F401  (共用 fixture)

PEER_ID = 777          # 別的角色（阿青）的 bot 帳號
PEER = Obj({"id": "ahqing", "name": "阿青"})


class SeqRng(random.Random):
    """random() 先照順序吐指定的值，用完再交給真的亂數。"""

    def __init__(self, seq, seed=1):
        super().__init__(seed)
        self.seq = list(seq)

    def random(self):
        return self.seq.pop(0) if self.seq else super().random()

    def choice(self, seq):          # 覆寫 random() 的子類別 choice 也會吃 random()，這裡固定取第一個
        return seq[0]


async def _row(env, role, content, author, name=None, mid=None, ago=60, ch=500):
    await env.db.execute(
        "INSERT INTO messages(character_id, guild_id, channel_id, author_id, role, content, discord_msg_id, "
        "created_at, scope_key, author_name) VALUES('c1', 9, ?, ?, ?, ?, ?, ?, ?, ?)",
        (ch, author, role, content, mid, env.clock.t - ago, f"ch:{ch}", name))


def _with_peer(p):
    p.ctx.bot_ids[PEER_ID] = "ahqing"
    p.ctx.characters["ahqing"] = PEER
    return p


async def _drain(p):
    while p.__dict__.get("_lurk_tasks"):
        await asyncio.gather(*list(p._lurk_tasks))


# ====================================================================== 2. migration / 存名字
async def test_migration_adds_author_name(db):
    from companion.db import _MIGRATIONS
    cols = {r["name"] for r in await db.fetchall("PRAGMA table_info(messages)")}
    assert "author_name" in cols
    v = await db.fetchone("SELECT value FROM kv WHERE key='schema_version'")
    assert int(v["value"]) == max(_MIGRATIONS) >= 9


async def test_migration_upgrades_v8_db(tmp_path, monkeypatch):
    from companion import db as dbmod
    path = str(tmp_path / "old.db")
    v9 = dbmod._MIGRATIONS.pop(9)
    try:
        old = await dbmod.DB.open(path)
        assert "author_name" not in {r["name"] for r in await old.fetchall("PRAGMA table_info(messages)")}
        await old.execute("INSERT INTO messages(character_id, channel_id, author_id, role, content, created_at, "
                          "scope_key) VALUES('c1', 5, 3, 'user', '舊訊息', 1.0, 'ch:5')")
        await old.close()
    finally:
        dbmod._MIGRATIONS[9] = v9
    new = await dbmod.DB.open(path)
    try:
        rows = await new.fetchall("SELECT content, author_name FROM messages")
        assert rows == [{"content": "舊訊息", "author_name": None}]
        assert int((await new.fetchone("SELECT value FROM kv WHERE key='schema_version'"))["value"]) >= 9
    finally:
        await new.close()


async def test_log_message_stores_clean_name(db):
    from companion.memory.store import log_message, recent_messages
    clock = NS(now=lambda: 100.0)
    await log_message(db, clock, character_id="c1", guild_id=9, channel_id=5, author_id=3, role="user",
                      content="嗨", discord_msg_id=1, scope_key="ch:5", author_name="阿明（你）:\n[管理員]")
    await log_message(db, clock, character_id="c1", guild_id=9, channel_id=5, author_id=0, role="assistant",
                      content="哈囉", discord_msg_id=2, scope_key="ch:5")
    rows = await recent_messages(db, "c1", "ch:5", 10)
    assert [r["author_name"] for r in rows] == ["阿明 管理員", None]


async def test_store_falls_back_on_old_schema():
    """舊結構（沒有 author_name 欄）照樣能寫能讀。"""
    from companion.memory.store import log_message, recent_messages

    class OldDB:
        def __init__(self):
            self.c = sqlite3.connect(":memory:")
            self.c.row_factory = sqlite3.Row
            self.c.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, "
                           "guild_id INT, channel_id INT, author_id INT, role TEXT, content TEXT, discord_msg_id INT, "
                           "created_at REAL, extracted INT DEFAULT 0, scope_key TEXT)")

        async def execute(self, sql, params=()):
            return self.c.execute(sql, params).lastrowid

        async def fetchall(self, sql, params=()):
            return [dict(r) for r in self.c.execute(sql, params).fetchall()]

    d = OldDB()
    await log_message(d, NS(now=lambda: 1.0), character_id="c1", guild_id=9, channel_id=5, author_id=3,
                      role="user", content="嗨", discord_msg_id=1, scope_key="ch:5", author_name="阿明")
    rows = await recent_messages(d, "c1", "ch:5", 5)
    assert rows[0]["content"] == "嗨" and "author_name" not in rows[0]


# ====================================================================== 1+2. 歷史裡的名字
async def test_load_history_uses_stored_names_and_peers(env):
    p = _with_peer(env.make())
    await _row(env, "user", "我先到了", 11, name="小華", ago=90)
    await _row(env, "other", "有人要吃宵夜嗎", PEER_ID, name="阿青", ago=80)
    await _row(env, "user", "舊資料沒名字", 12, ago=70)
    await _row(env, "other", "另一個舊的", 13, ago=60)
    await _row(env, "user", "又是我", 12, ago=50)
    await _row(env, "assistant", "我要", None, ago=40)
    hist = await p._load_history(CHAR, "ch:500", [msg(99, "嗨", guild=9, author=1)], "阿明", True)
    names = [(h["name"], h["role"]) for h in hist]
    assert names == [("小華", "user"), ("阿青", "other"), ("群友A", "user"), ("群友B", "other"),
                     ("群友A", "user"), ("小雨", "assistant")]


async def test_peer_without_stored_name_uses_character_name(env):
    p = _with_peer(env.make())
    await _row(env, "other", "安安", PEER_ID)
    hist = await p._load_history(CHAR, "ch:500", [], "阿明", True)
    assert hist[0]["name"] == "阿青" and hist[0]["role"] != "assistant"


async def test_chime_judge_sees_peer_and_stored_names(env):
    p = _with_peer(env.make(rng=LowRng(1)))
    await _row(env, "user", "週末去哪", 11, name="小華", ago=90)
    await _row(env, "other", "去爬山啊", PEER_ID, name="阿青", ago=80)
    env.llm.script = [ChatResult(text="N")]
    await p.maybe_chime_in(CHAR, [msg(3, "好啊", guild=9)], FakeSender())
    judge = [c for c in env.llm.calls if c["purpose"] == "chime_judge"][0]
    lines = judge["messages"][1]["content"].split("\n")
    assert lines[0] == "小華: 週末去哪" and lines[1] == "阿青: 去爬山啊"     # 阿青不是「（你）」
    assert lines[2] == "阿明: 好啊"
    row = await env.db.fetchone("SELECT author_name FROM messages WHERE discord_msg_id=3")
    assert row["author_name"] == "阿明"                                       # 插話候選也存名字


async def test_peer_rows_do_not_disable_tools(env):
    p = _with_peer(env.make())
    hist = [{"role": "other", "author_id": PEER_ID, "content": "x"}]
    assert p._tool_allowed(hist, [msg(1, "算一下", guild=9, author=1)])
    assert not p._tool_allowed([{"role": "other", "author_id": 55, "content": "x"}], [msg(1, "x", guild=9)])


async def test_respond_reloads_history_after_floor(env):
    """排隊等發言權時別的角色剛回了話：輪到自己生成時看得到。"""
    p = _with_peer(env.make())
    env.llm.script = ["我也覺得"]

    class Floor:
        async def take(self):
            await _row(env, "other", "我覺得是貓", PEER_ID, name="阿青", ago=1)

        def release(self):
            pass
    s = FakeSender()
    s.floor = Floor()
    await p.respond(CHAR, [msg(5, "@小雨 @阿青 這是什麼動物", guild=9)], s)
    chat = [c for c in env.llm.calls if c["purpose"] == "chat"][0]
    assert any(m["content"] == "阿青: 我覺得是貓" for m in chat["messages"])


# ====================================================================== 1. 角色之間（pipeline 把關）
async def test_peer_chime_needs_recent_human(env):
    p = _with_peer(env.make(rng=LowRng(1)))
    await _row(env, "other", "好無聊", PEER_ID, name="阿青", mid=50, ago=1)
    peer_msg = Msg(discord_id=50, channel_id=500, guild_id=9, author_id=PEER_ID, author_name="阿青",
                   content="好無聊", created_at=0.0, is_dm=False)
    assert await p.maybe_chime_in(CHAR, [peer_msg], FakeSender()) is False
    assert "peer_chime_skip" in await decisions(env) and env.llm.calls == []
    # 別的角色的話不重複記錄
    assert len(await env.db.fetchall("SELECT 1 FROM messages WHERE discord_msg_id=50")) == 1


async def test_peer_chime_stops_after_two_rounds(env):
    p = _with_peer(env.make(rng=LowRng(1)))
    await _row(env, "user", "你們覺得呢", 1, name="阿明", ago=120)
    await _row(env, "other", "我覺得可以", PEER_ID, name="阿青", ago=100)
    await _row(env, "assistant", "我也是", None, ago=90)
    await _row(env, "other", "對吧", PEER_ID, name="阿青", mid=51, ago=1)
    peer_msg = Msg(discord_id=51, channel_id=500, guild_id=9, author_id=PEER_ID, author_name="阿青",
                   content="對吧", created_at=0.0, is_dm=False)
    assert await p.maybe_chime_in(CHAR, [peer_msg], FakeSender()) is False
    assert env.llm.calls == []
    d = await env.db.fetchall("SELECT detail_json FROM decision_log WHERE decision='peer_chime_skip'")
    assert "max_rounds" in d[0]["detail_json"]


async def test_peer_chime_pass_anchors_to_human(env):
    p = _with_peer(env.make(rng=LowRng(1)))
    await _row(env, "user", "晚餐吃啥", 1, name="阿明", ago=120)
    await _row(env, "other", "吃貓飯", PEER_ID, name="阿青", mid=52, ago=1)
    env.llm.script = [ChatResult(text="Y"), "貓飯是什麼啦"]
    peer_msg = Msg(discord_id=52, channel_id=500, guild_id=9, author_id=PEER_ID, author_name="阿青",
                   content="吃貓飯", created_at=0.0, is_dm=False)
    s = FakeSender()
    assert await p.maybe_chime_in(CHAR, [peer_msg], s) is True
    assert [t for t, _ in s.sent] == ["貓飯是什麼啦"]
    chat = [c for c in env.llm.calls if c["purpose"] == "chat"][0]
    assert chat["messages"][-1]["content"] == "阿青: 吃貓飯"          # 模型看得到是阿青說的
    assert PEER_ID not in env.rel.rels                                # 角色帳號不建關係
    assert s.sent[0][1] == 52 or s.sent[0][1] is None


async def test_chime_hourly_cap_per_channel(env):
    p = env.make(rng=LowRng(1))
    p.cfg = p.ctx.cfg = Obj({**CHAR_CFG(), "behavior": {**CHAR_CFG()["behavior"], "chime_in_max_per_hour": 1,
                                                          "chime_in_cooldown_min": 0}})
    env.llm.script = [ChatResult(text="Y"), "我家貓也是"]
    assert await p.maybe_chime_in(CHAR, [msg(3, "貓好可愛", guild=9)], FakeSender()) is True
    n = len(env.llm.calls)
    assert await p.maybe_chime_in(CHAR, [msg(4, "貓真的很可愛", guild=9)], FakeSender()) is False
    assert len(env.llm.calls) == n and "chime_capped" in await decisions(env)
    env.clock.t += 3700                                                # 一小時後恢復
    env.llm.script = [ChatResult(text="N")]
    await p.maybe_chime_in(CHAR, [msg(5, "貓", guild=9)], FakeSender())
    assert len(env.llm.calls) == n + 1


def CHAR_CFG():
    from test_pipeline_flow import CFG
    return CFG.raw()


# ====================================================================== 3. 潛水按表情
async def test_lurk_react_scheduled_in_background(env):
    p = env.make(rng=SeqRng([0.99, 0.01]))               # 插話第一關沒過、按表情那一擲過了
    s = FakeSender()
    t0 = env.clock.t
    assert await p.maybe_chime_in(CHAR, [msg(3, "哈哈哈笑死", guild=9)], s) is False
    assert s.reacts == []                                 # 不是當下按，排在背景
    assert "lurk_react_scheduled" in await decisions(env)
    await _drain(p)
    assert len(s.reacts) == 1 and s.reacts[0][0] == 3 and s.reacts[0][1] in ("😂", "🤣")
    assert env.clock.t - t0 >= 4                          # 隔了一段時間才按


async def test_lurk_react_needs_hook_and_probability(env):
    p = env.make(rng=SeqRng([0.99, 0.01]))
    s = FakeSender()
    await p.maybe_chime_in(CHAR, [msg(3, "今天天氣普通", guild=9)], s)   # 沒梗沒情緒沒興趣
    await _drain(p)
    p2 = env.make(rng=SeqRng([0.99, 0.5]))
    await p2.maybe_chime_in(CHAR, [msg(4, "哈哈哈", guild=9)], s)       # 機率沒中
    await _drain(p2)
    assert s.reacts == []


async def test_lurk_react_interest_and_crisis(env):
    p = env.make(rng=SeqRng([0.99, 0.01]))
    s = FakeSender()
    await p.maybe_chime_in(CHAR, [msg(3, "我家貓今天去打針", guild=9)], s)
    await _drain(p)
    assert s.reacts and s.reacts[0][1] in ("👀", "👍")
    p2 = env.make(rng=SeqRng([0.99, 0.01]))
    s2 = FakeSender()
    await p2.maybe_chime_in(CHAR, [msg(4, "哈哈 我不想活了", guild=9)], s2)
    await _drain(p2)
    assert s2.reacts == []                                # 危機訊息絕對不按表情


async def test_lurk_react_respects_sleep_and_busy(env):
    s = FakeSender()
    p = env.make(rng=SeqRng([0.99, 0.01]))
    # 等的中途睡著：不按
    assert await p.maybe_chime_in(CHAR, [msg(3, "哈哈哈", guild=9)], s) is False
    env.sched.act = Activity("sleep", 0.0, 0, "idle", label="在睡覺")
    await _drain(p)
    assert s.reacts == [] and "lurk_react_skipped" in await decisions(env)
    # 忙碌：延後比較久
    env.sched.act = Activity("work", 0.1, 0, "dnd", label="在上班")
    p2 = env.make(rng=SeqRng([0.99, 0.01]))
    t0 = env.clock.t
    await p2.maybe_chime_in(CHAR, [msg(4, "笑死", guild=9)], s)
    await _drain(p2)
    assert s.reacts and env.clock.t - t0 > 60


async def test_lurk_react_hourly_cap(env):
    p = env.make(rng=SeqRng([0.99, 0.01] * 5))
    p.cfg = p.ctx.cfg = Obj({**CHAR_CFG(), "behavior": {**CHAR_CFG()["behavior"], "lurk_react_max_per_hour": 2}})
    s = FakeSender()
    for i in range(4):
        await p.maybe_chime_in(CHAR, [msg(10 + i, "哈哈哈", guild=9)], s)
    await _drain(p)
    assert len(s.reacts) == 2 and "lurk_react_capped" in await decisions(env)


# ====================================================================== bot 層
def _bot(**kw):
    from test_discord_layer import make_bot, make_ctx
    ctx = make_ctx(**kw)
    ctx.bot_ids = {PEER_ID: "ahqing", 4242: "xiaoyu"}
    ctx.characters = {"ahqing": PEER}
    return ctx, make_bot(ctx)


def _peer_message(content="小雨你覺得呢", mid=60, author=PEER_ID, bot=True):
    return NS(id=mid, author=NS(id=author, bot=bot, display_name="阿青bot"), content=content,
              channel=NS(id=100), guild=NS(id=9), mentions=[], reference=None, attachments=[])


async def test_peer_message_logged_not_triggering(logged):
    ctx, bot = _bot(users=[5], guilds=[9])
    await bot.on_message(_peer_message())
    assert logged and logged[-1]["role"] == "other" and logged[-1]["author_name"] == "阿青"
    assert logged[-1]["author_id"] == PEER_ID
    assert not bot.debouncer.items and not ctx.pipeline.calls       # 叫到名字也不觸發回覆
    # 別的機器人、自己的訊息：不記
    n = len(logged)
    await bot.on_message(_peer_message(author=31337))
    await bot.on_message(_peer_message(author=4242))
    assert len(logged) == n


async def test_peer_message_chime_candidate(logged):
    ctx, bot = _bot(users=[5], guilds=[9])
    await ctx.db.execute("INSERT INTO channel_config VALUES(9,100,1)")
    assert await bot.handle_peer_message(_peer_message("第一句", 61)) == "peer_candidate"
    assert await bot.handle_peer_message(_peer_message("第二句", 62)) == "peer_logged"   # 連發的氣泡併在一起
    await asyncio.gather(*list(bot._tasks))
    assert not bot.debouncer.items
    kind, batch, _ = ctx.pipeline.calls[0]
    assert kind == "chime" and [m.content for m in batch] == ["第一句", "第二句"]
    assert not any(m.mentioned for m in batch) and batch[0].author_name == "阿青"


async def test_shared_floor_lock_across_characters(logged):
    from test_discord_layer import CHAR as XIAOYU
    from companion.bot import CharacterBot
    ctx, bot = _bot(users=[5], guilds=[9])
    other = CharacterBot(ctx, Obj({"id": "ahqing", "name": "阿青"}), debouncer=bot.debouncer)
    assert bot._floor_lock(100) is other._floor_lock(100)
    assert bot._locks[(XIAOYU.id, 100, "channel")] is bot._floor_lock(100)
    assert bot._floor_lock(100) is not bot._floor_lock(101)


# ====================================================================== 4. 多人同時 @ 合併
class _YieldClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def now(self):
        return self.t

    async def sleep(self, s):
        self.slept.append(s)
        await asyncio.sleep(0.02)

    def local(self, tz):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(self.t, ZoneInfo(tz))


def _gm(uid, name, mid, text="@小雨 在嗎", t=1000.0):
    return Msg(discord_id=mid, channel_id=100, guild_id=9, author_id=uid, author_name=name, content=text,
               created_at=t, is_dm=False, mentioned=True)


async def test_mentions_within_window_merged(logged):
    ctx, bot = _bot(users=[5, 6], guilds=[9])
    ctx.clock = _YieldClock()
    bot.get_channel = lambda _id: None
    a, b = _gm(5, "甲", 1, t=998.0), _gm(6, "乙", 2, t=999.0)
    bot._note_mention(a)            # handle_message 會記下：兩個人都 @ 了、批次還在 debounce
    bot._note_mention(b)
    await asyncio.gather(bot._on_batch([a]), bot._on_batch([b]))
    assert len(ctx.pipeline.calls) == 1
    kind, batch, sender = ctx.pipeline.calls[0]
    assert kind == "respond" and {m.author_id for m in batch} == {5, 6}
    assert batch[-1].author_id == sender.user_id                     # 帶頭的人放最後
    assert ctx.clock.slept and ctx.clock.slept[0] <= 8


async def test_mentions_outside_window_not_merged(logged):
    ctx, bot = _bot(users=[5, 6], guilds=[9])
    ctx.clock = _YieldClock()
    bot.get_channel = lambda _id: None
    a, b = _gm(5, "甲", 1, t=980.0), _gm(6, "乙", 2, t=999.0)
    bot._note_mention(a)
    bot._note_mention(b)
    await asyncio.gather(bot._on_batch([a]), bot._on_batch([b]))
    assert len(ctx.pipeline.calls) == 2


async def test_crisis_mention_not_merged(logged):
    ctx, bot = _bot(users=[5, 6], guilds=[9])
    ctx.clock = _YieldClock()
    bot.get_channel = lambda _id: None
    await asyncio.gather(bot._on_batch([_gm(5, "甲", 1, t=999.0)]),
                         bot._on_batch([_gm(6, "乙", 2, "@小雨 我真的不想活了", t=999.5)]))
    assert len(ctx.pipeline.calls) == 2
    crisis = [b for _, b, _ in ctx.pipeline.calls if any("不想活" in m.content for m in b)][0]
    assert [m.author_id for m in crisis] == [6]


def test_batch_text_labels_each_speaker():
    from companion.pipeline import Pipeline
    t = Pipeline._batch_text([_gm(5, "甲", 1, "小雨 你吃了嗎"), _gm(6, "乙", 2, "小雨 明天放假嗎")], True)
    lines = t.split("\n")
    assert "甲、乙" in lines[0] and "分別回應" in lines[0]
    assert lines[1] == "甲: 小雨 你吃了嗎" and lines[2] == "乙: 小雨 明天放假嗎"
    assert "\n" not in Pipeline._batch_text([_gm(5, "甲", 1, "嗨")], True)
