"""並行問題的回歸測試（審查重現腳本改寫）：
1. 晚回／睡醒再回要拿個人鎖、原子搶佔排程列、只併進 pending 的列
2. 排發言權可以被打斷，危機批次不用陪前一批排完整條佇列
3. 合併等待時同一個人又傳（含危機）不會回兩次
4. 合併 @ 只在真的有第二個人時才等，等待時間隨機
5. 合併批次按作者分開記帳（關係、張力、專線冷卻）
6. 單實例鎖、啟動復原先看是不是已經回過
"""
import asyncio
import dataclasses
import json
import os
import statistics
import sys

import pytest

from companion import runtime
from companion.behavior import decide
from companion.bot import ChannelFloor, CharacterBot, _batch_crisis
from companion.types import Appraisal, Msg, Obj

from test_floor_crisis_fixes import SimClock
from test_late_reply import ORIG, late_t, rows, setup
from test_discord_layer import logged  # noqa: F401  (fixture)
from test_pipeline_flow import CHAR, FakeSender, decisions, env, msg  # noqa: F401  (env 是 fixture)



# ====================================================================== 1. 晚回的鎖與原子搶佔
async def _arm(p, env, monkeypatch, late_sender):
    """即時回覆在 _timing_context（會讓出事件迴圈）時，排程器剛好把晚回撿走跑完。"""
    orig = p._timing_context

    async def hooked(char, uid, *a, **k):
        r = (await rows(env))[0]
        env.clock.t = max(env.clock.t, r["due_at"])
        await p.run_scheduled(CHAR, r, late_sender)
        return await orig(char, uid, *a, **k)
    monkeypatch.setattr(p, "_timing_context", hooked)


async def test_merge_into_running_row_is_not_lost(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=1200.0))
    await p.respond(CHAR, [msg(1, "在嗎")], FakeSender())
    late_s, live_s = FakeSender(), FakeSender()
    env.llm.script = ["剛剛在忙"]
    await _arm(p, env, monkeypatch, late_s)
    await p.respond(CHAR, [msg(2, "明天幾點集合？")], live_s)
    r = await rows(env)
    assert late_s.sent and r[0]["status"] == "done"
    assert [m["discord_id"] for m in json.loads(r[0]["payload_json"])["msgs"]] == [1]   # 沒有併進已完成的列
    owners = [x for x in r[1:] if x["status"] == "pending"
              and 2 in [m["discord_id"] for m in json.loads(x["payload_json"])["msgs"]]]
    assert live_s.sent or owners                                                      # msg 2 有人負責回
    assert "late_reply_race" in await decisions(env)


async def test_takeover_does_not_reply_twice(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=3000.0))
    await p.respond(CHAR, [msg(1, "嗨")], FakeSender())
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.6)
    late_s, live_s = FakeSender(), FakeSender()
    env.llm.script = ["剛剛在忙欸", "我在 怎麼了"]
    await _arm(p, env, monkeypatch, late_s)
    await p.respond(CHAR, [msg(2, "我好難受")], live_s)
    chats = [c for c in env.llm.calls if c["purpose"] == "chat"]
    assert late_s.sent and live_s.sent
    assert "嗨" not in chats[-1]["messages"][-1]["content"]          # 「嗨」只被晚回回了一次
    assert (await rows(env))[0]["status"] == "done"


async def test_claim_is_atomic(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=600.0))
    await p.respond(CHAR, [msg(1, "在嗎")], FakeSender())
    row = (await rows(env))[0]
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.clock.t += 700
    env.llm.script = ["來了"]
    s1, s2 = FakeSender(), FakeSender()
    assert await p.run_scheduled(CHAR, row, s1) == "done"
    assert await p.run_scheduled(CHAR, row, s2) == "taken"            # 拿著舊的 row 再跑一次：搶不到
    assert s1.sent and not s2.sent and len(env.llm.calls) == 1
    assert await p._claim_scheduled(row["id"], "pending", "running") is None


async def test_merge_late_only_into_pending(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=1200.0))
    await p.respond(CHAR, [msg(1, "在嗎")], FakeSender())
    row = (await rows(env))[0]
    await env.db.execute("UPDATE scheduled_actions SET status='running' WHERE id=?", (row["id"],))
    ok = await p._merge_late(CHAR, 1, row, [msg(2, "哈囉")], Appraisal(), late_t())
    assert ok is False
    assert len(json.loads((await rows(env))[0]["payload_json"])["msgs"]) == 1


async def test_scheduled_skips_when_user_lock_busy(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=600.0))
    await p.respond(CHAR, [msg(1, "在嗎")], FakeSender())
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.clock.t += 700
    ctx = p.ctx
    ctx.characters, ctx.pipeline = {"c1": CHAR}, p
    s = FakeSender()
    s.user_lock = asyncio.Lock()
    await s.user_lock.acquire()                      # 即時回覆正在處理這個人
    assert await runtime.process_due_actions(ctx, lambda c, a: s) == 0
    assert (await rows(env))[0]["status"] == "pending" and env.llm.calls == []
    assert "scheduled_busy" in await decisions(env)
    s.user_lock.release()
    env.llm.script = ["來了"]
    assert await runtime.process_due_actions(ctx, lambda c, a: s) == 1
    assert (await rows(env))[0]["status"] == "done" and s.sent
    assert not s.user_lock.locked()


async def test_interrupted_late_reply_requeued_then_merged(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=600.0))
    await p.respond(CHAR, [msg(1, "在嗎")], FakeSender())
    row = (await rows(env))[0]
    env.clock.t += 700
    s = FakeSender(interrupt_after=0)                # 一開始就被對方的新訊息打斷
    assert await p.run_scheduled(CHAR, row, s) == "requeued"
    assert (await rows(env))[0]["status"] == "pending" and not s.sent
    # 新的那批照常併進同一列（不會丟掉舊訊息）
    await p.respond(CHAR, [msg(2, "人呢？？")], FakeSender())
    r = await rows(env)
    assert len(r) == 1 and [m["discord_id"] for m in json.loads(r[0]["payload_json"])["msgs"]] == [1, 2]


async def test_runtime_scheduled_sender_has_key_floor_and_lock(logged):
    from test_discord_layer import make_bot, make_ctx
    ctx = make_ctx(users=[5], guilds=[9])
    bot = make_bot(ctx)
    slot = runtime.BotSlot(Obj({"id": "xiaoyu"}), "tok")
    slot.bot = bot
    slot.ready = lambda: True
    sender_for = runtime._make_sender_for({"xiaoyu": slot}, ctx)
    s = sender_for(bot.char, {"kind": "late_reply", "channel_id": 100, "user_id": 5,
                              "payload_json": json.dumps({"guild_id": 9})})
    key = bot._key(100, 5)
    assert s.interrupt_key == key and s.user_lock is bot._locks[key] and s.floor is not None
    assert s.floor.lock is bot._floor_lock(100)
    dm = sender_for(bot.char, {"kind": "wake_reply", "channel_id": 300, "user_id": 5,
                               "payload_json": json.dumps({"guild_id": None})})
    assert dm.floor is None and dm.user_lock is bot._locks[bot._key(300, 5)]
    rem = sender_for(bot.char, {"channel_id": 100, "user_id": 5, "guild_id": 9})   # 提醒：照舊
    assert rem.interrupt_key is None and rem.user_lock is None
    # 登記後對方再傳訊息會打斷它
    s.register()
    assert bot._senders[key] is s
    bot._senders[key].mark_interrupted()
    assert s.interrupted() and s.floor.aborted
    s.unregister()
    assert key not in bot._senders


# ====================================================================== 2. 共用發言權後危機不被卡住
async def test_floor_take_abortable():
    lock = asyncio.Lock()
    await lock.acquire()
    f = ChannelFloor(lock)
    t = asyncio.ensure_future(f.take())
    await asyncio.sleep(0)
    f.abort()
    assert await t is False and not f.held
    lock.release()
    assert not lock.locked()                         # 放棄的排隊沒有偷拿走鎖
    g = ChannelFloor(lock)
    assert await g.take() is True and lock.locked()
    g.release()
    assert not lock.locked()


class _FloorPipe:
    """模擬 pipeline 的發言權語意：一開始放掉，回覆延遲後拿回再生成；危機不拿。"""

    def __init__(self, clock):
        self.clock, self.log = clock, []

    async def respond(self, char, batch, sender):
        self.log.append((self.clock.now(), char.id, "CALL", batch[-1].content))
        urgent = _batch_crisis(batch)
        if sender.floor:
            sender.floor.release()
        await self.clock.sleep(3)
        if sender.interrupted():
            return
        if not urgent and sender.floor:
            await sender.floor.take()
        if sender.interrupted():
            return
        self.log.append((self.clock.now(), char.id, "START", batch[-1].content))
        await self.clock.sleep(40)

    async def maybe_chime_in(self, *a):
        pass


def _gm(uid, mid, text, t, ch=100):
    return Msg(discord_id=mid, channel_id=ch, guild_id=9, author_id=uid, author_name=str(uid), content=text,
               created_at=t, is_dm=False, mentioned=True)


async def test_crisis_not_stuck_behind_floor_queue(logged):
    from test_discord_layer import make_ctx
    ctx = make_ctx(users=[5, 6, 7, 8], guilds=[9])
    clock = ctx.clock = SimClock()
    ctx.pipeline = _FloorPipe(clock)
    ctx.bot_ids = {}
    bots = {c: CharacterBot(ctx, Obj({"id": c, "name": c}), debouncer=object(), register_commands=False)
            for c in ("xiaoyu", "ahqing", "boyu", "yiheng")}
    for b in bots.values():
        b.get_channel = lambda _i: None
    x = bots["xiaoyu"]
    arrive = {}

    async def scenario():
        ts = [asyncio.ensure_future(bots[c]._on_batch([_gm(u, u, f"@{c} 嗨", clock.now())]))
              for c, u in (("ahqing", 6), ("boyu", 7), ("yiheng", 8))]
        await asyncio.sleep(0)
        ts.append(asyncio.ensure_future(x._on_batch([_gm(5, 50, "@小雨 在嗎", clock.now())])))
        await clock.sleep(5)
        key = x._key(100, 5)                         # handle_message 會做的事
        x._seq[key] = x._seq.get(key, 0) + 1
        x._senders[key].mark_interrupted()
        arrive["t"] = clock.now()
        ts.append(asyncio.ensure_future(x._on_batch([_gm(5, 51, "@小雨 我真的不想活了", clock.now())])))
        await asyncio.gather(*ts)

    await clock.run(scenario())
    log = ctx.pipeline.log
    call = next(t for t, c, k, txt in log if c == "xiaoyu" and k == "CALL" and "不想活" in txt)
    assert call - arrive["t"] <= 2                   # 危機批次 2 秒內拿到個人鎖
    start = next(t for t, c, k, txt in log if c == "xiaoyu" and k == "START" and "不想活" in txt)
    assert start - arrive["t"] <= 5
    assert not any(c == "xiaoyu" and k == "START" and "在嗎" in txt for _, c, k, txt in log)
    assert not ctx._channel_floors[100].locked()


# ====================================================================== 3、4. 合併 @
class _RecPipe:
    def __init__(self, clock):
        self.clock, self.calls = clock, []

    async def respond(self, char, batch, sender):
        self.calls.append((self.clock.now(), [(m.author_id, m.content) for m in batch], sender.user_id))
        await self.clock.sleep(5)

    async def maybe_chime_in(self, *a):
        pass


def _merge_bot():
    from test_discord_layer import make_bot, make_ctx
    ctx = make_ctx(users=[5, 6], guilds=[9])
    clock = ctx.clock = SimClock(1000.0)
    ctx.pipeline = _RecPipe(clock)
    ctx.bot_ids = {}
    bot = make_bot(ctx)
    bot.get_channel = lambda _i: None
    return ctx, clock, bot


async def _feed(clock, bot, events):
    """events: [(相對秒數, uid, mid, 文字)]；每則都像 handle_message 一樣先記下 @，再當成一批送進來。"""
    t0 = clock.now()
    tasks = []
    for at, uid, mid, text in events:
        await clock.sleep(t0 + at - clock.now())
        m = _gm(uid, mid, text, clock.now())
        bot._note_mention(m)
        tasks.append(asyncio.ensure_future(bot._on_batch([m])))
    await asyncio.gather(*tasks)


async def test_single_person_no_merge_wait(logged):
    ctx, clock, bot = _merge_bot()
    await clock.run(_feed(clock, bot, [(0, 5, 1, "@小雨 在嗎")]))
    assert [c[0] for c in ctx.pipeline.calls] == [1000.0]        # 只有一個人：完全不等


async def test_waits_only_for_second_person_with_random_wait(logged):
    ctx, clock, bot = _merge_bot()
    bot._note_mention(_gm(6, 99, "@小雨 欸", 1000.0))            # 乙也 @ 了，還在 debounce（之後沒來）
    await clock.run(_feed(clock, bot, [(0, 5, 1, "@小雨 在嗎")]))
    (t, batch, uid), = ctx.pipeline.calls
    assert 3.0 <= t - 1000.0 <= 8.0 and uid == 5


async def test_second_person_arrival_ends_wait_and_merges(logged):
    ctx, clock, bot = _merge_bot()
    bot._note_mention(_gm(6, 99, "@小雨 欸", 1000.0))
    await clock.run(_feed(clock, bot, [(0, 5, 1, "@小雨 在嗎"), (1, 6, 2, "@小雨 明天放假嗎")]))
    (t, batch, uid), = ctx.pipeline.calls
    assert {a for a, _ in batch} == {5, 6} and batch[-1][0] == uid == 5
    assert t - 1000.0 <= 2.0                                       # 等的人到了就不再等


async def test_same_author_during_wait_merged_not_twice(logged):
    ctx, clock, bot = _merge_bot()
    bot._note_mention(_gm(6, 99, "@小雨 欸", 1000.0))
    await clock.run(_feed(clock, bot, [(0, 5, 1, "@小雨 在嗎"), (1, 5, 2, "@小雨 問你喔 明天要幹嘛"),
                                       (2, 6, 3, "@小雨 我也要問")]))
    assert len(ctx.pipeline.calls) == 1
    _, batch, uid = ctx.pipeline.calls[0]
    assert batch == [(6, "@小雨 我也要問"), (5, "@小雨 在嗎"), (5, "@小雨 問你喔 明天要幹嘛")] and uid == 5


async def test_crisis_during_wait_takes_waiting_batch(logged):
    ctx, clock, bot = _merge_bot()
    bot._note_mention(_gm(6, 99, "@小雨 欸", 1000.0))
    await clock.run(_feed(clock, bot, [(0, 5, 1, "@小雨 在嗎"), (1, 5, 2, "@小雨 我真的不想活了"),
                                       (2, 6, 3, "@小雨 明天放假嗎")]))
    texts = [[x for _, x in b] for _, b, _ in ctx.pipeline.calls]
    crisis = next(b for b in texts if any("不想活" in x for x in b))
    assert crisis == ["@小雨 在嗎", "@小雨 我真的不想活了"]
    assert sum(b.count("@小雨 在嗎") for b in texts) == 1          # 「在嗎」不會在危機之後又回一次
    assert any(b == ["@小雨 明天放假嗎"] for b in texts)           # 乙照常有人回


def test_merge_wait_distribution():
    from test_discord_layer import make_bot, make_ctx
    bot = make_bot(make_ctx())
    xs = [bot._merge_wait() for _ in range(2000)]
    assert 3.0 <= min(xs) and max(xs) <= 8.0
    assert statistics.pstdev(xs) > 0.7                              # 不是固定秒數
    assert 4.0 < statistics.mean(xs) < 6.0
    assert sum(1 for x in xs if x < 4.0) > 100                      # 低段也常出現（沒有硬下限）


# ====================================================================== 5. 合併批次按作者記帳
def _author_appraise(env):
    async def appraise(llm, char, **kw):
        t = kw["batch_text"]
        if "不想活" in t:
            return Appraisal(reply_need="normal", distress_level=0.9)
        if "爛" in t:
            return Appraisal(reply_need="normal", affection_delta=-3.0, directed_hostility=0.6)
        return Appraisal(reply_need="normal")
    sys.modules["companion.state.appraisal"].appraise = appraise


class _Tension:
    enabled = True

    def __init__(self):
        self.calls = []

    async def on_appraisal(self, char, uid, appraisal, text=""):
        from companion.state.quarrel import TensionUpdate
        self.calls.append((uid, appraisal.directed_hostility, text))
        return TensionUpdate()


async def test_merged_batch_books_per_author(env):
    _author_appraise(env)
    p = env.make()
    p.ctx.tension = _Tension()
    seen = []

    async def on_interaction(char, uid, ap, text=""):
        seen.append((uid, ap.affection_delta, text))
    env.rel.on_interaction = on_interaction
    env.llm.script = ["欸 不要這樣啦\n我在啊"]
    batch = [msg(2, "你很爛欸 討厭你", guild=9, author=2), msg(1, "在嗎", guild=9, author=1)]
    await p.respond(CHAR, batch, FakeSender())
    # 每個作者只用自己的話：甲的「在嗎」不會被算成敵意，乙的敵意也不會記到甲身上
    got = {u: (d, t) for u, d, t in seen}
    assert set(got) == {1, 2} and got[1][0] == 0.0 and got[2][0] == -3.0
    assert "在嗎" in got[1][1] and "爛" not in got[1][1] and "爛" in got[2][1] and "在嗎" not in got[2][1]
    ten = {u: (h, t) for u, h, t in p.ctx.tension.calls}
    assert ten[1][0] == 0.0 and "爛" not in ten[1][1] and ten[2][0] == 0.6
    assert sorted(u for u, _ in env.mem.notes) == [1, 2]


async def test_merged_crisis_line_cooldown_on_speaker(env):
    _author_appraise(env)
    p = env.make()
    env.llm.script = ["我在 你慢慢說"]
    s = FakeSender()
    batch = [msg(2, "我真的不想活了", guild=9, author=2), msg(1, "在嗎", guild=9, author=1)]
    await p.respond(CHAR, batch, s)
    assert any("1925" in t for t, _ in s.sent)
    at = p.__dict__.get("_crisis_line_at", {})
    assert p._line_key("c1", "ch:500", 2) in at and p._line_key("c1", "ch:500", 1) not in at


# ====================================================================== 6. 單實例鎖、啟動復原
def test_instance_lock_exclusive(tmp_path):
    db = str(tmp_path / "data" / "x.db")
    f = runtime.acquire_instance_lock(db)
    try:
        with pytest.raises(runtime.InstanceLockError):
            runtime.acquire_instance_lock(db)
    finally:
        runtime.release_instance_lock(f)
    g = runtime.acquire_instance_lock(db)            # 放掉之後可以再拿
    runtime.release_instance_lock(g)


def test_instance_lock_degrades_without_fcntl(tmp_path, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "fcntl", None)  # 像 Windows：沒有 fcntl
    monkeypatch.setitem(sys.modules, "msvcrt", None)  # 連 msvcrt 都沒有：只警告、不鎖
    f = runtime.acquire_instance_lock(str(tmp_path / "x.db"))
    assert f is not None and "不支援檔案鎖" in caplog.text
    runtime.release_instance_lock(f)


async def test_recover_marks_answered_done(env):
    p = env.make()
    m1 = dataclasses.asdict(msg(1, "晚安"))
    m1["created_at"] = 100.0
    m2 = dataclasses.asdict(msg(2, "睡了嗎"))
    m2["created_at"] = 500.0
    for mid, t in ((1, 100.0), (2, 500.0)):
        await env.db.execute("INSERT INTO messages(character_id,guild_id,channel_id,author_id,role,content,"
                             "discord_msg_id,created_at,scope_key) VALUES('c1',NULL,500,1,'user','x',?,?,'dm:1')",
                             (mid, t))
    await env.db.execute("INSERT INTO messages(character_id,guild_id,channel_id,author_id,role,content,"
                         "discord_msg_id,created_at,scope_key) VALUES('c1',NULL,500,0,'assistant','早',9,300,'dm:1')")
    ins = ("INSERT INTO scheduled_actions(character_id,user_id,channel_id,kind,due_at,payload_json,status) "
           "VALUES('c1',1,500,'wake_reply',?,?,?)")
    await env.db.execute(ins, (200.0, json.dumps({"msgs": [m1]}), "running"))     # 300 已經回過
    await env.db.execute(ins, (600.0, json.dumps({"msgs": [m2]}), "running"))     # 還沒回
    await env.db.execute(ins, (0.0, json.dumps({"msgs": [m1]}), "absorbing"))     # 已經併進那次回覆送出
    out = await p.recover_on_start()
    st = [r["status"] for r in await env.db.fetchall("SELECT status FROM scheduled_actions ORDER BY id")]
    assert st == ["done", "pending", "done"] and out["done"] == 2 and out["reset"] == 1


# ====================================================================== （store 的部分由其他代理處理）
async def test_forget_all_clears_owed_lines(tmp_path):
    from types import SimpleNamespace as NS
    from companion.config import load_config
    from companion.db import DB
    from companion.memory.store import MemoryStore
    from companion.pipeline import Pipeline
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db = await DB.open(str(tmp_path / "t.db"))
    try:
        for key in [("xiaoyu", "dm:5", 5), ("xiaoyu", "ch:100", 5)]:
            await db.execute("INSERT INTO kv VALUES(?,?)", (Pipeline._owed_kv_key(key), "1"))
        st = MemoryStore(db, None, NS(now=lambda: 1.0), load_config(os.path.join(root, "config.yaml")))
        await st.forget_all("xiaoyu", 5)
        assert await db.fetchall("SELECT key FROM kv WHERE key LIKE 'crisis_owed:%'") == []
    finally:
        await db.close()
