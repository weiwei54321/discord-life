"""交叉審查修正：頻道發言權不鎖等待、危機搶先、專線冷卻分人、專線待補發、危機不 debounce、
幽靈輸入與延後按表情、主動私訊並行上限、/admin reload 重新套用行為設定。"""
import asyncio
import heapq
import itertools
import os
import sys
from datetime import datetime
from types import SimpleNamespace as NS
from zoneinfo import ZoneInfo

import pytest

import companion.bot  # noqa: F401
import companion.commands  # noqa: F401
import companion.dev_tools  # noqa: F401  （先載入真的模組，env fixture 之後才換成替身）
from companion.config import load_config
from companion.types import Activity, Appraisal, Msg, Obj
from test_pipeline_flow import CHAR, FakeSender, decisions, env, msg  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------- 虛擬時鐘（可以模擬並行）
class SimClock:
    """sleep 真的讓出控制權；run() 依最早喚醒時間推進虛擬時間。"""

    def __init__(self, t=1_800_000_000.0):
        self.t = t
        self.slept = []
        self._h = []
        self._c = itertools.count()

    def now(self):
        return self.t

    def local(self, tz):
        return datetime.fromtimestamp(self.t, ZoneInfo(tz))

    async def sleep(self, s):
        s = max(0.0, float(s))
        self.slept.append(s)
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._h, (self.t + s, next(self._c), fut))
        await fut

    async def run(self, *coros, limit=3 * 86400):
        tasks = [asyncio.ensure_future(c) for c in coros]
        end = self.t + limit
        while not all(t.done() for t in tasks):
            for _ in range(200):
                await asyncio.sleep(0)
            if all(t.done() for t in tasks):
                break
            if not self._h:
                await asyncio.sleep(0.001)
                continue
            when, _, fut = heapq.heappop(self._h)
            if when > end:
                break
            self.t = max(self.t, when)
            if not fut.done():
                fut.set_result(None)
        for t in tasks:
            if t.done() and t.exception():
                raise t.exception()
        return [t.result() if t.done() else None for t in tasks]


class Chan:
    """記錄送出時間、回覆對象與「正在輸入」時段的假頻道。"""

    def __init__(self, cid, clock):
        self.id, self.clock, self.guild = cid, clock, NS(id=9)
        self.log, self.typing_spans = [], []

    def typing(self):
        chan = self

        class T:
            async def __aenter__(s):
                s.t0 = chan.clock.now()
                return s

            async def __aexit__(s, *a):
                chan.typing_spans.append((s.t0, chan.clock.now()))
        return T()

    async def send(self, text, **kw):
        ref = kw.get("reference")
        self.log.append((self.clock.now(), text, getattr(ref, "message_id", None)))
        return NS(id=len(self.log) + 5000)

    def get_partial_message(self, mid):
        async def add_reaction(e):
            self.log.append((self.clock.now(), "REACT" + e, mid))
        return NS(add_reaction=add_reaction)


def gmsg(uid, mid, text="@小雨 在嗎", ch=100):
    return Msg(discord_id=mid, channel_id=ch, guild_id=9, author_id=uid, author_name=f"u{uid}", content=text,
               created_at=0.0, is_dm=False, mentioned=True)


def _group_bot(env, seed, appraise, *, activity, script):
    from test_discord_layer import make_bot
    env.clock = SimClock()
    env.access.allowed |= {5, 6}
    p = env.make(seed)
    p.cfg = p.ctx.cfg = load_config(os.path.join(ROOT, "config.yaml"))
    env.sched.act = activity
    sys.modules["companion.state.appraisal"].appraise = appraise
    env.llm.script = list(script)
    chan = Chan(100, env.clock)
    ctx = p.ctx
    ctx.pipeline, ctx.paused = p, False
    bot = make_bot(ctx)
    bot.char = CHAR
    bot.get_channel = lambda cid: chan
    return bot, chan


def _bump(bot, uid):
    k = bot._key(100, uid)
    bot._seq[k] = bot._seq.get(k, 0) + 1


WORK = Activity("work", 0.3, 0, "online", label="在上班")


# ---------------------------------------------------------------------- 1. S3b：上班中，同頻道危機不被普通訊息卡住
@pytest.mark.parametrize("seed", range(6))
async def test_s3b_crisis_not_blocked_by_channel_wait(env, seed):
    async def appraise(llm, char, **kw):
        if "不想活" in kw["batch_text"]:
            return Appraisal(reply_need="normal", distress_level=0.9)
        return Appraisal(reply_need="normal")
    bot, chan = _group_bot(env, seed, appraise, activity=WORK, script=["好喔\n等我一下"] * 6)
    t0 = env.clock.now()

    async def b_later():
        await env.clock.sleep(5)
        _bump(bot, 6)
        await bot._on_batch([gmsg(6, 2, "@小雨 我真的不想活了")])
    _bump(bot, 5)
    await env.clock.run(bot._on_batch([gmsg(5, 1)]), b_later())
    first_b = next(t for t, x, r in chan.log if r == 2) - t0
    line = next(t for t, x, r in chan.log if "1925" in x) - t0
    first_a = next(t for t, x, r in chan.log if r == 1) - t0
    assert first_b < 60 and line < 60                # 數十秒內，不再排在 A 的上班延遲後面
    assert first_a > line                            # A 還在等它的回覆延遲（上班中），但最後也有回


async def test_channel_lock_free_while_waiting_reply_delay(env):
    """A 在等回覆延遲（上班）時，頻道發言權是空的。"""
    async def appraise(llm, char, **kw):
        return Appraisal(reply_need="normal")
    bot, chan = _group_bot(env, 1, appraise, activity=WORK, script=["好喔"])
    seen = []

    async def probe():
        await env.clock.sleep(30)
        seen.append(bot._locks[("xiaoyu", 100, "channel")].locked())
    _bump(bot, 5)
    await env.clock.run(bot._on_batch([gmsg(5, 1)]), probe())
    assert seen == [False]
    assert any(r == 1 for _, _, r in chan.log)


async def test_same_channel_real_pipeline_typing_not_overlapping(env):
    """真的 pipeline：同頻道兩人同時 @，兩人都收到回覆，打字時段不重疊。"""
    async def appraise(llm, char, **kw):
        return Appraisal(reply_need="normal")
    free = Activity("free", 1.0, 0, "online", label="有空")
    bot, chan = _group_bot(env, 2, appraise, activity=free, script=["好喔 我看看\n等等跟你說", "嗨嗨\n怎麼了"])
    _bump(bot, 5)
    _bump(bot, 6)
    await env.clock.run(bot._on_batch([gmsg(5, 1)]), bot._on_batch([gmsg(6, 2)]))
    assert {r for _, _, r in chan.log if r} == {1, 2}
    spans = sorted(chan.typing_spans)
    assert len(spans) >= 2
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(spans, spans[1:]))


# ---------------------------------------------------------------------- 2. 只按表情的等待不佔頻道
async def test_react_wait_does_not_hold_channel_lock(env):
    async def appraise(llm, char, **kw):
        return Appraisal(reply_need="react", react_emoji="👍")
    bot, chan = _group_bot(env, 3, appraise, activity=WORK, script=[])
    seen = []

    async def probe():
        await env.clock.sleep(15)
        seen.append(bot._locks[("xiaoyu", 100, "channel")].locked())
    _bump(bot, 5)
    await env.clock.run(bot._on_batch([gmsg(5, 1, "@小雨 我到了")]), probe())
    assert seen == [False]
    assert any(x == "REACT👍" for _, x, _ in chan.log)
    assert "react_delayed" in await decisions(env)


# ---------------------------------------------------------------------- 3. 群組專線冷卻分人
async def test_group_crisis_line_cooldown_is_per_user(env):
    p = env.make()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    out = {}
    for uid, mid in ((1, 1), (2, 2), (1, 3)):
        env.llm.script = ["我在 你慢慢說"]
        s = FakeSender()
        await p.respond(CHAR, [msg(mid, "我不想活了", guild=9, author=uid)], s)
        out.setdefault(uid, []).append([t for t, _ in s.sent])
    assert any("1925" in t for t in out[1][0])
    assert any("1925" in t for t in out[2][0])        # 同頻道第二個人也拿得到專線
    assert not any("1925" in t for t in out[1][1])    # 同一個人 30 分鐘內不重複


# ---------------------------------------------------------------------- 4. 專線被打斷 → 下一輪補發
async def test_interrupted_crisis_line_is_owed_next_round(env):
    p = env.make()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    env.llm.script = ["我在\n你先慢慢說"]
    s1 = FakeSender(interrupt_after=1)                # 對方連續傳訊息：送完第一則就被打斷
    await p.respond(CHAR, [msg(1, "我不想活了")], s1)
    assert not any("1925" in t for t, _ in s1.sent)
    assert "crisis_line_owed" in await decisions(env)
    env.appraisal = Appraisal(reply_need="react", react_emoji="👍", distress_level=0.2)   # 下一輪看起來不危機
    env.llm.script = ["嗯嗯 我在"]
    s2 = FakeSender()
    await p.respond(CHAR, [msg(2, "嗯")], s2)
    assert any("1925" in t for t, _ in s2.sent)       # 照樣補上
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.2)
    env.llm.script = ["好喔"]
    s3 = FakeSender()
    await p.respond(CHAR, [msg(3, "好")], s3)
    assert not any("1925" in t for t, _ in s3.sent)   # 補過就不再欠


async def test_owed_line_still_respects_cooldown(env):
    p = env.make()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    env.llm.script = ["我在"]
    await p.respond(CHAR, [msg(1, "我不想活了")], FakeSender())      # 專線已送出
    env.llm.script = ["我在\n你先慢慢說"]
    s = FakeSender(interrupt_after=1)
    await p.respond(CHAR, [msg(2, "還是很想死")], s)                  # 冷卻中：本來就不附，不算欠
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.2)
    env.llm.script = ["嗯"]
    s2 = FakeSender()
    await p.respond(CHAR, [msg(3, "嗯")], s2)
    assert not any("1925" in t for t, _ in s2.sent)


# ---------------------------------------------------------------------- 5. 危機訊息不 debounce
class _NeverClock:
    def now(self):
        return 0.0

    async def sleep(self, s):
        await asyncio.get_running_loop().create_future()   # 永遠不醒：只有立刻 flush 才會送出


async def test_debounce_flushes_crisis_immediately():
    from companion.behavior.debounce import Debouncer
    got = []

    async def cb(batch):
        got.append([m.content for m in batch])
    d = Debouncer(_NeverClock(), 3.0, typing_s=10.0, max_wait_s=30.0)
    await d.submit("k", NS(content="今天好累"), cb)
    d.extend("k")
    for _ in range(5):
        await asyncio.sleep(0)
    assert got == []                                   # 普通訊息：照樣等
    await d.submit("k", NS(content="我真的不想活了"), cb)
    for _ in range(5):
        await asyncio.sleep(0)
    assert got == [["今天好累", "我真的不想活了"]]
    assert not d.pending("k")
    d.extend("k")                                      # 對方還在打字：沒有待處理批次，不會再拖
    assert not d.pending("k")


# ---------------------------------------------------------------------- 6. 要延後按表情時不做幽靈輸入
async def test_no_ghost_typing_before_delayed_react(db, clock):
    from test_hesitate import Rec, _ghost
    from test_hesitate import env as hes_env
    ctx, p = hes_env(db, clock)
    work = Activity(name="work", availability=0.5, until=0, presence="dnd")
    p.force_hesitate("c1", 1, "ghost")
    s = Rec()
    assert not await _ghost(p, s, need="react", act=work)
    assert s.events == []
    assert await _ghost(p, s, need="react")            # 有空、馬上按：照舊可以
    p.force_hesitate("c1", 1, "ghost")
    assert await _ghost(p, Rec(), need="none", act=work)   # 不按表情（none）不受影響


# ---------------------------------------------------------------------- 7. 主動私訊：並行不超發、特殊日子也算總量
async def test_proactive_reserve_is_atomic_across_characters(db, clock):
    from human_helpers import ScriptLLM, make_char, make_ctx, ts
    clock.t = ts(2026, 12, 21, 20)
    ctx = make_ctx(db, clock, ScriptLLM(), arcs=False, special=False)
    p, ch = ctx.pipeline, make_char()
    day_start = ts(2026, 12, 21)

    async def slow_lean(char, uid):
        await asyncio.sleep(0.01)                      # 檢查中途讓出控制權：沒有鎖就會兩個都通過
        return False
    p._is_lean = slow_lean
    for i in range(3):
        await db.execute("INSERT INTO decision_log(ts,character_id,user_id,decision,detail_json) VALUES(?,?,1,?, '{}')",
                         (day_start + 3600 * (i + 1), f"c{i}", "proactive_sent:share_life"))
    res = await asyncio.gather(*(p._proactive_reserve(1, day_start, 4, ch) for _ in range(3)))
    assert sorted(res) == [False, False, True]
    assert p.__dict__["_proactive_inflight"][1] == 1
    p._proactive_unreserve(1)
    assert p.__dict__["_proactive_inflight"][1] == 0


async def test_special_day_proactive_respects_total_cap(db, clock):
    from human_helpers import FakeSender as HSender, ScriptLLM, make_char, make_ctx, ts
    clock.t = ts(2026, 12, 20, 10)
    ctx = make_ctx(db, clock, ScriptLLM(replies=["生日快樂啦"]))
    p, ch = ctx.pipeline, make_char()
    for i in range(4):
        await db.execute("INSERT INTO decision_log(ts,character_id,user_id,decision,detail_json) VALUES(?,?,1,?, '{}')",
                         (clock.t - 3000 + i, f"c{i}", "proactive_sent:share_life"))
    s = HSender()
    await p.proactive(ch, 1, "special_day", s)
    assert s.sent == []
    assert "proactive_skipped" in [r["decision"] for r in await db.fetchall("SELECT decision FROM decision_log")]
    assert p.__dict__.get("_proactive_inflight", {}).get(1, 0) == 0


# ---------------------------------------------------------------------- 8. /admin reload 重新套用行為設定
def test_admin_reload_applies_behavior_and_debouncer(monkeypatch):
    from companion.behavior import debounce as D
    from companion.behavior import typing as T
    from companion.bot import CharacterBot
    from companion.commands import apply_reload
    from test_discord_layer import make_ctx
    monkeypatch.setattr(D, "DEFAULTS", dict(D.DEFAULTS))
    ctx = make_ctx(users=[5])
    ctx.pipeline = NS(cfg=ctx.cfg)
    bot = CharacterBot(ctx, Obj({"id": "xiaoyu", "name": "小雨"}), register_commands=False)
    assert bot.debouncer.window_s == 0.0
    new_cfg = Obj({"behavior": {"debounce_s": 4.0, "debounce_typing_s": 9.0, "debounce_max_wait_s": 12,
                                "typo_enabled": True}})
    new_char = Obj({"id": "xiaoyu", "name": "小雨2"})
    try:
        apply_reload(ctx, bot, new_cfg, {"xiaoyu": new_char})
        assert T.typo_enabled()
        assert bot.debouncer.window_s == 4.0 and bot.debouncer.typing_s == 9.0
        assert bot.debouncer.max_wait_s == 12.0
        assert ctx.cfg is new_cfg and ctx.pipeline.cfg is new_cfg and bot.char is new_char
    finally:
        T.set_typo_enabled(False)
