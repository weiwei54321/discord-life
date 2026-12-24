"""稽核修補：關鍵字保底 0.5–0.69、超長氣泡切段、送出失敗、啟動復原、預設專線、年份誤判、夜間整理補做、待補發專線持久化。"""
import asyncio
import json
import random

import pytest

import companion.runtime as runtime
from companion.behavior.postprocess import DISCORD_SAFE_LEN, postprocess, split_overlong
from companion.state.crisis import apply_keyword_floor
from companion.types import Activity, Appraisal, CharacterState, Obj

from test_pipeline_flow import CHAR, FakeSender, decisions, env, msg  # noqa: F401  (env 是 fixture)


def _kv(env):
    env.db.c.execute("CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT)")


async def _drain(p):
    for t in list(p.__dict__.get("_bg_tasks", ())):
        await t


# ---------------------------------------------------------------- 1. 關鍵字命中一律拉到 0.7
@pytest.mark.parametrize("cur", [0.1, 0.5, 0.6, 0.69])
def test_keyword_floor_lifts_mid_distress(cur):
    a = apply_keyword_floor(Appraisal(reply_need="normal", distress_level=cur), "真的撐不下去了")
    assert a.distress_level == pytest.approx(0.7)


def test_keyword_floor_keeps_higher_and_ignores_benign():
    assert apply_keyword_floor(Appraisal(distress_level=0.85), "不想活了").distress_level == 0.85
    assert apply_keyword_floor(Appraisal(distress_level=0.6), "熱死了").distress_level == 0.6


# ---------------------------------------------------------------- 2a. 超長氣泡切段
def test_split_overlong_prefers_punctuation_and_keeps_content():
    txt = "我覺得現在AI發展真的很快，" + "像是各種工具都在更新，大家都在討論要怎麼用。" * 120
    parts = split_overlong([txt, "短的"])
    assert all(len(p) <= DISCORD_SAFE_LEN for p in parts)
    assert parts[-1] == "短的"
    assert "".join(parts[:-1]) == txt
    assert parts[0].endswith("。")
    assert split_overlong(["x" * 4000]) == ["x" * 1900, "x" * 1900, "x" * 200]   # 沒標點才硬切


def test_postprocess_protected_bubble_capped():
    from types import SimpleNamespace as S
    txt = "我覺得現在AI發展真的很快，" + "像是各種工具都在更新，大家都在討論要怎麼用，" * 120
    st = S(mood=0.5, energy=0.5, social=0.5)
    rel = S(familiarity=0.3, affection=0.5, trust=0.5, stage="friend")
    for plan in ("short", "normal", "deep"):
        out = postprocess(txt, plan=plan, char=Obj({}), state=st, rel=rel, rng=random.Random(1), cfg=Obj({}))
        assert out and max(len(x) for x in out) <= DISCORD_SAFE_LEN


async def test_send_bubbles_splits_overlong(env):
    p = env.make()
    s = FakeSender()
    sent = await p._send_bubbles(CHAR, ["機器人" * 1000], s, CharacterState("c1"), scope="dm:1", channel_id=500,
                                 guild_id=None, user_id=1, reply_to=None)
    assert len(s.sent) == 2 and all(len(t) <= DISCORD_SAFE_LEN for t, _ in s.sent)
    assert "".join(sent) == "機器人" * 1000


# ---------------------------------------------------------------- 2b. 送出失敗
class Forbidden(Exception):
    pass


class FailSender(FakeSender):
    def __init__(self, fail_from=0):
        super().__init__()
        self.fail_from, self.calls = fail_from, 0

    async def send(self, text, *, reply_to=None):
        self.calls += 1
        if self.calls > self.fail_from:
            raise Forbidden("Cannot send messages to this user")
        return await super().send(text, reply_to=reply_to)


async def test_send_failure_owes_crisis_line_and_keeps_bookkeeping(env):
    _kv(env)
    p = env.make()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    env.llm.script = ["我在 你慢慢說"]
    s = FailSender(fail_from=1)        # 第一則送得出去，專線那則被擋
    await p.respond(CHAR, [msg(1, "不想活了")], s)     # 不能拋例外
    await _drain(p)
    assert [t for t, _ in s.sent] == ["我在 你慢慢說"]
    assert "send_failed" in await decisions(env)
    key = p._line_key("c1", "dm:1", 1)
    assert key in p._crisis_line_owed
    assert await env.db.fetchone("SELECT 1 FROM kv WHERE key=?", (p._owed_kv_key(key),))
    # 對方之後再傳訊息、送得出去了 → 補上專線並清掉待補發
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.2)
    env.llm.script = ["嗯嗯"]
    s2 = FakeSender()
    await p.respond(CHAR, [msg(2, "嗯")], s2)
    await _drain(p)
    assert any("1925" in t for t, _ in s2.sent)
    assert key not in p._crisis_line_owed
    assert not await env.db.fetchone("SELECT 1 FROM kv WHERE key=?", (p._owed_kv_key(key),))


async def test_send_failure_first_bubble_does_not_raise(env):
    p = env.make()
    env.llm.script = ["哈囉\n在幹嘛"]
    s = FailSender(fail_from=0)
    await p.respond(CHAR, [msg(1, "嗨")], s)
    assert s.sent == [] and "send_failed" in await decisions(env)


# ---------------------------------------------------------------- 3. 啟動復原
async def test_recover_on_start_resets_stuck_actions(env):
    _kv(env)
    p = env.make()
    for st in ("running", "absorbing", "done", "pending"):
        await env.db.execute("INSERT INTO scheduled_actions(character_id,user_id,channel_id,kind,due_at,payload_json,status)"
                             " VALUES('c1',1,500,'wake_reply',0,'{}',?)", (st,))
    out = await p.recover_on_start()
    rows = [r["status"] for r in await env.db.fetchall("SELECT status FROM scheduled_actions ORDER BY id")]
    assert rows == ["pending", "pending", "done", "pending"] and out["reset"] == 2


# ---------------------------------------------------------------- 4. 預設專線
def test_crisis_numbers_default_when_missing(env, caplog):
    p = env.make()
    p.cfg = Obj({"behavior": {}})
    with caplog.at_level("WARNING"):
        nums = p._crisis_numbers()
        p._crisis_numbers()
    assert nums == [("1925", "安心專線"), ("1995", "生命線"), ("1980", "張老師")]
    assert sum("crisis_resources" in r.getMessage() for r in caplog.records) == 1   # 只記一次
    line = p._crisis_line_bubble()
    assert "1925 安心專線" in line and "1995 生命線" in line


# ---------------------------------------------------------------- 5. 年份不算附過專線
def test_has_crisis_number_ignores_years(env):
    p = env.make()
    p.cfg = Obj({"safety": {"crisis_resources": "1925（安心專線）或 1995（生命線）"}})
    assert not p._has_crisis_number(["我是1995年出生的"])
    assert not p._has_crisis_number(["1995 年那時候"])
    assert not p._has_crisis_number(["電話 0219255"])
    assert p._has_crisis_number(["可以打 1995 生命線"])
    assert p._has_crisis_number(["打1925好嗎"])


# ---------------------------------------------------------------- 6. 夜間整理
def test_nightly_date_and_catch_up():
    tz = "Asia/Taipei"
    # 2026-12-24 23:00 與 12-25 02:00、08:00（台北）都算 12-24 那一晚
    base = 1798124400.0     # 2026-12-24 15:00 UTC = 23:00 台北
    assert runtime.nightly_date(base, tz) == "2026-12-24"
    assert runtime.nightly_date(base + 3 * 3600, tz) == "2026-12-24"
    assert runtime.nightly_date(base + 9 * 3600, tz) == "2026-12-24"
    assert runtime.should_catch_up_nightly(None, "sleep", None, "2026-12-24")
    assert runtime.should_catch_up_nightly(None, "sleep", "2026-12-23", "2026-12-24")
    assert not runtime.should_catch_up_nightly(None, "sleep", "2026-12-24", "2026-12-24")
    assert not runtime.should_catch_up_nightly(None, "free", None, "2026-12-24")
    assert not runtime.should_catch_up_nightly("free", "sleep", None, "2026-12-24")


async def test_spawn_bg_keeps_ref_and_logs(caplog):
    async def boom():
        raise RuntimeError("夜間整理炸了")

    t = runtime.spawn_bg(boom(), name="nightly:test")
    assert t in runtime._BG_TASKS
    with caplog.at_level("ERROR"):
        await asyncio.gather(t, return_exceptions=True)
        await asyncio.sleep(0)
    assert t not in runtime._BG_TASKS
    assert any("nightly:test" in r.getMessage() for r in caplog.records)


async def test_activity_loop_catches_up_after_restart(env):
    _kv(env)
    p = env.make()
    ran = []

    class Rel:
        async def users_with_dm(self, cid):
            return [type("R", (), {"user_id": 1})()]

    class Mem:
        async def run_nightly(self, char, uid):
            ran.append(uid)

    class Sched:
        async def current_activity(self, char):
            return Activity("sleep", 0.0, 0, "idle", label="在睡覺")

    class Stop(Exception):
        pass

    class Clock:
        def now(self):
            return env.clock.now()

        async def sleep(self, s):
            raise Stop

    ctx = type("C", (), {})()
    ctx.characters, ctx.sched, ctx.rel, ctx.mem, ctx.db, ctx.clock, ctx.pipeline = \
        {"c1": CHAR}, Sched(), Rel(), Mem(), env.db, Clock(), p
    slot = runtime.BotSlot(CHAR, "t")
    with pytest.raises(Stop):
        await runtime._activity_loop(ctx, slot)
    await asyncio.gather(*list(runtime._BG_TASKS))
    assert ran == [1]
    row = await env.db.fetchone("SELECT value FROM kv WHERE key='nightly_done:c1'")
    assert row and row["value"] == runtime.nightly_date(env.clock.now(), "Asia/Taipei")
    # 再重啟一次：當晚已做過 → 不重做
    with pytest.raises(Stop):
        await runtime._activity_loop(ctx, slot)
    await asyncio.gather(*list(runtime._BG_TASKS))
    assert ran == [1]


# ---------------------------------------------------------------- 7. 待補發專線持久化、冷卻紀錄清理
async def test_owed_line_survives_restart(env):
    _kv(env)
    p = env.make()
    key = p._line_key("c1", "dm:1", 1)
    p._mark_line_owed(key)
    await _drain(p)
    p2 = env.make()                    # 重啟：新的 Pipeline
    assert key not in p2.__dict__.get("_crisis_line_owed", set())
    out = await p2.recover_on_start()
    assert out["owed"] == 1 and key in p2._crisis_line_owed
    assert p2._ensure_crisis_line(CHAR, "dm:1", ["嗯"], None, 1)[-1].count("1925")
    raw = (await env.db.fetchone("SELECT key FROM kv"))["key"]
    assert json.loads(raw[len("crisis_owed:"):]) == ["c1", "dm:1"]     # 私訊的 key 是（角色, scope）


def test_crisis_line_records_pruned_after_cooldown(env):
    p = env.make()
    p._crisis_line_done(("c1", "dm:1"), Appraisal(distress_level=0.8))
    p._crisis_line_done(("c1", "dm:2"), Appraisal(distress_level=0.8))
    env.clock.t += p.CRISIS_LINE_COOLDOWN + 1
    p._crisis_line_done(("c1", "dm:3"), Appraisal(distress_level=0.8))
    assert set(p._crisis_line_at) == {("c1", "dm:3")}
    assert set(p._crisis_line_lvl) == {("c1", "dm:3")}
