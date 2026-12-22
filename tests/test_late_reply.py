"""晚回（late reply）：時機決策、排程、合併、執行、重啟、過期、暫停、連續對話硬規則。"""
import json
import random
from types import SimpleNamespace as NS

import pytest

from companion import runtime
from companion.behavior import decide
from companion.pipeline import Pipeline
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship, Timing

from test_pipeline_flow import CFG, CHAR, FakeSender, decisions, env, msg  # noqa: F401  (env 是 fixture)

ORIG = decide.plan_reply_timing
FREE = Activity("free", 1.0, 0, "online", label="有空")
TIMING = {"late_enabled": True, "max_late_per_day": 6, "late_hours_max": 3, "min_gap_between_late_min": 45,
          "stale_drop_hours": 6, "continuous_window_min": 10}


def tcfg(**over):
    b = {**CFG.raw()["behavior"], "timing": {**TIMING, **over}}
    return Obj({**CFG.raw(), "behavior": b})


def char_with(**rs):
    return Obj({**CHAR.raw(), "reply_style": rs})


def sample(n, state, rel, ap=None, ctx=None, cfg=None, seed=1, char=None):
    rng = random.Random(seed)
    cfg = cfg or tcfg()
    c = {"char": char or char_with(promptness=0.6, late_rate=0.12), "local_hour": 15.0, "silence_s": 7200.0}
    c.update(ctx or {})
    out = {"now": 0, "soon": 0, "late": 0, "very_late": 0}
    for _ in range(n):
        out[decide.plan_reply_timing(FREE, state, rel, ap or Appraisal(), rng, cfg, dict(c)).mode] += 1
    return out


def rel(aff=20.0, longing=0.0):
    return Relationship("c1", 1, affection=aff, longing=longing)


# ------------------------------------------------------------------ 純決策
def test_tier_distribution_baseline_and_extremes():
    base = sample(3000, CharacterState("c1", energy=0.7, social=0.5), rel())
    assert base["now"] > 0.55 * 3000 and base["late"] + base["very_late"] < 0.2 * 3000
    assert base["soon"] > 0
    happy = sample(3000, CharacterState("c1", mood=0.5, energy=0.95, social=0.9), rel(90, 0.2))
    assert happy["now"] > 0.8 * 3000 and happy["late"] + happy["very_late"] < 0.05 * 3000
    sleepy = sample(3000, CharacterState("c1", mood=-0.4, energy=0.1, social=0.1), rel(),
                    ctx={"local_hour": 1.0}, char=char_with(promptness=0.3, late_rate=0.2))
    assert sleepy["late"] + sleepy["very_late"] > 0.3 * 3000 and sleepy["very_late"] > 0


def test_delay_ranges_per_tier():
    rng = random.Random(5)
    st = CharacterState("c1", energy=0.1, social=0.1)
    seen = {}
    for _ in range(3000):
        t = decide.plan_reply_timing(FREE, st, rel(), Appraisal(), rng, tcfg(),
                                     {"char": char_with(promptness=0.2, late_rate=0.5), "local_hour": 2.0,
                                      "silence_s": 9e5})
        seen.setdefault(t.mode, []).append(t.delay_s)
    lim = {"now": (3, 40), "soon": (60, 300), "late": (480, 2700), "very_late": (3600, 10800)}
    for k, (lo, hi) in lim.items():
        assert seen[k] and lo <= min(seen[k]) and max(seen[k]) <= hi


@pytest.mark.parametrize("ap,text", [
    (Appraisal(distress_level=0.6), "我好累"),
    (Appraisal(user_emotion="難過"), "唉"),
    (Appraisal(user_emotion="anxious"), "唉"),
    (Appraisal(reply_need="deep", intensity=0.8), "我有話想說"),
    (Appraisal(), "你明天有空嗎？"),
    (Appraisal(distress_level=0.9), "x"),
])
def test_forced_never_late(ap, text):
    r = sample(1500, CharacterState("c1", energy=0.05, social=0.05), rel(), ap, ctx={"batch_text": text, "local_hour": 2.0},
              char=char_with(promptness=0.0, late_rate=0.85))
    assert r["late"] == 0 and r["very_late"] == 0 and r["now"] > 0


def test_waiting_character_replies_now():
    r = sample(500, CharacterState("c1", energy=0.2), rel(50, 0.9), ctx={"silence_s": 7200.0},
               char=char_with(promptness=0.0, late_rate=0.85))
    assert r["now"] == 500


def test_late_disabled_and_promptness_one():
    st = CharacterState("c1", energy=0.1, social=0.1)
    c = char_with(promptness=0.0, late_rate=0.85)
    r = sample(500, st, rel(), cfg=tcfg(late_enabled=False), char=c)
    assert r["late"] == r["very_late"] == 0
    r = sample(500, st, rel(), char=char_with(promptness=1.0, late_rate=0.85))
    assert r["late"] == r["very_late"] == 0 and r["now"] > 0.9 * 500


def test_daily_cap_and_min_gap():
    st = CharacterState("c1", energy=0.1, social=0.1)
    c = char_with(promptness=0.0, late_rate=0.85)
    assert sum(sample(500, st, rel(), ctx={"late_today": 6}, char=c)[k] for k in ("late", "very_late")) == 0
    assert sum(sample(500, st, rel(), ctx={"since_last_late_s": 600.0}, char=c)[k] for k in ("late", "very_late")) == 0
    free = sample(500, st, rel(), ctx={"late_today": 5, "since_last_late_s": 3 * 3600.0}, char=c)
    assert free["late"] + free["very_late"] > 0


def test_continuous_conversation_never_late_but_quiet_can():
    st = CharacterState("c1", energy=0.05, social=0.05)
    c = char_with(promptness=0.0, late_rate=0.85)
    for seed in range(5):
        hot = sample(600, st, rel(), ctx={"heat_gap_s": 400.0, "local_hour": 2.0}, char=c, seed=seed)
        assert hot["late"] == hot["very_late"] == 0
    # 剛晚回完 / 剛主動傳完，使用者接著回：同樣不晚回
    assert sample(600, st, rel(), ctx={"heat_gap_s": 30.0}, char=c)["late"] == 0
    quiet = sample(600, st, rel(), ctx={"heat_gap_s": 11 * 60.0, "local_hour": 2.0}, char=c)
    assert quiet["late"] + quiet["very_late"] > 0
    # 窗口可設定
    r = sample(600, st, rel(), ctx={"heat_gap_s": 11 * 60.0}, char=c, cfg=tcfg(continuous_window_min=30))
    assert r["late"] == r["very_late"] == 0


def test_busy_and_sleep_keep_legacy():
    rng = random.Random(1)
    st, r = CharacterState("c1"), rel()
    t = decide.plan_reply_timing(Activity("sleep", 0, 0, "idle", wake_at=9), st, r, Appraisal(), rng, tcfg())
    assert t.mode == "sleep" and t.delay_s is None
    t = decide.plan_reply_timing(Activity("work", 0.3, 0, "dnd"), st, r, Appraisal(), rng, tcfg())
    assert t.mode in ("now", "soon") and t.delay_s >= 30


# ------------------------------------------------------------------ pipeline
def late_t(delay=1200.0, ack=None, mode="late"):
    return Timing(mode, delay, seen_marker=ack is not None, ack=ack)


def setup(env, monkeypatch, timing=None, cfg=None, char=CHAR, seed=1):
    p = env.make(seed)
    p.cfg = p.ctx.cfg = cfg or tcfg()
    if timing is not None:
        monkeypatch.setattr(decide, "plan_reply_timing", lambda *a, **k: timing)
    return p


async def rows(env):
    return await env.db.fetchall("SELECT * FROM scheduled_actions ORDER BY id")


async def test_late_scheduled_no_model_call_react_ack(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(ack="react"))
    s = FakeSender()
    t0 = env.clock.now()
    await p.respond(CHAR, [msg(7, "在幹嘛")], s)
    r = await rows(env)
    assert len(r) == 1 and r[0]["kind"] == "late_reply" and r[0]["status"] == "pending"
    assert r[0]["due_at"] == t0 + 1200.0
    pl = json.loads(r[0]["payload_json"])
    assert pl["msgs"][0]["discord_id"] == 7 and pl["channel_id"] == 500 and pl["timing"]["mode"] == "late"
    assert pl["seen_marker"] is True and pl["reply_to"] == 7
    assert env.llm.calls == [] and s.sent == [] and s.typing == []
    assert len(s.reacts) == 1 and s.reacts[0][0] == 7
    d = await decisions(env)
    assert "late_reply_scheduled" in d and "timing" in d
    assert len(await env.db.fetchall("SELECT 1 FROM messages WHERE role='user'")) == 1


async def test_short_ack_phrase_without_model(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(ack="short_ack"))
    s = FakeSender()
    await p.respond(char_with(ack_phrases=["等我一下喔"]), [msg()], s)
    assert [t for t, _ in s.sent] == ["等我一下喔"] and env.llm.calls == [] and s.typing == []
    assert len(await rows(env)) == 1


async def test_merge_no_duplicate_and_pull_forward(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=3000.0))
    s = FakeSender()
    t0 = env.clock.now()
    await p.respond(CHAR, [msg(1, "在嗎")], s)
    # 超過連續窗口之後、不急的追加訊息：併進去，due 不變
    env.clock.t += 15 * 60
    await p.respond(CHAR, [msg(2, "哈囉")], s)
    r = await rows(env)
    assert len(r) == 1 and r[0]["due_at"] == t0 + 3000.0
    assert [m["discord_id"] for m in json.loads(r[0]["payload_json"])["msgs"]] == [1, 2]
    # 重複追問 ？？ → 提前
    env.clock.t += 60
    await p.respond(CHAR, [msg(3, "人呢？？")], s)
    r = await rows(env)
    assert len(r) == 1 and r[0]["due_at"] <= env.clock.now() + 45
    assert len(json.loads(r[0]["payload_json"])["msgs"]) == 3
    assert env.llm.calls == []


async def test_pending_pulled_forward_when_user_keeps_chatting(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=3000.0))
    s = FakeSender()
    await p.respond(CHAR, [msg(1, "欸")], s)
    env.clock.t += 120   # 連續（窗口內）又傳
    await p.respond(CHAR, [msg(2, "在不在")], s)
    r = await rows(env)
    assert len(r) == 1 and r[0]["due_at"] <= env.clock.now() + 45
    assert "late_reply_merged" in await decisions(env)


async def test_execute_at_due_with_hint_and_reply_to(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=1500.0))
    s = FakeSender()
    await p.respond(CHAR, [msg(11, "今天天氣好", guild=9)], s)
    row = (await rows(env))[0]
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.clock.t += 1500
    env.llm.script = ["剛剛在忙欸"]
    await p.run_scheduled(CHAR, row, s)
    assert [t for t, _ in s.sent] == ["剛剛在忙欸"] and s.sent[0][1] == 11
    assert len(env.llm.calls) == 1
    sysmsg = env.llm.calls[0]["messages"][0]["content"]
    assert "才有空回" in sysmsg
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "done"
    assert len(await env.db.fetchall("SELECT 1 FROM messages WHERE role='user'")) == 1


def test_late_hint_by_tier():
    t = Pipeline._late_hint_text
    assert "抱歉" in t("very_late", 7200, True, 1) and "抱歉" not in t("late", 600, False, 1)
    assert "不用特別" in t("late", 600, False, 1) and "逐則" in t("late", 600, True, 3)


async def test_restart_persistence(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=3000.0))
    await p.respond(CHAR, [msg(1, "在嗎")], FakeSender())
    env.clock.t += 15 * 60
    p2 = setup(env, monkeypatch, late_t(delay=3000.0), seed=2)   # 新的 Pipeline 實例（重啟）
    assert p2 is not p
    await p2.respond(CHAR, [msg(2, "哈囉")], FakeSender())
    r = await rows(env)
    assert len(r) == 1 and len(json.loads(r[0]["payload_json"])["msgs"]) == 2
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.clock.t += 3000
    env.llm.script = ["嗨"]
    s = FakeSender()
    await p2.run_scheduled(CHAR, r[0], s)
    assert s.sent and len(env.llm.calls) == 1


async def test_stale_late_reply_dropped(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=600.0), cfg=tcfg(stale_drop_hours=1))
    await p.respond(CHAR, [msg()], FakeSender())
    row = (await rows(env))[0]
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.clock.t += 600 + 2 * 3600
    s = FakeSender()
    await p.run_scheduled(CHAR, row, s)
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "expired"
    assert s.sent == [] and env.llm.calls == []


async def test_pause_keeps_pending_then_runs(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=600.0))
    await p.respond(CHAR, [msg()], FakeSender())
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.clock.t += 700
    ctx = p.ctx
    ctx.characters, ctx.pipeline = {"c1": CHAR}, p
    ctx.paused = True
    s = FakeSender()
    assert await runtime.process_due_actions(ctx, lambda c, a: s) == 0
    assert (await rows(env))[0]["status"] == "pending" and env.llm.calls == []
    ctx.paused = False
    env.llm.script = ["來了"]
    assert await runtime.process_due_actions(ctx, lambda c, a: s) == 1
    assert (await rows(env))[0]["status"] == "done" and [t for t, _ in s.sent] == ["來了"]


async def test_distress_takes_over_pending(env, monkeypatch):
    p = setup(env, monkeypatch, late_t(delay=3000.0))
    s = FakeSender()
    await p.respond(CHAR, [msg(1, "嗨")], s)
    monkeypatch.setattr(decide, "plan_reply_timing", ORIG)
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.6)
    env.llm.script = ["我在"]
    await p.respond(CHAR, [msg(2, "我好難受")], s)
    assert (await rows(env))[0]["status"] == "merged" and s.sent
    call = env.llm.calls[0]["messages"]
    assert call[-1]["content"] == "嗨\n我好難受" or "嗨" in call[-1]["content"]


async def test_continuous_never_late_real_planner(env):
    p = env.make(1)
    p.cfg = p.ctx.cfg = tcfg()
    ch = char_with(promptness=0.0, late_rate=0.85)
    env.state.st = CharacterState("c1", energy=0.05, social=0.05)
    env.rel.rels[1] = rel()
    await env.db.execute("INSERT INTO messages(character_id,guild_id,channel_id,author_id,role,content,discord_msg_id,created_at,scope_key) "
                         "VALUES('c1',NULL,500,0,'assistant','晚點到',99,?, 'dm:1')", (env.clock.now() - 60,))
    for i in range(6):
        env.llm.script = ["嗯"]
        await p.respond(ch, [msg(10 + i, "好喔")], FakeSender())
    assert await rows(env) == []


async def test_e2e_late_deferred_then_executed_after_clock_advance(env):
    ch = char_with(promptness=0.0, late_rate=0.85, ack_when_late=0.0)
    env.state.st = CharacterState("c1", energy=0.1, social=0.1)
    env.rel.rels[1] = rel()
    p = env.make(1)
    p.cfg = p.ctx.cfg = tcfg()
    p.ctx.characters, p.ctx.pipeline = {"c1": ch}, p
    s = FakeSender()
    for i in range(30):   # 種子固定；找到第一次抽到晚回為止（每次都用全新的靜默狀態）
        await p.respond(ch, [msg(100 + i, "最近在看什麼")], s)
        if await rows(env):
            break
        await env.db.execute("DELETE FROM messages")
        env.llm.script = ["x"]
        s.sent.clear()
    r = await rows(env)
    assert len(r) == 1 and r[0]["status"] == "pending"
    n_calls = len(env.llm.calls)
    due = r[0]["due_at"]
    assert due > env.clock.now()
    # 還沒到：什麼也不會發生
    assert await runtime.process_due_actions(p.ctx, lambda c, a: s) == 0
    env.clock.t = due + 1
    env.llm.script = ["剛剛在忙 欸我在看影集"]
    assert await runtime.process_due_actions(p.ctx, lambda c, a: s) == 1
    assert len(env.llm.calls) == n_calls + 1 and s.sent
    assert (await rows(env))[0]["status"] == "done"
