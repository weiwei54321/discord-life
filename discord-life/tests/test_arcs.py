"""多日劇情弧：開始/階段/結束、重啟延續、一次一個、危機不開新弧、對 baseline/可用度/事件的影響。"""
import random

from companion.state.arcs import ArcManager, arc_diary_context, mention_hint, templates
from companion.state.schedule import Scheduler
from human_helpers import make_char, ts

DAY = 86400.0


def arc_char(prob=7.0, **tmpl_over):
    t = {"id": "deadline", "text": "在趕大案子", "prob_per_week": prob, "cooldown_days": 0,
         "phases": [
             {"text": "開工", "days": 1, "effects": {"mood": -0.1, "energy": -0.1}, "availability_mult": 0.8,
              "mention_prob": 0.3},
             {"text": "忙翻了", "days": 2, "effects": {"mood": -0.3, "energy": -0.2}, "availability_mult": 0.4,
              "mention_prob": 0.6},
             {"text": "交稿放鬆", "days": 1, "effects": {"mood": 0.3}, "availability_mult": 1.0,
              "mention_prob": 0.5}]}
    t.update(tmpl_over)
    return make_char(arcs=[t])


def mgr(db, clock):
    return ArcManager(db, clock, lambda s: random.Random(s))


async def test_template_parsing_and_defaults():
    ch = make_char(arcs=[{"id": "a", "phases": [{"text": "x"}]}, {"id": "bad"}, {"phases": [{"text": "y"}]}])
    ts_ = templates(ch)
    assert [t["id"] for t in ts_] == ["a"]          # 沒有 phases / 沒有 id 的被丟掉
    p = ts_[0]["phases"][0]
    assert p["days"] == 1 and p["availability_mult"] == 1.0 and 0 <= p["mention_prob"] <= 1


async def test_phase_progression_then_end_and_gap(db, clock):
    clock.t = ts(2026, 12, 21, 10)          # 週一
    m, ch = mgr(db, clock), arc_char()
    phases = []
    for day in range(9):
        a = await m.current_arc(ch)
        phases.append(None if a is None else (a["arc_id"], a["phase_idx"]))
        clock.t += DAY
    # day0 開始(階段0) → day1 階段1 → day2 階段1 → day3 階段2 → day4 結束，結束後至少隔 2 天才再開始
    assert phases[:4] == [("deadline", 0), ("deadline", 1), ("deadline", 1), ("deadline", 2)]
    assert phases[4] is None and phases[5] is None
    assert phases[6] == ("deadline", 0)     # 結束後第 2 天又開了新的一輪（prob=1/天）
    rows = await db.fetchall("SELECT * FROM story_arcs ORDER BY id")
    assert rows[0]["ended_at"] is not None and rows[0]["phase_idx"] == 2


async def test_deterministic_by_seed_and_once_per_day(db, clock, tmp_path):
    from companion.db import DB
    clock.t = ts(2026, 12, 21, 10)
    ch = arc_char(prob=3.5)                 # 每天 50%
    runs = []
    for i in range(2):
        d2 = await DB.open(str(tmp_path / f"d{i}.db"))
        m = ArcManager(d2, clock, lambda s: random.Random(s))
        seq = []
        t0 = clock.t
        for day in range(14):
            clock.t = t0 + day * DAY
            a = await m.current_arc(ch)
            seq.append(a and a["phase_idx"])
        clock.t = t0
        runs.append(seq)
        await d2.close()
    assert runs[0] == runs[1] and any(x is not None for x in runs[0])
    # 同一天重複呼叫不會重擲
    m = mgr(db, clock)
    a1 = await m.current_arc(ch)
    a2 = await m.current_arc(ch)
    assert a1 == a2


async def test_persists_across_restart(db, clock):
    clock.t = ts(2026, 12, 21, 10)
    ch = arc_char()
    m1 = mgr(db, clock)
    await m1.current_arc(ch)
    clock.t += DAY
    a = await m1.current_arc(ch)
    assert a["phase_idx"] == 1
    m2 = mgr(db, clock)                      # 模擬重啟：全新物件、沒有快取
    b = await m2.current_arc(ch)
    assert b["arc_id"] == "deadline" and b["phase_idx"] == 1 and b["day_index"] == 1
    assert len(await db.fetchall("SELECT 1 FROM story_arcs")) == 1


async def test_only_one_arc_at_a_time(db, clock):
    clock.t = ts(2026, 12, 21, 10)
    other = {"id": "cold", "text": "感冒", "prob_per_week": 7.0, "cooldown_days": 0,
             "phases": [{"text": "鼻塞", "days": 3}]}
    ch = make_char(arcs=[arc_char().raw()["arcs"][0], other])
    m = mgr(db, clock)
    for _ in range(12):
        await m.current_arc(ch)
        active = await db.fetchall("SELECT * FROM story_arcs WHERE ended_at IS NULL")
        assert len(active) <= 1
        clock.t += DAY
    # force_start 也會先結束舊的
    await m.force_start(ch, "cold")
    await m.force_start(ch, "deadline")
    assert len(await db.fetchall("SELECT * FROM story_arcs WHERE ended_at IS NULL")) == 1


async def test_no_start_during_crisis_then_resumes(db, clock):
    clock.t = ts(2026, 12, 21, 10)
    ch, m = arc_char(), mgr(db, clock)
    await m.note_crisis(ch.id)
    assert await m.current_arc(ch) is None
    assert await db.fetchall("SELECT 1 FROM story_arcs") == []
    clock.t += 3 * 3600                      # 同一天稍後：仍在 24 小時內
    assert await m.current_arc(ch) is None
    clock.t += 22 * 3600                     # 超過 24 小時（隔天）
    assert (await m.current_arc(ch)) is not None
    # blocked 參數
    d2 = mgr(db, clock)
    await db.execute("DELETE FROM story_arcs")
    await db.execute("DELETE FROM kv")
    assert await d2.current_arc(ch, blocked=True) is None
    assert (await mgr(db, clock).current_arc(ch)) is not None   # blocked 不會用掉當天的擲骰


async def test_weekday_restrictions_and_cooldown(db, clock):
    clock.t = ts(2026, 12, 26, 10)           # 週六
    ch = arc_char(avoid_weekdays=[5, 6])
    m = mgr(db, clock)
    assert await m.current_arc(ch) is None   # 週六不能開始
    clock.t = ts(2026, 12, 28, 10)           # 週一
    assert (await m.current_arc(ch)) is not None
    # 冷卻：同一個弧結束後 cooldown_days 內不再開始
    d2 = ArcManager(db, clock, lambda s: random.Random(s))
    await db.execute("DELETE FROM story_arcs")
    await db.execute("DELETE FROM kv")
    await db.execute("INSERT INTO story_arcs(character_id, arc_id, started_at, phase_idx, phase_started_at, ended_at)"
                     " VALUES ('c1','deadline',?,0,?,?)", (clock.t - 6 * DAY, clock.t - 6 * DAY, clock.t - 3 * DAY))
    cool = arc_char(cooldown_days=10)
    assert await d2.current_arc(cool) is None


async def test_effects_on_baseline_availability_and_events(db, clock):
    clock.t = ts(2026, 12, 22, 14)           # 週二 14:00
    plain = make_char()
    ch = make_char(arcs=arc_char().raw()["arcs"],
                   schedule={**plain.raw()["schedule"],
                             "weekday": [{"start": "00:00", "end": "24:00", "activity": "work",
                                          "availability": 0.8}]})
    base = Scheduler(db, clock, lambda s: random.Random(s))
    with_arc = Scheduler(db, clock, lambda s: random.Random(s))
    with_arc.arcs = mgr(db, clock)
    await base.current_activity(ch)
    a0 = await base.current_activity(ch)
    a1 = await with_arc.current_activity(ch)  # 觸發 advance，進入「開工」階段（今天開始）
    arc = with_arc.arcs.cached_arc(ch.id)
    assert arc["phase_text"] == "開工"
    assert abs(a1.availability - a0.availability * 0.8) < 1e-9
    b0, b1 = base.baseline(ch, clock.t), with_arc.baseline(ch, clock.t)
    assert abs((b1[0] - b0[0]) - (-0.1)) < 1e-9 and abs((b1[1] - b0[1]) - (-0.1)) < 1e-9
    events = await with_arc.today_events(ch)
    assert any("在趕大案子" in e and "開工" in e for e in events)
    # 睡覺時不降低可用度（本來就是 0）
    # 進入階段 2（忙翻了）→ 效果更強
    clock.t += DAY
    a2 = await with_arc.current_activity(ch)
    assert abs(a2.availability - 0.8 * 0.4) < 1e-9
    assert with_arc.arcs.cached_effects(ch.id)["mood"] == -0.3


async def test_disabled_manager_is_inert(db, clock):
    clock.t = ts(2026, 12, 21, 10)
    m = ArcManager(db, clock, lambda s: random.Random(s), enabled=False)
    assert await m.current_arc(arc_char()) is None
    assert await db.fetchall("SELECT 1 FROM story_arcs") == []


async def test_hint_and_diary_context(db, clock):
    clock.t = ts(2026, 12, 21, 10)
    ch, m = arc_char(), mgr(db, clock)
    arc = await m.current_arc(ch)
    h = mention_hint(arc)
    assert "在趕大案子" in h and "開工" in h and not any(c.isdigit() for c in h)
    assert mention_hint(None) == ""
    ctx_line = await arc_diary_context(db, ch, clock.t)
    assert "在趕大案子" in ctx_line and "開工" in ctx_line
    assert await arc_diary_context(db, make_char(), clock.t) == ""


async def test_migration_v5_idempotent(tmp_path):
    from companion.db import DB, _MIGRATIONS
    p = str(tmp_path / "m.db")
    d = await DB.open(p)
    cols = {r["name"] for r in await d.fetchall("PRAGMA table_info(relationships)")}
    assert {"tension", "tension_at"} <= cols
    assert "birthday" in {r["name"] for r in await d.fetchall("PRAGMA table_info(user_settings)")}
    assert "deleted_at" in {r["name"] for r in await d.fetchall("PRAGMA table_info(messages)")}
    assert await d.fetchall("SELECT * FROM story_arcs") == []
    # 假裝版本退回 4：欄位已存在 → 重跑 v5 不應失敗
    await d.execute("UPDATE kv SET value='4' WHERE key='schema_version'")
    await d._migrate()
    assert (await d.fetchone("SELECT value FROM kv WHERE key='schema_version'"))["value"] == str(max(_MIGRATIONS))
    await d.close()
    d = await DB.open(p)                      # 重開也沒事
    assert (await d.fetchone("SELECT value FROM kv WHERE key='schema_version'"))["value"] == str(max(_MIGRATIONS))
    assert max(_MIGRATIONS) >= 5
    await d.close()


async def test_pipeline_mentions_arc_and_crisis_blocks_new_arcs(db, clock):
    from human_helpers import FakeSender, ScriptLLM, appraisal_json, dm_msg, make_ctx
    clock.t = ts(2026, 12, 22, 14)
    llm = ScriptLLM()
    ctx = make_ctx(db, clock, llm)
    always = arc_char()
    phases = always.raw()["arcs"][0]["phases"]
    for p in phases:
        p["mention_prob"] = 1.0
    ch = make_char(arcs=always.raw()["arcs"])
    await ctx.rel.get("c1", 1)
    await ctx.arcs.current_arc(ch)
    llm.appraisals.append(appraisal_json())
    llm.replies.append("剛忙完")
    await ctx.pipeline.respond(ch, [dm_msg(1, "最近怎樣", created=clock.t)], FakeSender())
    sp = next(c for c in llm.calls if c["purpose"] == "chat")["messages"][0]["content"]
    assert "你這幾天「在趕大案子」" in sp and "開工" in sp
    assert "（這幾天）在趕大案子" in sp                      # 也在「你今天的事」裡
    # 使用者危機 → 24 小時內不開新弧（現有的弧照常進行）
    await db.execute("DELETE FROM story_arcs")
    await db.execute("DELETE FROM kv WHERE key LIKE 'arc%'")
    ctx.arcs._cache.clear()
    llm.appraisals.append(appraisal_json(distress_level=0.8, reply_need="deep"))
    llm.replies.append("我在")
    await ctx.pipeline.respond(ch, [dm_msg(2, "我不想活了", created=clock.t)], FakeSender())
    assert await db.fetchall("SELECT 1 FROM story_arcs") == []
    assert await ctx.arcs.current_arc(ch) is None


async def test_arcs_disabled_in_config_leaves_scheduler_untouched(db, clock):
    from human_helpers import make_ctx
    ctx = make_ctx(db, clock, arcs=False)
    assert ctx.sched.arcs is None and ctx.arcs is None
    clock.t = ts(2026, 12, 22, 14)
    ch = arc_char()
    assert not any("這幾天" in e for e in await ctx.sched.today_events(ch))
