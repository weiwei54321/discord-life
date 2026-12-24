"""多頻道注意力槽（同時被好幾處找 → 一個一個回）與睡覺中被危機訊息震醒。"""
import json
import random

from companion.behavior import decide
from companion.pipeline import CRISIS_WOKE_HINT, NO_Q_HINT, STILL_AWAKE_HINT
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship

from test_late_reply import tcfg
from test_pipeline_flow import CFG, CHAR, FakeSender, decisions, env, msg  # noqa: F401  (env 是 fixture)

FREE = Activity("free", 1.0, 0, "online", label="有空")


def asleep(env):
    return Activity("sleep", 0.0, 0, "idle", wake_at=env.clock.now() + 7200, label="在睡覺")


async def detail(env, decision):
    rows = await env.db.fetchall("SELECT detail_json FROM decision_log WHERE decision=? ORDER BY id", (decision,))
    return [json.loads(r["detail_json"]) for r in rows]


# ------------------------------------------------------------------ 純函式
def test_attention_defer_rules():
    rng = random.Random(1)
    now = 1000.0
    assert decide.attention_defer(7.0, None, "dm:1", now, rng, CFG) == (7.0, False)
    assert decide.attention_defer(7.0, ("dm:1", now + 20), "dm:1", now, rng, CFG) == (7.0, False)   # 同一個對話
    assert decide.attention_defer(7.0, ("ch:9", now - 61), "dm:1", now, rng, CFG) == (7.0, False)   # 槽已過期
    for _ in range(50):
        d, deferred = decide.attention_defer(7.0, ("ch:9", now + 20), "dm:1", now, rng, CFG)
        assert deferred and 20 + 12 <= d <= 20 + 45
    # 原本就比較晚回（例如在忙）→ 不會被縮短
    assert decide.attention_defer(900.0, ("ch:9", now + 20), "dm:1", now, rng, CFG) == (900.0, False)
    off = Obj({**CFG.raw(), "behavior": {**CFG.raw()["behavior"], "attention_enabled": False}})
    assert decide.attention_defer(7.0, ("ch:9", now + 20), "dm:1", now, rng, off) == (7.0, False)


def test_attention_window_configurable():
    rng = random.Random(2)
    cfg = Obj({**CFG.raw(), "behavior": {**CFG.raw()["behavior"], "attention_window_s": 90,
                                         "attention_gap_s": [30, 30]}})
    d, deferred = decide.attention_defer(5.0, ("ch:9", 1000.0 - 70), "dm:1", 1000.0, rng, cfg)
    assert not deferred       # 70 秒前回完、切換時間 30 秒早就過了
    d, deferred = decide.attention_defer(5.0, ("ch:9", 1000.0 - 10), "dm:1", 1000.0, rng, cfg)
    assert deferred and d == 20.0


def test_crisis_while_asleep_marks_woken_but_stays_fast():
    rng = random.Random(3)
    st, rel = CharacterState("c1"), Relationship("c1", 1)
    sleep = Activity("sleep", 0.0, 0, "idle")
    for _ in range(30):
        t = decide.plan_reply_timing(sleep, st, rel, Appraisal(distress_level=0.8), rng, tcfg(), {})
        assert t.mode == "now" and t.delay_s <= 5.0 and t.woken and "woken_by_crisis" in t.reasons
    t = decide.plan_reply_timing(FREE, st, rel, Appraisal(distress_level=0.8), rng, tcfg(), {})
    assert t.delay_s <= 5.0 and not t.woken
    assert decide.woken_by_crisis(sleep, Appraisal(distress_level=0.7))
    assert not decide.woken_by_crisis(sleep, Appraisal(distress_level=0.5))
    assert not decide.woken_by_crisis(FREE, Appraisal(distress_level=0.9))


# ------------------------------------------------------------------ pipeline：注意力槽
async def test_second_conversation_waits_for_first(env):
    p = env.make(1)
    s = FakeSender()
    env.llm.script = ["在啊", "怎麼了"]
    await p.respond(CHAR, [msg(1, "@小雨 在嗎", guild=9)], s)       # 伺服器頻道先回
    await p.respond(CHAR, [msg(2, "欸你在嗎")], s)                  # 緊接著私訊（同一個注意力）
    assert len(s.sent) >= 2
    d = await detail(env, "attention_deferred")
    assert len(d) == 1 and d[0]["busy_with"] == "ch:500" and d[0]["delay"] >= 12.0
    reply = await detail(env, "reply")
    assert reply[1]["delay"] == d[0]["delay"]


async def test_attention_queue_stacks(env):
    p = env.make(4)
    now = env.clock.now()
    p._attention_claim("c1", "ch:1", now + 10)
    a = await p._attention_gate(CHAR, 1, "ch:2", 5.0, Appraisal(), False)
    b = await p._attention_gate(CHAR, 1, "ch:3", 5.0, Appraisal(), False)
    assert 10 + 12 <= a <= 10 + 45 and a + 12 <= b <= a + 45      # 一個一個排下去
    assert p._attention["c1"] == ("ch:3", now + b)


async def test_distress_and_continuous_not_deferred(env):
    p = env.make(5)
    now = env.clock.now()
    p._attention_claim("c1", "ch:1", now + 30)
    assert await p._attention_gate(CHAR, 1, "dm:1", 4.0, Appraisal(distress_level=0.6), False) == 4.0
    p._attention_claim("c1", "ch:1", now + 60)
    assert await p._attention_gate(CHAR, 1, "dm:2", 4.0, Appraisal(), True) == 4.0
    assert "attention_deferred" not in await decisions(env)


async def test_continuous_chat_in_pipeline_not_deferred(env):
    p = env.make(6)
    p.cfg = p.ctx.cfg = tcfg()
    await env.db.execute("INSERT INTO messages(character_id,guild_id,channel_id,author_id,role,content,discord_msg_id,"
                         "created_at,scope_key) VALUES('c1',NULL,500,0,'assistant','對啊',99,?,'dm:1')",
                         (env.clock.now() - 60,))
    p._attention_claim("c1", "ch:777", env.clock.now() + 30)
    env.llm.script = ["哈哈"]
    await p.respond(CHAR, [msg(3, "真的假的")], FakeSender())
    assert "attention_deferred" not in await decisions(env)


# ------------------------------------------------------------------ pipeline：被危機訊息震醒
async def test_crisis_wakes_up_with_hint_and_absorbs_wake_reply(env):
    env.sched.act = asleep(env)
    p = env.make(1)
    s = FakeSender()
    await p.respond(CHAR, [msg(1, "睡了嗎")], s)                    # 先排了「睡醒再回」
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "pending"
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    env.llm.script = ["嗯…我醒了 怎麼了 你還好嗎"]
    await p.respond(CHAR, [msg(2, "我真的撐不下去了")], s)
    assert s.sent and env.clock.slept[0] <= 5
    sysmsg = env.llm.calls[0]["messages"][0]["content"]
    assert CRISIS_WOKE_HINT in sysmsg and "剛睡醒（或被吵醒）" not in sysmsg
    assert "睡了嗎" in env.llm.calls[0]["messages"][-1]["content"]     # 之前那則一起看到
    rows = await env.db.fetchall("SELECT status FROM scheduled_actions")
    assert [r["status"] for r in rows] == ["merged"]                   # 醒來不會再回一次
    assert "woken_by_crisis" in await decisions(env)


async def test_stays_awake_for_followups_after_crisis(env):
    env.sched.act = asleep(env)
    p = env.make(2)
    s = FakeSender()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.8)
    env.llm.script = ["我在 怎麼了", "嗯 我陪你"]
    await p.respond(CHAR, [msg(1, "我好想消失")], s)
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.3)
    await p.respond(CHAR, [msg(2, "謝謝你還醒著")], s)
    assert len(env.llm.calls) == 2
    assert await env.db.fetchall("SELECT 1 FROM scheduled_actions WHERE kind='wake_reply'") == []
    assert "still_awake_after_crisis" in await decisions(env)
    first, second = (c["messages"][0]["content"] for c in env.llm.calls)
    # 只有真正被震醒的那一輪給完整提示；之後只提醒「已經醒著在陪」，不會每輪都說剛被吵醒
    assert CRISIS_WOKE_HINT in first and STILL_AWAKE_HINT not in first
    assert STILL_AWAKE_HINT in second and CRISIS_WOKE_HINT not in second
    # 過了連續對話窗口還是睡著：照舊睡醒再回
    env.clock.t += 3600
    env.sched.act = asleep(env)
    await p.respond(CHAR, [msg(3, "晚安")], s)
    assert len(env.llm.calls) == 2
    assert len(await env.db.fetchall("SELECT 1 FROM scheduled_actions WHERE kind='wake_reply'")) == 1


async def test_crisis_again_while_still_awake_gets_light_hint(env):
    """已經被震醒在陪了，又來一則危機訊息：照樣秒回，但不會再講一次剛被吵醒。"""
    env.sched.act = asleep(env)
    p = env.make(7)
    s = FakeSender()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    env.llm.script = ["我在 怎麼了", "我還在這"]
    await p.respond(CHAR, [msg(1, "我好想消失")], s)
    await p.respond(CHAR, [msg(2, "真的好難受")], s)
    second = env.llm.calls[1]["messages"][0]["content"]
    assert STILL_AWAKE_HINT in second and CRISIS_WOKE_HINT not in second


class StampSender(FakeSender):
    """記下第一次顯示「正在輸入」時，clock 已經睡了幾次（= 第一個氣泡開始打之前的等待）。"""

    def __init__(self, clock):
        super().__init__()
        self.clock, self.pre = clock, None

    async def show_typing(self, s):
        if self.pre is None:
            self.pre = sum(self.clock.slept)
        await super().show_typing(s)


async def test_crisis_total_wait_before_first_bubble_stays_short(env):
    """危機時（被震醒、震醒後還醒著、平常醒著）：從收到到開始打第一個氣泡的總等待（不含打字本身）≤ 約 6 秒，
    不會被閱讀時間、構思時間拉長。訊息故意很長（閱讀時間會頂到上限）。"""
    long_text = "我真的撐不下去了，" * 40
    for seed in range(8):
        for act in ("sleep", "free"):
            env.db.c.execute("DELETE FROM scheduled_actions")
            env.clock.slept.clear()
            env.sched.act = asleep(env) if act == "sleep" else FREE
            p = env.make(seed)
            env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
            env.llm.script = ["我在 我在這\n你先跟我說發生什麼事"]
            s = StampSender(env.clock)
            await p.respond(CHAR, [msg(10 + seed, long_text)], s)
            assert s.sent and s.pre is not None and s.pre <= 6.0, (seed, act, s.pre, env.clock.slept)
            env.clock.t += 3600
    # 震醒後還醒著、後續訊息沒那麼嚴重（still_awake_after_crisis 路徑，本身就是 3–15 秒）：
    # 也不再疊上長訊息的閱讀時間（約 10 秒）和構思時間
    env.sched.act = asleep(env)
    p = env.make(99)
    env.llm.script = ["我在", "嗯 我在"]
    await p.respond(CHAR, [msg(50, "我好想消失")], FakeSender())
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.3)
    env.clock.slept.clear()
    s = StampSender(env.clock)
    # 後續訊息要真的「沒那麼嚴重」：「撐不下去」現在會被危機關鍵字保底拉高，所以換一句普通的累
    await p.respond(CHAR, [msg(51, "今天真的好累，" * 40)], s)
    assert "still_awake_after_crisis" in await decisions(env)
    assert s.pre is not None and s.pre <= 15.5


async def test_no_question_brake_off_when_distressed(env):
    """上一輪連問兩次，照理要煞車；但對方難過（distress ≥ 0.5）時不加「這次不要再問問題」，安全確認要能問。"""
    p = env.make(3)
    hist = [{"role": "assistant", "content": "你還好嗎？"}, {"role": "user", "content": "不好"},
            {"role": "assistant", "content": "發生什麼事了？"}]
    from datetime import datetime
    now = datetime(2026, 1, 5, 15, 0)
    calm = p._hints(hist, CHAR, now, Appraisal(distress_level=0.2), "normal", False)
    sad = p._hints(hist, CHAR, now, Appraisal(distress_level=0.6), "normal", False)
    assert NO_Q_HINT in calm and NO_Q_HINT not in sad


# ------------------------------------------------------------------ 起床到看手機的空窗
async def test_message_in_wake_gap_replied_only_once(env):
    """睡著時傳的訊息排了「睡醒再回」（起床 + 看手機延遲）。起床後 2 分鐘對方又傳 → 這次就回、把舊的一起回；
    排著的 wake_reply 到期也不會再把舊訊息回一次。"""
    env.sched.act = asleep(env)
    wake_at = env.sched.act.wake_at
    p = env.make(11)
    s = FakeSender()
    await p.respond(CHAR, [msg(1, "晚安 明天要早起嗎")], s)
    row = await env.db.fetchone("SELECT * FROM scheduled_actions WHERE kind='wake_reply'")
    assert row["status"] == "pending" and row["due_at"] > wake_at + 120
    env.clock.t = wake_at + 120
    env.sched.act = FREE
    env.llm.script = ["早～ 對啊要早起", "（不該再回一次）"]
    await p.respond(CHAR, [msg(2, "起床了沒")], s)
    assert len(env.llm.calls) == 1 and "晚安 明天要早起嗎" in env.llm.calls[0]["messages"][-1]["content"]
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "merged"
    assert "wake_reply_absorbed" in await decisions(env)
    n = len(s.sent)
    env.clock.t = row["due_at"]
    await p.run_scheduled(CHAR, row, s)           # 排程器手上還拿著舊的那一列
    assert len(env.llm.calls) == 1 and len(s.sent) == n
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "merged"


async def test_wake_reply_skipped_if_already_spoke_after_batch(env):
    """防禦：wake_reply 還是 pending，但角色在那批訊息之後已經在同一對話說過話 → 跳過、標 superseded。"""
    env.sched.act = asleep(env)
    p = env.make(12)
    s = FakeSender()
    await p.respond(CHAR, [msg(1, "睡了嗎")], s)
    row = await env.db.fetchone("SELECT * FROM scheduled_actions WHERE kind='wake_reply'")
    await env.db.execute("INSERT INTO messages(character_id,guild_id,channel_id,author_id,role,content,discord_msg_id,"
                         "created_at,scope_key) VALUES('c1',NULL,500,0,'assistant','早安',77,?,'dm:1')",
                         (env.clock.now() + 600,))
    env.clock.t = row["due_at"]
    env.sched.act = FREE
    env.llm.script = ["（不該出現）"]
    await p.run_scheduled(CHAR, row, s)
    assert env.llm.calls == [] and s.sent == []
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "superseded"
    d = await detail(env, "wake_reply_superseded")
    assert d and d[0]["reason"] == "replied_since"
    # 沒說過話的話照常回
    await env.db.execute("DELETE FROM messages WHERE role='assistant'")
    await env.db.execute("UPDATE scheduled_actions SET status='pending'")
    env.llm.script = ["欸剛醒"]
    await p.run_scheduled(CHAR, row, s)
    assert [t for t, _ in s.sent] == ["欸剛醒"]


# ------------------------------------------------------------------ 複查回歸
async def test_guild_two_users_both_get_wake_reply(env):
    """S6：同一個伺服器頻道，兩位使用者都在角色睡覺時 @ 它。起床先回 1 號，
    2 號的「睡醒再回」不能因為角色在同頻道說過話就被當成回過了。"""
    env.sched.act = asleep(env)
    p = env.make(21)
    s = FakeSender()
    await p.respond(CHAR, [msg(1, "@小雨 睡了喔", guild=9, author=1)], s)
    await p.respond(CHAR, [msg(2, "@小雨 明天見", guild=9, author=2)], s)
    rows = await env.db.fetchall("SELECT * FROM scheduled_actions WHERE kind='wake_reply' ORDER BY id")
    assert [r["user_id"] for r in rows] == [1, 2]
    env.sched.act = FREE
    env.llm.script = ["早 剛醒", "明天見～"]
    for r in rows:
        env.clock.t = max(env.clock.t, r["due_at"])
        await p.run_scheduled(CHAR, r, s)
    assert [t for t, _ in s.sent] == ["早 剛醒", "明天見～"]
    assert [r["status"] for r in await env.db.fetchall(
        "SELECT status FROM scheduled_actions WHERE kind='wake_reply' ORDER BY id")] == ["done", "done"]
    assert "wake_reply_superseded" not in await decisions(env)


async def _wake_gap_setup(env, seed):
    env.sched.act = asleep(env)
    wake_at = env.sched.act.wake_at
    p = env.make(seed)
    await p.respond(CHAR, [msg(1, "晚安 明天要早起嗎")], FakeSender())
    row = await env.db.fetchone("SELECT * FROM scheduled_actions WHERE kind='wake_reply'")
    env.clock.t = wake_at + 120
    env.sched.act = FREE
    return p, row


async def test_absorbed_wake_reply_restored_when_interrupted(env):
    """S7：空窗裡對方又傳、併入了排著的 wake_reply，但等待中被新訊息打斷 → 沒送出，舊的維持 pending，之後照常回。"""
    p, row = await _wake_gap_setup(env, 22)
    await p.respond(CHAR, [msg(2, "起床了沒")], FakeSender(interrupt_after=0))
    assert "interrupted_before_reply" in await decisions(env)
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "pending"
    s = FakeSender()
    env.llm.script = ["欸剛醒 對啊要早起"]
    env.clock.t = row["due_at"]
    await p.run_scheduled(CHAR, row, s)
    assert [t for t, _ in s.sent] == ["欸剛醒 對啊要早起"]
    assert "晚安 明天要早起嗎" in env.llm.calls[-1]["messages"][-1]["content"]


async def test_absorbed_wake_reply_restored_when_reply_empty(env):
    """S7：併入後模型回空 → 沒送出，舊的改回 pending；之後到期照常回。"""
    p, row = await _wake_gap_setup(env, 23)
    env.llm.script = [""]
    await p.respond(CHAR, [msg(2, "起床了沒")], FakeSender())
    assert "empty_reply" in await decisions(env)
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "pending"
    s = FakeSender()
    env.llm.script = ["早～"]
    env.clock.t = row["due_at"]
    await p.run_scheduled(CHAR, row, s)
    assert [t for t, _ in s.sent] == ["早～"]


async def test_absorbing_wake_reply_not_run_twice_by_scheduler(env):
    """併入中（absorbing）排程器手上的舊列到期 → 跳過、不改狀態，不會同時又回一次。"""
    p, row = await _wake_gap_setup(env, 24)
    await env.db.execute("UPDATE scheduled_actions SET status='absorbing' WHERE id=?", (row["id"],))
    s = FakeSender()
    env.clock.t = row["due_at"]
    await p.run_scheduled(CHAR, row, s)
    assert s.sent == [] and env.llm.calls == []
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "absorbing"


async def test_crisis_absorb_restored_on_empty_reply(env):
    """危機震醒路徑的併入也一樣：沒送出就改回 pending。"""
    env.sched.act = asleep(env)
    p = env.make(25)
    await p.respond(CHAR, [msg(1, "睡了嗎")], FakeSender())
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    env.llm.script = [""]
    await p.respond(CHAR, [msg(2, "我真的撐不下去了")], FakeSender())
    assert "woken_by_crisis" in await decisions(env)
    assert (await env.db.fetchone("SELECT status FROM scheduled_actions"))["status"] == "pending"
