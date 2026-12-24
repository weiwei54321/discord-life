"""猶豫的打字、收回訊息、錯字的改法（companion/behavior/hesitate.py、typing.py 的改法函式）。"""
import inspect
import random
from pathlib import Path

import pytest
import yaml

from companion.behavior import hesitate as H
from companion.behavior.typing import (choose_typo_fix, star_fix, typo_fix_weights, typo_harmless,
                                       typo_index)
from companion.memory import store
from companion.pipeline import Pipeline
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship
from human_helpers import ScriptLLM, StubRng, appraisal_json, decisions, dm_msg, make_char, make_ctx, ts

ROOT = Path(__file__).resolve().parent.parent
INTEGRATED = "rel" in inspect.signature(Pipeline._send_bubbles).parameters
needs_pipeline = pytest.mark.skipif(not INTEGRATED, reason="pipeline.py 還沒整合 hesitate（_send_bubbles 沒有 rel）")
P = Pipeline if issubclass(Pipeline, H.HesitateMixin) else type("P", (Pipeline, H.HesitateMixin), {})


def real_char(cid: str) -> Obj:
    return Obj(yaml.safe_load((ROOT / "characters" / f"{cid}.yaml").read_text(encoding="utf-8")))


class Rec:
    """記錄每個動作順序的假 sender。"""

    def __init__(self, *, delete_fails=False):
        self.events, self.n, self._int = [], 0, False
        self.delete_fails = delete_fails

    async def show_typing(self, s):
        self.events.append(("typing", round(s, 2)))

    async def send(self, text, *, reply_to=None):
        self.n += 1
        self.events.append(("send", text, reply_to))
        return 5000 + self.n

    async def edit(self, mid, text):
        self.events.append(("edit", mid, text))

    async def delete(self, mid):
        if self.delete_fails:
            raise RuntimeError("no permission")
        self.events.append(("delete", mid))

    async def react(self, mid, emoji):
        self.events.append(("react", mid, emoji))

    def interrupted(self):
        return self._int

    def kinds(self):
        return [e[0] for e in self.events if e[0] != "typing"]

    def texts(self):
        return [e[1] for e in self.events if e[0] == "send"]


class NoDelete(Rec):
    delete = None


def env(db, clock, **cfg):
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(), cfg_over={"behavior": cfg} if cfg else None)
    p = P(ctx)
    ctx.pipeline = p
    return ctx, p


def rel(fam=30.0, stage="acquaintance"):
    return Relationship("c1", 1, familiarity=fam, stage=stage, affection=40.0)


SHY = make_char(personality="害羞、慢熱，容易胡思亂想", temperament={"attachment": "anxious", "shyness": 0.4})
BOLD = make_char(personality="活潑、直爽、話多，很會帶氣氛", temperament={"sociability": 0.9})


# ------------------------------------------------------------------ 錯字改法（typing.py）
def test_typo_helpers():
    assert typo_index("我現在再家", "我現在在家") == 3
    assert typo_index("abc", "abcd") is None
    assert typo_harmless("我現在再家", "我現在在家")
    assert not typo_harmless("我好像你", "我好想你")          # 像/想 會改到意思
    rng = random.Random(1)
    outs = {star_fix("我現在再家", "我現在在家", rng) for _ in range(50)}
    assert outs <= {"*在", "在*"} and "*在" in outs


def test_typo_weights_shift_with_familiarity():
    low = typo_fix_weights(5, harmless=True, can_delete=True)
    high = typo_fix_weights(95, harmless=True, can_delete=True)
    assert max(low, key=low.get) == "edit" and "leave" not in low
    assert high["star"] > high["edit"] and high.get("leave", 0) > 0
    assert "leave" not in typo_fix_weights(95, harmless=False, can_delete=True)      # 會誤會的錯字一定改
    assert "resend" not in typo_fix_weights(50, harmless=True, can_delete=False)
    assert typo_fix_weights(95, harmless=True, can_delete=True, casual=0) == {"edit": 1.0}
    rng = random.Random(3)
    picks = [choose_typo_fix(high, rng) for _ in range(400)]
    assert picks.count("star") > picks.count("edit") and "leave" in picks
    picks = [choose_typo_fix(low, rng) for _ in range(400)]
    assert picks.count("edit") > 200 and "leave" not in picks


# ------------------------------------------------------------------ 機率（純函式）
def test_shyness_from_personality():
    assert H.shyness(real_char("xiaoyu")) >= H.UNSEND_MIN_SHY
    assert H.shyness(real_char("boyu")) >= H.UNSEND_MIN_SHY
    assert H.shyness(real_char("ahqing")) < 0.15
    assert H.shyness(real_char("yiheng")) < H.UNSEND_MIN_SHY
    assert H.shyness(SHY) > H.shyness(BOLD)
    assert H.shyness(make_char(texting_habits={"hesitate": 0.9})) == 0.9        # yaml 可以直接指定


def test_state_and_moment():
    calm = CharacterState("c1")
    tense = CharacterState("c1", anxiety=0.9, sleepiness=0.9, energy=0.1)
    assert H.state_factor(calm) == pytest.approx(1.0)
    assert H.state_factor(tense) > 2.0
    plain = H.moment_weight(Appraisal(intensity=0.1), "今天好熱")
    heavy = H.moment_weight(Appraisal(intensity=0.6, user_emotion="感動", affection_delta=1.5), "其實我一直很謝謝你")
    assert plain < 0.1 and heavy > 0.8


def test_feels_and_question():
    assert H.feels("其實我有點想你")
    assert H.feels("好想你喔")
    assert not H.feels("我想你可以試試看")                 # 「我想你應該…」不是想念
    assert not H.feels("好喜歡這部電影")
    assert not H.feels("其實我不是真人")                   # 受保護內容不收回
    assert H.is_question("你在幹嘛？") and H.is_question("要不要一起去")
    assert not H.is_question("晚安")


def test_ghost_and_pause_probability_ordering():
    shy, bold = H.shyness(SHY), H.shyness(BOLD)
    assert H.ghost_probability(0.08, shy, 1.0, 0.0, False) > H.ghost_probability(0.08, bold, 1.0, 0.0, False)
    assert H.ghost_probability(0.08, shy, 1.0, 1.0, False) > H.ghost_probability(0.08, shy, 1.0, 0.0, False)
    assert H.ghost_probability(0.08, shy, 2.5, 0.0, False) > H.ghost_probability(0.08, shy, 1.0, 0.0, False)
    assert H.ghost_probability(0.08, shy, 1.0, 0.0, True) == 0.0                 # 群組裡不做幽靈輸入
    assert H.ghost_probability(10, 1, 4, 1, False) == H.GHOST_CAP
    assert H.pause_probability(0, shy, 1.0, 1.0, False) == 0


def test_unsend_probability_gates():
    assert H.unsend_probability(0.06, 0.6, 1.0, 20, "acquaintance") > 0
    assert H.unsend_probability(0.06, 0.6, 1.0, 20, "close") == 0               # 已經很親近
    assert H.unsend_probability(0.06, 0.6, 1.0, 80, "acquaintance") == 0        # 很熟
    assert H.unsend_probability(0.06, 0.1, 1.0, 20, "acquaintance") == 0        # 不害羞
    assert (H.unsend_probability(0.06, 0.6, 1.0, 10, "acquaintance")
            > H.unsend_probability(0.06, 0.6, 1.0, 60, "acquaintance"))


def _plan(bubbles, **kw):
    base = dict(shy=0.6, st=1.0, weight=0.0, familiarity=20.0, stage="acquaintance", distress=0.0, in_guild=False,
                can_delete=True, rate=0.08, unsend_rate=0.06, unsend_ready=True, rng=StubRng(0, [0.0] * 8))
    base.update(kw)
    return H.plan_hesitation(bubbles, **base)


def test_plan_distress_turns_everything_off():
    p = _plan(["其實我有點想你"], distress=0.6, rate=10, unsend_rate=10, force="unsend")
    assert p.pause_at is None and p.unsend_at is None and p.familiarity is None


def test_plan_unsend_only_dm_last_feeling_bubble():
    b = ["好累喔", "其實我有點想你", "你在幹嘛"]
    p = _plan(b, unsend_rate=10)
    assert p.unsend_at == 1
    assert _plan(b, unsend_rate=10, in_guild=True).unsend_at is None
    assert _plan(b, unsend_rate=10, can_delete=False).unsend_at is None
    assert _plan(b, unsend_rate=10, unsend_ready=False).unsend_at is None          # 冷卻中
    assert _plan(b, unsend_rate=10, shy=0.1).unsend_at is None
    assert _plan(["好想你喔", "其實我…"], unsend_rate=10).unsend_at == 1
    assert _plan(["你吃飯了嗎"], force="unsend").unsend_at == 0                    # 開發者觸發


def test_plan_pause_prefers_feeling_bubble():
    p = _plan(["嗯嗯", "其實我有點想你"], rate=10)
    assert p.pause_at == 1 and H.PAUSE_DIST[2] <= p.pause_s <= H.PAUSE_DIST[3]
    assert _plan(["嗯嗯"], rate=0).pause_at is None
    assert _plan(["嗯嗯"], rate=0, force="pause").pause_at == 0


def test_plan_draws_nothing_when_nothing_applies():
    rng = random.Random(5)
    before = rng.getstate()
    H.plan_hesitation(["嗯嗯"], shy=0.6, st=1.0, weight=0.0, familiarity=20, stage="acquaintance", distress=0.0,
                      in_guild=False, can_delete=True, rate=0.0, unsend_rate=0.06, unsend_ready=True, rng=rng)
    assert rng.getstate() == before


# ------------------------------------------------------------------ 送出一個氣泡（mixin）
async def _deliver(p, sender, plan, *, b="我現在在家", typo=None, i=0):
    return await p._deliver_bubble(SHY, b, sender, d=2.0, typo=typo, reply_to=None, plan=plan, index=i, user_id=1)


@pytest.mark.parametrize("style,kinds,texts", [
    ("edit", ["send", "edit"], ["我現在再家"]),
    ("resend", ["send", "delete", "send"], ["我現在再家", "我現在在家"]),
    ("leave", ["send"], ["我現在再家"]),
])
async def test_typo_fix_styles(db, clock, style, kinds, texts):
    ctx, p = env(db, clock)
    s = Rec()
    plan = H.HesitatePlan(familiarity=50.0, can_delete=True, force_fix=style)
    out = await _deliver(p, s, plan, typo=("我現在再家", "我現在在家"))
    assert s.kinds() == kinds and s.texts() == texts
    assert out.said == ["我現在在家"] and out.rows[0][0] == "我現在在家"       # 記錄的永遠是正確版本
    assert out.rows[0][1] == 5000 + len(texts)                               # 重傳的話記新的那則
    assert "typo_fix" in await decisions(db)


async def test_typo_star_fix(db, clock):
    ctx, p = env(db, clock)
    s = Rec()
    out = await _deliver(p, s, H.HesitatePlan(familiarity=90.0, force_fix="star"), typo=("我現在再家", "我現在在家"))
    assert s.texts()[0] == "我現在再家" and s.texts()[1] in ("*在", "在*")
    assert out.rows == [("我現在在家", 5001, False)]                          # 「*在」不寫進對話紀錄


async def test_resend_falls_back_to_edit(db, clock):
    ctx, p = env(db, clock)
    s = Rec(delete_fails=True)
    await _deliver(p, s, H.HesitatePlan(familiarity=50.0, can_delete=True, force_fix="resend"),
                   typo=("我現在再家", "我現在在家"))
    assert s.kinds() == ["send", "edit"]
    s = NoDelete()
    await _deliver(p, s, H.HesitatePlan(familiarity=50.0, can_delete=False, force_fix="resend"),
                   typo=("我現在再家", "我現在在家"))
    assert s.kinds() == ["send", "edit"]


async def test_no_rel_keeps_old_typo_behaviour(db, clock):
    ctx, p = env(db, clock)
    s = Rec()
    plan = await p._hesitate_plan(SHY, ["我現在在家"], s, CharacterState("c1"), None, None, "", guild_id=None,
                                  user_id=1)
    assert plan.familiarity is None and plan.pause_at is None and plan.unsend_at is None
    await _deliver(p, s, plan, typo=("我現在再家", "我現在在家"))
    assert s.kinds() == ["send", "edit"] and "typo_fix" not in await decisions(db)


async def test_shy_unsend(db, clock):
    ctx, p = env(db, clock)
    s = Rec()
    t0 = clock.t
    out = await _deliver(p, s, H.HesitatePlan(familiarity=20.0, can_delete=True, unsend_at=0), b="其實我有點想你")
    assert s.kinds() == ["send", "delete", "send"]
    phrase = s.texts()[1]
    assert phrase in H.DEFAULT_UNSEND_PHRASES
    assert out.rows == [("其實我有點想你", 5001, True), (phrase, 5002, False)] and out.said == [phrase]
    assert 2.0 + 2.0 <= clock.t - t0 <= 2.0 + 6.0 + 2.0                  # 打字 + 幾秒內收回 + 打「沒事」
    assert "unsend" in await decisions(db)
    assert not await p._unsend_ready(SHY, 1)                                # 冷卻開始


async def test_shy_unsend_phrase_from_yaml(db, clock):
    ctx, p = env(db, clock)
    s = Rec()
    c = make_char(texting_habits={"unsend_phrases": ["打錯ㄌ"], "typo": 0.0})
    await p._deliver_bubble(c, "好想你喔", s, d=1.0, typo=None, reply_to=None,
                            plan=H.HesitatePlan(familiarity=20.0, can_delete=True, unsend_at=0), index=0, user_id=1)
    assert s.texts() == ["好想你喔", "打錯ㄌ"]


async def test_unsend_delete_fails_keeps_bubble(db, clock):
    ctx, p = env(db, clock)
    s = Rec(delete_fails=True)
    out = await _deliver(p, s, H.HesitatePlan(familiarity=20.0, can_delete=True, unsend_at=0), b="好想你喔")
    assert s.texts() == ["好想你喔"] and out.rows == [("好想你喔", 5001, False)] and out.said == ["好想你喔"]
    assert "unsend_failed" in await decisions(db)


async def test_pause_mid_typing(db, clock):
    ctx, p = env(db, clock)
    s = Rec()
    t0 = clock.t
    out = await _deliver(p, s, H.HesitatePlan(pause_at=0, pause_s=15.0, pause_frac=0.5), b="嗯")
    assert [e[0] for e in s.events] == ["typing", "typing", "send"]
    assert clock.t - t0 >= 15.0 and out.said == ["嗯"]
    assert "hesitate_pause" in await decisions(db)


async def test_pause_interrupted_sends_nothing(db, clock):
    ctx, p = env(db, clock)
    s = Rec()
    orig = ctx.clock.sleep

    async def sleep(x):
        await orig(x)
        s._int = True                     # 停頓期間對方又傳了訊息
    ctx.clock.sleep = sleep
    out = await _deliver(p, s, H.HesitatePlan(pause_at=0, pause_s=15.0), b="嗯")
    assert out.interrupted and s.texts() == [] and out.rows == []


async def test_hesitate_plan_guild_never_unsends_and_keeps_force(db, clock):
    ctx, p = env(db, clock)
    p.force_hesitate("c1", 1, "unsend")
    plan = await p._hesitate_plan(SHY, ["好想你喔"], Rec(), CharacterState("c1"), rel(), Appraisal(), "",
                                  guild_id=99, user_id=1)
    assert plan.unsend_at is None and p._peek_force("c1", 1, ("unsend",)) == "unsend"
    plan = await p._hesitate_plan(SHY, ["好想你喔"], Rec(), CharacterState("c1"), rel(), Appraisal(), "",
                                  guild_id=None, user_id=1)
    assert plan.unsend_at == 0


async def test_hesitate_plan_distress(db, clock):
    ctx, p = env(db, clock, hesitate_rate=10, unsend_rate=10)
    plan = await p._hesitate_plan(SHY, ["好想你喔"], Rec(), CharacterState("c1"), rel(),
                                  Appraisal(distress_level=0.6), "", guild_id=None, user_id=1)
    assert plan.unsend_at is None and plan.pause_at is None and plan.familiarity is None


async def test_hesitate_plan_config_off(db, clock):
    ctx, p = env(db, clock, hesitate_rate=0, unsend_rate=0)
    plan = await p._hesitate_plan(SHY, ["好想你喔"], Rec(), CharacterState("c1"), rel(), Appraisal(), "",
                                  guild_id=None, user_id=1)
    assert plan.unsend_at is None and plan.pause_at is None


# ------------------------------------------------------------------ 幽靈輸入
FREE = Activity(name="free", availability=1.0, until=0, presence="online")


async def _ghost(p, s, *, need="none", text="晚安", act=FREE, distress=0.0, guild=False, mode="normal"):
    return await p._ghost_typing(SHY, 1, rel(), CharacterState("c1"), act,
                                 Appraisal(reply_need=need, distress_level=distress), text, s, in_guild=guild,
                                 mode=mode)


async def test_ghost_typing_forced(db, clock):
    ctx, p = env(db, clock)
    p.force_hesitate("c1", 1, "ghost")
    s = Rec()
    assert await _ghost(p, s)
    assert [e[0] for e in s.events] == ["typing"] and "ghost_typing" in await decisions(db)
    assert p._peek_force("c1", 1, ("ghost",)) == ""


@pytest.mark.parametrize("kw", [dict(need="normal"), dict(text="你在幹嘛？"), dict(distress=0.6), dict(mode="chime"),
                                dict(act=Activity(name="sleep", availability=0.0, until=0, presence="idle"))])
async def test_ghost_typing_blocked(db, clock, kw):
    ctx, p = env(db, clock, hesitate_rate=100)
    p.force_hesitate("c1", 1, "ghost")
    s = Rec()
    assert not await _ghost(p, s, **kw)
    assert s.events == []


async def test_ghost_typing_only_dm_and_familiar(db, clock):
    """幽靈輸入只在私訊、熟悉度到 hesitate_min_familiarity 才會（機率再高也一樣）。"""
    ctx, p = env(db, clock, hesitate_rate=100, hesitate_min_familiarity=30)
    ctx.rng = StubRng(1, [0.0] * 10)
    s = Rec()
    assert not await _ghost(p, s, guild=True)
    p.force_hesitate("c1", 1, "ghost")
    assert not await _ghost(p, s, guild=True)          # 開發者觸發也不在群組做，留到下一次
    assert p._peek_force("c1", 1, ("ghost",)) == "ghost"
    p._take_force("c1", 1, ("ghost",))
    stranger = await p._ghost_typing(SHY, 1, rel(fam=10.0), CharacterState("c1"), FREE,
                                     Appraisal(reply_need="none"), "晚安", s, in_guild=False, mode="normal")
    assert not stranger and s.events == []
    assert await _ghost(p, s)                          # 熟悉度 30：會


def test_plan_unsend_needs_min_familiarity():
    b = ["其實我有點想你"]
    assert _plan(b, unsend_rate=10, familiarity=20.0, min_familiarity=30.0).unsend_at is None
    assert _plan(b, unsend_rate=10, familiarity=40.0, min_familiarity=30.0).unsend_at == 0
    assert _plan(b, unsend_rate=10, familiarity=80.0, min_familiarity=30.0).unsend_at is None   # 太熟也不會


async def test_ghost_typing_rate(db, clock):
    ctx, p = env(db, clock, hesitate_rate=0)
    assert not await _ghost(p, Rec())
    ctx, p = env(db, clock, hesitate_rate=100)
    ctx.rng = StubRng(1, [0.39])                    # 機率上限 GHOST_CAP = 0.4
    s = Rec()
    assert await _ghost(p, s, need="react")
    assert s.texts() == []


# ------------------------------------------------------------------ 歷史裡的「你傳了又收回」
async def test_retracted_view_and_hint(db, clock):
    ctx, p = env(db, clock)
    kw = dict(character_id="c1", guild_id=None, channel_id=500, scope_key="dm:1")
    await store.log_message(db, clock, author_id=1, role="user", content="今天好累", discord_msg_id=1, **kw)
    rid = await store.log_message(db, clock, author_id=0, role="assistant", content="好想你喔", discord_msg_id=2, **kw)
    await store.log_message(db, clock, author_id=0, role="assistant", content="沒事", discord_msg_id=3, **kw)
    await p._mark_retracted(rid)
    rows = await H.retracted_view(db, await store.recent_messages(db, "c1", "dm:1", 10))
    assert [r["content"] for r in rows] == ["今天好累", "（你傳了又收回：好想你喔）", "沒事"]
    assert H.retract_hints([{"role": "assistant", "content": rows[1]["content"]}]) == [H.RETRACT_HINT]
    assert H.retract_hints([{"role": "user", "content": "（你傳了又收回：x）"}]) == []


async def test_report(db, clock):
    ctx, p = env(db, clock)
    await ctx.rel.get("c1", 1)
    text = await p.hesitate_report(make_char(), 1)
    assert "幽靈輸入" in text and "錯字改法" in text


# ------------------------------------------------------------------ 整合後：pipeline 的 _send_bubbles / respond
@needs_pipeline
async def test_send_bubbles_shy_unsend_is_remembered(db, clock):
    ctx, p = env(db, clock)
    p.force_hesitate("c1", 1, "unsend")
    s = Rec()
    sent = await p._send_bubbles(SHY, ["今天好累", "其實我有點想你"], s, CharacterState("c1"), scope="dm:1",
                                 channel_id=500, guild_id=None, user_id=1, reply_to=None, rel=rel())
    assert s.kinds() == ["send", "send", "delete", "send"]
    assert sent == ["今天好累", s.texts()[-1]]
    hist = await p._load_history(SHY, "dm:1", [], "阿明", False)
    assert [h["content"] for h in hist] == ["今天好累", "（你傳了又收回：其實我有點想你）", s.texts()[-1]]
    row = await db.fetchone("SELECT deleted_at FROM messages WHERE content='其實我有點想你'")
    assert row["deleted_at"] is not None


@needs_pipeline
async def test_send_bubbles_guild_reply_to_and_no_unsend(db, clock):
    ctx, p = env(db, clock)
    p.force_hesitate("c1", 1, "unsend")
    s = Rec()
    await p._send_bubbles(SHY, ["好想你喔", "嗯"], s, CharacterState("c1"), scope="ch:500", channel_id=500,
                          guild_id=9, user_id=1, reply_to=77, rel=rel())
    assert s.kinds() == ["send", "send"]
    assert [e[2] for e in s.events if e[0] == "send"] == [77, None]


@needs_pipeline
async def test_send_bubbles_without_rel_unchanged(db, clock, monkeypatch):
    ctx, p = env(db, clock)
    monkeypatch.setattr("companion.pipeline.maybe_typo", lambda *a, **k: ("該檄費了", "該繳費了"))
    s = Rec()
    sent = await p._send_bubbles(SHY, ["該繳費了"], s, CharacterState("c1"), scope="dm:1", channel_id=500,
                                 guild_id=None, user_id=1, reply_to=None)
    assert sent == ["該繳費了"] and s.kinds() == ["send", "edit"]


@needs_pipeline
async def test_respond_ghost_then_no_reply(db, clock):
    ctx, p = env(db, clock)
    ctx.llm.appraisals = [appraisal_json(reply_need="none")]
    p.force_hesitate(SHY.id, 1, "ghost")
    s = Rec()
    await p.respond(SHY, [dm_msg(1, "晚安", created=clock.now())], s)
    assert s.texts() == [] and any(e[0] == "typing" for e in s.events)
    d = await decisions(db)
    assert d.index("ghost_typing") < d.index("no_reply")


@needs_pipeline
async def test_respond_react_ghost_still_reacts(db, clock):
    ctx, p = env(db, clock)
    ctx.llm.appraisals = [appraisal_json(reply_need="react", react_emoji="❤️")]
    p.force_hesitate(SHY.id, 1, "ghost")
    s = Rec()
    await p.respond(SHY, [dm_msg(1, "謝謝你一直陪我", created=clock.now())], s)
    assert s.kinds() == ["react"] and s.events[0][0] == "typing"


@needs_pipeline
async def test_respond_distress_never_ghosts(db, clock):
    ctx, p = env(db, clock, hesitate_rate=100)
    ctx.llm.appraisals = [appraisal_json(reply_need="none", distress_level=0.6)]
    p.force_hesitate(SHY.id, 1, "ghost")
    s = Rec()
    await p.respond(SHY, [dm_msg(1, "嗯", created=clock.now())], s)
    assert s.events == [] and "ghost_typing" not in await decisions(db)
