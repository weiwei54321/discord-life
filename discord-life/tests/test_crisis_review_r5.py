"""危機安全（第五輪審查實測問題）：
1. 110/119 短號不算「已附專線」；模型只寫「打119」也要補 1925/1995
2. 危機輪的主回覆不被預算降級、不受硬上限；非危機被硬上限擋下至少按個表情；群組呼叫依觸發者計個人額度
3. 別的角色的話不觸發危機判斷、關係不記在錨點真人身上；群組專線冷卻 (頻道, 使用者) 不分角色
4. 群組沒 @ 時說「不想活」：插話必定接住並附專線
5. 危機時專線插在第 2 則，出現時間 < 25 秒
6. 危機時氣泡間隔是有形狀的分佈，不會堆在 1.5 秒
7. split_overlong 硬切不切在數字或保護片段中間
"""
from __future__ import annotations

import asyncio
import json
import random
import re

import httpx
import pytest

import companion.pipeline as pl
from companion.behavior.postprocess import split_overlong
from companion.behavior.typing import CRISIS_GAP_MAX, crisis_gap
from companion.llm import LLM, BudgetExceeded
from companion.types import Activity, Appraisal, Msg, Obj

from test_pipeline_flow import CFG, CHAR, FakeSender, decisions, env, msg  # noqa: F401  (env 是 fixture)

REAL = ("台灣可以撥 1925（安心專線）、1995（生命線）或 1980（張老師），也可以找信任的人陪你；"
        "有立即危險請撥 110（報案）或 119（救護）。")
LINE_RE = re.compile(r"(?<!\d)(1925|1995|1980)(?!\d)")
C2 = Obj({**CHAR.raw(), "id": "c2", "name": "阿青"})


@pytest.fixture(autouse=True)
def realcfg(env, monkeypatch):
    monkeypatch.setitem(CFG._d["safety"], "crisis_resources", REAL)
    env.db.c.execute("CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT)")
    yield


class TSender(FakeSender):
    """記下每則送出的時間（假時鐘）；可指定第幾則送出失敗。"""

    def __init__(self, clock, fail_at=None, **kw):
        super().__init__(**kw)
        self.clock, self.times, self.fail_at = clock, [], fail_at

    async def send(self, text, *, reply_to=None):
        if self.fail_at is not None and len(self.sent) == self.fail_at:
            self.fail_at = None
            raise RuntimeError("HTTP 50x")
        self.times.append(self.clock.t)
        return await super().send(text, reply_to=reply_to)


def lines(s):
    return [t for t, _ in s.sent if LINE_RE.search(t)]


def latency(s, t0):
    for (t, _), ts in zip(s.sent, s.times):
        if LINE_RE.search(t):
            return ts - t0
    return None


async def run(env, p, text, script, *, guild=None, author=1, distress=0.2, i=1, char=CHAR, **skw):
    env.llm.script = list(script)
    env.appraisal = Appraisal(reply_need="normal", distress_level=distress)
    s = TSender(env.clock, **skw)
    t0 = env.clock.t
    await p.respond(char, [msg(i, text, guild=guild, author=author, mentioned=guild is not None)], s)
    return s, t0


# ---------------------------------------------------------------- 1. 短號誤判
def test_crisis_numbers_only_hotlines(env):
    p = env.make()
    assert p._crisis_numbers() == [("1925", "安心專線"), ("1995", "生命線"), ("1980", "張老師")]
    assert p._emergency_numbers() == [("110", "報案"), ("119", "救護")]


@pytest.mark.parametrize("t", ["你這次考了110分欸", "我打了119次", "110 分很高", "119號公車", "第110名",
                               "110km/h", "門牌119之1號", "車速 110", "有危險就打119", "快打110", "1980年", "1980 年代"])
def test_short_numbers_not_counted_as_hotline(env, t):
    assert not env.make()._has_crisis_number([t])


@pytest.mark.parametrize("t", ["等等打給1980張老師", "生命線1995", "1925-1995", "可以打 1925"])
def test_hotline_numbers_counted(env, t):
    assert env.make()._has_crisis_number([t])


def test_line_bubble_mentions_emergency_numbers(env):
    line = env.make()._crisis_line_bubble()
    assert "1925 安心專線" in line and "1995 生命線" in line
    assert "110" in line and "119" in line and "。" not in line


async def test_reply_with_110_still_gets_hotline_and_no_false_cooldown(env):
    p = env.make()
    s, _ = await run(env, p, "不想活了，我這次考試只有110分", ["110分也沒關係啦\n我在"], distress=0.8)
    assert len(lines(s)) == 1
    # 只是提到 110 的回覆不會被當成附過專線而開始冷卻：冷卻是從真的送出專線那一刻開始
    assert any("1925" in t for t, _ in s.sent)


async def test_model_writes_only_119_still_appends_hotline(env):
    p = env.make()
    s, _ = await run(env, p, "想死", ["你現在在哪 有危險就打119"], distress=0.8)
    assert len(lines(s)) == 1


async def test_110_reply_does_not_start_cooldown(env):
    """舊版：回覆有「110分」就記成已附專線，5 分鐘後真的危機也不附了。"""
    p = env.make()
    env.appraisal = Appraisal(distress_level=0.8)
    assert p._ensure_crisis_line(CHAR, "dm:1", ["110分還好啦"], env.appraisal, 1) != ["110分還好啦"]


# ---------------------------------------------------------------- 2. 預算
def _llm(cfg, db, clock, handler):
    llm = LLM(cfg, db, clock, transport=httpx.MockTransport(handler))
    llm.backoff_base = 0.001
    return llm


def _body(cost=0.0, text="我在"):
    return {"model": "m", "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": cost}}


async def test_critical_reply_skips_degrade_and_hard_cap(cfg, db, clock):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=_body())
    cfg.raw()["budget"].update({"over_budget_model": "cheap/model", "over_budget_max_tokens": 60})
    llm = _llm(cfg, db, clock, handler)
    daily = cfg.budget.daily_budget_usd
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", daily * 1.1))
    await llm.chat([], purpose="chat", params={"max_tokens": 250}, critical=True)
    assert seen[-1]["max_tokens"] == 250 and seen[-1]["model"] != "cheap/model"
    await llm.chat([], purpose="chat", params={"max_tokens": 250})
    assert seen[-1]["max_tokens"] == 60                           # 非危機照樣降級
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", daily * 5))
    with pytest.raises(BudgetExceeded):
        await llm.chat([], purpose="chat")
    r = await llm.chat([], purpose="chat", params={"max_tokens": 250}, critical=True)   # 危機不受硬上限
    assert r.text == "我在" and seen[-1]["max_tokens"] == 250
    assert await llm.budget_mode("chat", critical=True) == "ok"


async def test_group_call_counts_against_trigger_user(cfg, db, clock):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=_body(cost=0.06))
    cfg.raw()["budget"].update({"per_user_daily_usd": 0.1, "over_budget_max_tokens": 40})
    llm = _llm(cfg, db, clock, handler)
    for _ in range(2):
        await llm.chat([], purpose="chat", session_id="c1:ch:9", user_id=7, params={"max_tokens": 200})
    assert abs(await llm.user_today_cost(7) - 0.12) < 1e-9
    await llm.chat([], purpose="chat", session_id="c1:ch:9", user_id=7, params={"max_tokens": 200})
    assert seen[-1]["max_tokens"] == 40                           # 群組裡狂刷的人也會碰到個人上限
    await llm.chat([], purpose="chat", session_id="c1:ch:9", user_id=8, params={"max_tokens": 200})
    assert seen[-1]["max_tokens"] == 200                          # 同頻道其他人不受影響


async def test_pipeline_passes_critical_and_user_in_crisis(env):
    p = env.make()
    await run(env, p, "我不想活了", ["我在"], guild=9, author=1, distress=0.8)
    call = [c for c in env.llm.calls if c["purpose"] == "chat"][-1]
    assert call["critical"] is True and call["user_id"] == 1
    await run(env, p, "今天好熱", ["對啊"], guild=9, author=1, distress=0.0, i=2)
    call = [c for c in env.llm.calls if c["purpose"] == "chat"][-1]
    assert call["critical"] is False and call["user_id"] == 1


async def test_crisis_keyword_alone_marks_call_critical(env):
    """評估給低分，但關鍵字命中（保底拉到 0.7）→ 一樣是危機輪。"""
    p = env.make()
    await run(env, p, "我真的不想活了", ["我在"], distress=0.1)
    call = [c for c in env.llm.calls if c["purpose"] == "chat"][-1]
    # 測試替身的 appraise 不套關鍵字保底，pipeline 自己會再保一次
    assert call["critical"] is True


class _BudgetLLM:
    """主回覆一律丟 BudgetExceeded（硬上限）。"""

    def __init__(self):
        self.calls = []

    async def chat(self, messages, *, purpose, **kw):
        self.calls.append(purpose)
        raise BudgetExceeded("hard cap")

    async def today_cost(self):
        return 0.0


async def test_hard_cap_non_crisis_reacts_instead_of_silence(env):
    env.llm = _BudgetLLM()
    p = env.make()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.0)
    s = TSender(env.clock)
    await p.respond(CHAR, [msg(3, "今天好熱")], s)
    assert s.sent == [] and len(s.reacts) == 1 and s.reacts[0][0] == 3
    assert "budget_react" in await decisions(env)


async def test_llm_failure_in_crisis_still_sends_hotline(env):
    env.llm = _BudgetLLM()
    p = env.make()
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.9)
    s = TSender(env.clock)
    await p.respond(CHAR, [msg(3, "我不想活了")], s)
    assert len(lines(s)) == 1
    assert "crisis_line_only" in await decisions(env)


# ---------------------------------------------------------------- 3. 別的角色的話、兩個角色
async def _peer_setup(env, monkeypatch, peer_text):
    p = env.make()
    p.ctx.bot_ids = {999: "c2"}
    monkeypatch.setattr(pl.decide, "chime_in_probability", lambda *a, **k: 1.0)
    monkeypatch.setattr(type(p), "_yes_prob", staticmethod(lambda res: 1.0))
    ins = ("INSERT INTO messages(character_id,guild_id,channel_id,author_id,role,content,discord_msg_id,created_at,"
           "scope_key,author_name) VALUES('c1',9,500,?,'user',?,?,?,'ch:500',?)")
    await env.db.execute(ins, (1, "今天考試好難", 1, env.clock.t, "阿明"))
    await env.db.execute(ins, (999, peer_text, 2, env.clock.t, "阿青"))
    pm = Msg(discord_id=2, channel_id=500, guild_id=9, author_id=999, author_name="阿青", content=peer_text,
             created_at=0.0, is_dm=False, mentioned=False)
    return p, pm


async def test_peer_crisis_words_do_not_trigger_hotline(env, monkeypatch):
    p, pm = await _peer_setup(env, monkeypatch, "那部電影主角最後跳樓欸")
    env.llm.script = ["Y", "欸真的假的"]
    before = env.rel.interactions
    s = TSender(env.clock)
    await p.maybe_chime_in(CHAR, [pm], s)
    assert [t for t, _ in s.sent] == ["欸真的假的"]
    assert lines(s) == [] and not p.__dict__.get("_crisis_line_at")     # 也沒記在阿明頭上的冷卻
    assert env.rel.interactions == before                               # 別的角色的話不記到阿明的關係
    assert all(n[0] != 1 for n in env.mem.notes)
    chat = [c for c in env.llm.calls if c["purpose"] == "chat"][-1]
    assert chat["critical"] is False


async def test_peer_suppression_does_not_leak(env, monkeypatch):
    """插話結束後，同一個 pipeline 的一般回覆照樣有關鍵字保底。"""
    p, pm = await _peer_setup(env, monkeypatch, "那部電影主角最後跳樓欸")
    env.llm.script = ["Y", "欸真的假的"]
    await p.maybe_chime_in(CHAR, [pm], TSender(env.clock))
    s, _ = await run(env, p, "我真的不想活了", ["我在"], distress=0.1, i=30)
    assert len(lines(s)) == 1


def test_group_line_key_not_per_character():
    assert pl.Pipeline._line_key("c1", "ch:500", 1) == pl.Pipeline._line_key("c2", "ch:500", 1)
    assert pl.Pipeline._line_key("c1", "ch:500", 1) != pl.Pipeline._line_key("c1", "ch:500", 2)
    assert pl.Pipeline._line_key("c1", "dm:1", 1) != pl.Pipeline._line_key("c2", "dm:1", 1)


async def test_two_characters_mentioned_only_one_hotline(env):
    p = env.make()
    s1, _ = await run(env, p, "@小雨 @阿青 我不想活了", ["我在"], guild=9, distress=0.8)
    s2, _ = await run(env, p, "@小雨 @阿青 我不想活了", ["我也在"], guild=9, distress=0.8, char=C2)
    assert len(lines(s1)) + len(lines(s2)) == 1
    env.clock.t += 31 * 60                                              # 冷卻過了才會再附
    s3, _ = await run(env, p, "@阿青 還是想死", ["嗯"], guild=9, distress=0.8, char=C2, i=3)
    assert len(lines(s3)) == 1


async def test_two_characters_concurrent_only_one_hotline(env):
    """兩個角色同時在生成（都還沒送出）：第二個看到第一個已排了專線，不重複附。"""
    p = env.make()
    ap = Appraisal(distress_level=0.8)
    a = p._ensure_crisis_line(CHAR, "ch:500", ["我在"], ap, 1)
    b = p._ensure_crisis_line(C2, "ch:500", ["我也在"], ap, 1)
    assert sum(bool(LINE_RE.search(x)) for x in a + b) == 1
    # 第一個送失敗、記成待補發 → 佔位放掉，下一輪任何角色都可以補
    p._mark_line_owed(p._line_key("c1", "ch:500", 1))
    c = p._ensure_crisis_line(C2, "ch:500", ["嗯"], Appraisal(), 1)
    assert any(LINE_RE.search(x) for x in c)


async def test_old_group_owed_key_migrated(env):
    p = env.make()
    await env.db.execute("INSERT INTO kv(key,value) VALUES(?,?)",
                         ("crisis_owed:" + json.dumps(["c1", "ch:500", 1]), "1"))
    assert await p._load_owed_lines() == 1
    assert ("ch:500", 1) in p._crisis_line_owed


# ---------------------------------------------------------------- 4. 群組沒 @ 的危機訊息
async def test_group_no_mention_crisis_always_caught(env):
    hits = 0
    for k in range(50):
        p = env.make(100 + k)
        env.llm.script = ["N"] * 3 + ["嗯"] * 3
        s = TSender(env.clock)
        await p.maybe_chime_in(CHAR, [msg(60 + k, "我不想活了", guild=9, author=1 + k)], s)
        hits += bool(lines(s))
        env.clock.t += 3600
    assert hits == 50


async def test_group_no_mention_crisis_caught_while_sleeping(env):
    env.sched.act = Activity("sleep", 0.0, 0, "idle", wake_at=env.clock.now() + 7200, label="在睡覺")
    p = env.make()
    env.llm.script = ["我在"]
    s = TSender(env.clock)
    await p.maybe_chime_in(CHAR, [msg(1, "好想死", guild=9)], s)
    assert len(lines(s)) == 1 and "chime_crisis" in await decisions(env)


async def test_group_crisis_chime_respects_cooldown_and_single_catcher(env, monkeypatch):
    monkeypatch.setattr(pl.decide, "chime_in_probability", lambda *a, **k: 0.0)
    p = env.make()
    env.llm.script = ["我在"]
    s1 = TSender(env.clock)
    await p.maybe_chime_in(CHAR, [msg(1, "不想活了", guild=9)], s1)
    assert len(lines(s1)) == 1
    # 另一個角色同時收到同一則：不搶著接（第一個已經在陪），走一般插話關卡（這裡機率 0 → 不插）
    s2 = TSender(env.clock)
    assert await p.maybe_chime_in(C2, [msg(1, "不想活了", guild=9)], s2) is False
    assert s2.sent == []
    # 同一個角色、同一個人 5 分鐘後又說：照樣接住，但專線在冷卻內不重複
    env.clock.t += 300
    env.llm.script = ["嗯 我在"]
    s3 = TSender(env.clock)
    await p.maybe_chime_in(CHAR, [msg(2, "真的不想活", guild=9)], s3)
    assert s3.sent and lines(s3) == []


async def test_group_crisis_to_other_character_not_hijacked(env, monkeypatch):
    """那句是在跟別的角色講（@ 阿青）：交給阿青，小雨不搶著插話。"""
    monkeypatch.setattr(pl.decide, "chime_in_probability", lambda *a, **k: 0.0)
    p = env.make()
    s = TSender(env.clock)
    await p.maybe_chime_in(CHAR, [msg(1, "@阿青 我不想活了", guild=9, talking_to="c2")], s)
    assert s.sent == []


# ---------------------------------------------------------------- 5. 專線位置與時間
def test_line_inserted_as_second_bubble(env):
    p = env.make()
    ap = Appraisal(distress_level=0.8)
    out = p._ensure_crisis_line(CHAR, "dm:1", ["一", "二", "三"], ap, 1)
    assert LINE_RE.search(out[1]) and out[0] == "一" and out[2:] == ["二", "三"]
    out1 = p._ensure_crisis_line(CHAR, "dm:2", ["只有一則"], ap, 2)
    assert out1[0] == "只有一則" and LINE_RE.search(out1[1])
    assert LINE_RE.search(p._ensure_crisis_line(CHAR, "dm:3", [], ap, 3)[0])


@pytest.mark.parametrize("nb", [3, 5, 8])
async def test_line_latency_under_25s(env, nb):
    p = env.make(nb)
    txt = "\n".join(f"第{k}句話我在這裡陪你" for k in range(nb))
    s, t0 = await run(env, p, "我不想活了", [txt], distress=0.9, author=10 + nb, i=nb)
    assert latency(s, t0) is not None and latency(s, t0) < 25.0


async def test_line_latency_distribution(env):
    worst = 0.0
    for seed in range(60):
        p = env.make(rng=random.Random(seed))
        env.appraisal = Appraisal(reply_need="deep", distress_level=0.9)
        env.llm.script = ["\n".join("我知道你現在真的很痛苦我一直都在這裡陪著你" for _ in range(6))]
        s, t0 = TSender(env.clock), env.clock.t
        await p.respond(CHAR, [msg(seed, "我不想活了", author=1000 + seed)], s)
        lat = latency(s, t0)
        assert lat is not None
        worst = max(worst, lat)
        env.clock.t += 4000
    assert worst < 25.0


async def test_interrupt_after_first_bubble_owes_line(env):
    p = env.make()
    s, _ = await run(env, p, "不想活了", ["嗯\n我在\n慢慢說"], distress=0.8, interrupt_after=1)
    assert lines(s) == []
    await asyncio.sleep(0)
    s2, _ = await run(env, p, "嗯", ["好"], distress=0.0, i=80)
    assert len(lines(s2)) == 1


# ---------------------------------------------------------------- 6. 危機氣泡間隔
def test_crisis_gap_has_shape():
    rng = random.Random(3)
    xs = [crisis_gap(rng) for _ in range(5000)]
    assert all(0.15 <= x <= CRISIS_GAP_MAX for x in xs)
    assert sum(x == CRISIS_GAP_MAX for x in xs) / len(xs) < 0.01     # 舊版約 14.67% 剛好等於 1.5
    xs.sort()
    assert 0.45 < xs[len(xs) // 2] < 0.75


async def test_send_bubbles_crisis_gaps_not_clamped(env):
    p = env.make()
    gaps = []
    orig = pl.crisis_gap

    def spy(rng):
        g = orig(rng)
        gaps.append(g)
        return g
    pl.crisis_gap = spy
    try:
        for k in range(40):
            await run(env, p, "我不想活了", ["一\n二\n三\n四"], distress=0.9, author=200 + k, i=k)
            env.clock.t += 4000
    finally:
        pl.crisis_gap = orig
    assert gaps and sum(g == CRISIS_GAP_MAX for g in gaps) / len(gaps) < 0.05


# ---------------------------------------------------------------- 7. split_overlong
@pytest.mark.parametrize("s", ["我" * 1899 + "1925安心專線", "我" * 1898 + " 1925 安心專線",
                               "我，" * 949 + "x可以打1925", "我" * 1897 + "安心專線好", "我" * 1898 + "0912345678"])
def test_split_overlong_keeps_numbers_and_protected(s):
    parts = split_overlong([s])
    assert "".join(parts).replace(" ", "") == s.replace(" ", "")
    assert all(len(x) <= 2000 for x in parts)
    for a, b in zip(parts, parts[1:]):
        assert not (a[-1].isdigit() and b[0].isdigit())
    assert any("1925" in x for x in parts) or "1925" not in s
    assert any("安心專線" in x for x in parts) or "安心專線" not in s


async def test_long_model_reply_line_number_intact(env):
    p = env.make()
    s, _ = await run(env, p, "不想活了", ["我" * 1899 + "1925安心專線"], distress=0.8)
    assert all(not re.search(r"(?<!\d)(1|19|192)$", t) for t, _ in s.sent)
    assert any("1925安心專線" in t for t, _ in s.sent)
