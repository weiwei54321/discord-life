"""人生進程（lifepath）：頻率、JSON 驗證、禁止事項、大轉折門檻、預算、失敗、注入長度、決定性、年紀與生日。"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest

from companion.config import load_characters
from companion.llm import LLM, BudgetExceeded
from companion.state import lifepath as L
from companion.types import Obj
from tests.conftest import FakeClock

TZ = ZoneInfo("Asia/Taipei")
DAY = 86400.0


def ts(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp()


START = ts("2026-12-24T12:00")


@pytest.fixture
def chars(cfg):
    return load_characters(cfg)


def small(i: int, **kw) -> dict:
    d = {"step": f"整理了第{i}版履歷草稿", "stage": "", "major": False, "left_school": False,
         "mood": 0.1, "new_worry": False, "worry": ""}
    d.update(kw)
    return d


class SeqLLM:
    """依序回傳預先設定的結果；元素是 Exception 就丟出。"""

    def __init__(self, items=None, default=None):
        self.items = list(items or [])
        self.default = default
        self.calls = []

    async def chat_json(self, messages, schema, **kw):
        self.calls.append((messages, kw))
        it = self.items.pop(0) if self.items else (self.default(len(self.calls)) if self.default else small(len(self.calls)))
        if isinstance(it, BaseException):
            raise it
        return it


def mk(db, clock, cfg, llm, seed=1, **kw):
    return L.LifePath(db, llm, clock, cfg, seed=seed, **kw)


async def due(lp, char, clock):
    st = await lp.load(char)
    clock.t = max(clock.t, st["next_at"])
    return await lp.tick(char)


# ---------------------------------------------------------------------- 頻率
async def test_frequency_two_to_four_weeks(db, cfg, chars):
    clock = FakeClock(START)
    llm = SeqLLM()
    lp = mk(db, clock, cfg, llm)
    char = chars["xiaoyu"]
    times = []
    for _ in range(365):
        if await lp.tick(char) == "advanced":
            times.append(clock.t)
        clock.advance(DAY)
    gaps = [(b - a) / DAY for a, b in zip(times, times[1:])]
    assert 12 <= len(llm.calls) <= 26
    assert all(14 - 1 <= g <= 28 + 1 for g in gaps)
    assert len(set(round(g) for g in gaps)) > 3          # 有抖動，不是固定間隔
    first = (await lp.load(char))["created_at"]
    assert times[0] - first >= 14 * DAY - 1               # 第一次也要等 2–4 週


async def test_not_due_does_not_call(db, cfg, chars):
    clock = FakeClock(START)
    llm = SeqLLM()
    lp = mk(db, clock, cfg, llm)
    assert await lp.tick(chars["boyu"]) == "not_due"
    assert llm.calls == []


# ---------------------------------------------------------------------- JSON 驗證
@pytest.mark.parametrize("bad", [
    "not a dict", [], {"step": 123, "stage": "", "major": False, "left_school": False, "mood": 0, "new_worry": False, "worry": ""},
    small(1, step="短"), small(1, step="投" * 30), small(1, stage="很" * 20), small(1, major="yes"),
    small(1, mood="0.1"), small(1, new_worry=True, worry="很" * 25), small(1, step="投了<@123>履歷"),
])
async def test_invalid_json_does_nothing(db, cfg, chars, bad):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([bad]))
    char = chars["xiaoyu"]
    r = await due(lp, char, clock)
    assert r.startswith("reject:")
    st = await lp.load(char)
    assert st["steps"] == [] and st["stage"] == L.spec(char)["stage"]
    assert st["next_at"] - clock.t == pytest.approx(7 * DAY)   # 幾天後再試


@pytest.mark.parametrize("step", ["爸爸住院了要回去照顧", "決定搬去日本打工度假", "想跟你借錢周轉一下", "開始想跟大家斷聯",
                                  "被診斷出重病", "準備移民加拿大", "開了斗內連結"])
async def test_forbidden_blocked(db, cfg, chars, step):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([small(1, step=step)]))
    assert await due(lp, chars["yiheng"], clock) == "reject:forbid"
    assert (await lp.load(chars["yiheng"]))["steps"] == []


async def test_character_forbid_blocked(db, cfg, chars):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([small(1, step="跟老闆說想要休學")]))
    assert await due(lp, chars["boyu"], clock) == "reject:forbid_char"


async def test_small_step_cannot_be_a_big_jump(db, cfg, chars):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([small(1, step="論文口試通過，畢業了")]))
    assert await due(lp, chars["boyu"], clock) == "reject:too_big"


async def test_grade_not_allowed_in_stage(db, cfg, chars):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([small(1, stage="大三，在找實習")]))
    assert await due(lp, chars["ahqing"], clock) == "reject:grade_in_stage"


# ---------------------------------------------------------------------- 大轉折門檻
def big(stage="遊戲公司美術", step="收到遊戲公司的正式錄用"):
    return {"step": step, "stage": stage, "major": True, "left_school": False, "mood": 0.3,
            "new_worry": False, "worry": ""}


async def test_major_gate_steps_days_and_year_cap(db, cfg, chars):
    clock = FakeClock(START)
    char = chars["xiaoyu"]
    llm = SeqLLM()
    lp = mk(db, clock, cfg, llm)
    # 一開始就想大轉折 → 小步不夠
    llm.items = [big()]
    assert await due(lp, char, clock) == "reject:major_gate:steps"
    # 補三小步（間隔 2–4 週，總共不到 60 天）
    for i in range(3):
        llm.items = [small(i)]
        assert await due(lp, char, clock) == "advanced"
    st = await lp.load(char)
    assert clock.t - st["steps"][0]["at"] <= 56 * DAY
    clock.t = st["next_at"] = st["steps"][0]["at"] + 59 * DAY
    llm.items = [big()]
    assert await lp.tick(char) == "reject:major_gate:days"
    clock.t = st["next_at"] = st["steps"][0]["at"] + 60 * DAY
    llm.items = [big()]
    assert await due(lp, char, clock) == "advanced"
    st = await lp.load(char)
    assert st["stage"] == "遊戲公司美術" and st["last_major_at"] == clock.t and st["steps"][-1]["major"]
    # 大轉折之後要重新累積
    llm.items = [big("遊戲公司資深美術", "升上小組長")]
    assert await due(lp, char, clock) == "reject:major_gate:steps"
    # 第二次大轉折
    for i in range(3):
        llm.items = [small(10 + i)]
        await due(lp, char, clock)
    clock.advance(61 * DAY)
    st["next_at"] = clock.t
    llm.items = [big("遊戲公司正職美術", "通過試用期轉正")]
    assert await due(lp, char, clock) == "advanced"
    # 第三次：一年內已兩次 → 擋
    for i in range(3):
        llm.items = [small(20 + i)]
        await due(lp, char, clock)
    clock.advance(61 * DAY)
    st["next_at"] = clock.t
    majors = [s for s in st["steps"] if s["major"]]
    assert clock.t - majors[0]["at"] < 365 * DAY
    llm.items = [big("遊戲公司主美", "被提拔當主美")]
    assert await due(lp, char, clock) == "reject:major_gate:year_cap"


def test_major_gate_pure():
    st = dict(L.DEFAULTS)
    now = START
    steps = [{"at": now - 70 * DAY, "major": False}, {"at": now - 40 * DAY, "major": False},
             {"at": now - 10 * DAY, "major": False}]
    assert L.major_gate({"steps": steps}, now, st) == (True, "")
    assert L.major_gate({"steps": steps[1:]}, now, st)[1] == "steps"
    assert L.major_gate({"steps": steps}, now - 15 * DAY, st)[1] == "days"


async def test_graduation_needs_right_grade(db, cfg, chars):
    """阿晴大三不能直接畢業（還不到大四）。"""
    char = chars["ahqing"]
    sp = L.spec(char)
    state = {"stage": sp["stage"], "steps": [{"at": START - (90 - i * 20) * DAY, "step": f"s{i}", "major": False}
                                             for i in range(3)]}
    out = {"step": "拿到畢業證書", "stage": "剛畢業找工作", "major": True, "left_school": True,
           "mood": 0.2, "new_worry": False, "worry": ""}
    assert L.validate(out, sp, state, START, dict(L.DEFAULTS), L.local_date(char, START)) == (None, "too_early")
    later = ts("2028-06-20T12:00")
    for s in state["steps"]:
        s["at"] += later - START
    res, why = L.validate(out, sp, state, later, dict(L.DEFAULTS), L.local_date(char, later))
    assert why == "" and res["left_school"] and res["major"]


# ---------------------------------------------------------------------- 預算、失敗、危機
async def test_budget_exceeded_skips(db, cfg, chars):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([BudgetExceeded("over")]))
    char = chars["boyu"]
    assert await due(lp, char, clock) == "skip:budget"
    st = await lp.load(char)
    assert st["steps"] == [] and st["next_at"] == pytest.approx(clock.t + DAY)


async def test_real_llm_budget_blocks_before_network(db, cfg, chars):
    """走真的 LLM.budget_mode：今天已花超過每日預算 → lifepath 這種背景呼叫被擋，不會連網、不會壞。"""
    clock = FakeClock(START)

    def handler(request):
        raise AssertionError("不應該連網")

    llm = LLM(cfg, db, clock, transport=httpx.MockTransport(handler))
    lp = mk(db, clock, cfg, llm)
    char = chars["boyu"]
    clock.t = (await lp.load(char))["next_at"]
    await db.execute("INSERT INTO usage_log(ts,character_id,purpose,model,prompt_tokens,completion_tokens,cost) "
                     "VALUES(?,?,?,?,?,?,?)", (clock.t - 60, "x", "chat", "m", 1, 1, 10.0))
    try:
        assert await lp.tick(char) == "skip:budget"
    finally:
        await llm.aclose()
    assert (await lp.load(char))["steps"] == []


@pytest.mark.parametrize("err", [RuntimeError("boom"), ValueError("bad json"), TimeoutError()])
async def test_llm_failure_does_nothing(db, cfg, chars, err):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([err]))
    char = chars["yunjie"]
    assert await due(lp, char, clock) == "skip:llm_error"
    st = await lp.load(char)
    assert st["steps"] == [] and st["next_at"] > clock.t


async def test_crisis_blocks_everything(db, cfg, chars):
    clock = FakeClock(START)
    llm = SeqLLM()
    lp = mk(db, clock, cfg, llm)
    char = chars["yiheng"]
    st = await lp.load(char)
    clock.t = st["next_at"]
    await db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", ("slipcrisis:xiaoyu:42", str(clock.t - 3600)))
    assert await lp.tick(char) == "skip:crisis"
    assert llm.calls == [] and (await lp.load(char))["steps"] == []
    assert await lp.tick(char) == "not_due"                 # 兩天後再看
    clock.advance(4 * DAY)                                  # 72 小時後才恢復
    assert await lp.tick(char) == "advanced"


async def test_module_tick_swallows_errors_and_respects_switch(db, cfg, chars):
    clock = FakeClock(START)
    ctx = SimpleNamespace(db=db, llm=SeqLLM([RuntimeError("x")]), clock=clock, cfg=cfg, seed=3, paused=False)
    assert await L.tick(ctx, chars["boyu"]) == "not_due"
    clock.advance(40 * DAY)
    assert await L.tick(ctx, chars["boyu"]) == "skip:llm_error"
    assert await L.tick(SimpleNamespace(cfg=cfg), Obj({"id": "nobody"})) == "disabled"
    off = Obj({**cfg.raw(), "lifepath": {"enabled": False}})
    assert await L.tick(SimpleNamespace(cfg=off, db=db), chars["boyu"]) == "disabled"
    bad = SimpleNamespace(cfg=cfg)                          # 缺 db/llm：不能丟例外
    assert await L.tick(bad, chars["boyu"]) == "error"


async def test_paused_skips(db, cfg, chars):
    clock = FakeClock(START)
    llm = SeqLLM()
    lp = mk(db, clock, cfg, llm)
    st = await lp.load(chars["boyu"])
    clock.t = st["next_at"]
    assert await lp.tick(chars["boyu"], paused=True) == "skip:paused"
    assert llm.calls == []


async def test_mood_impact_applied(db, cfg, chars):
    clock = FakeClock(START)
    hits = []

    class Eng:
        async def apply_impact(self, char, v, i, energy_cost=0.0):
            hits.append((v, i))

    lp = mk(db, clock, cfg, SeqLLM([small(1, mood=-0.3)]), state_engine=Eng())
    assert await due(lp, chars["boyu"], clock) == "advanced"
    assert hits == [(-1.0, pytest.approx(0.4))]


async def test_history_persisted_and_reloaded(db, cfg, chars):
    clock = FakeClock(START)
    lp = mk(db, clock, cfg, SeqLLM([small(1, new_worry=True, worry="面試會不會上")]))
    char = chars["xiaoyu"]
    assert await due(lp, char, clock) == "advanced"
    lp2 = mk(db, clock, cfg, SeqLLM())
    st = await lp2.load(char)
    assert st["steps"][0]["step"] == "整理了第1版履歷草稿" and st["worry"] == "面試會不會上"
    row = await db.fetchone("SELECT value FROM kv WHERE key=?", ("lifepath:xiaoyu",))
    assert json.loads(row["value"])["calls"] == 1


async def test_prompt_contains_context_and_gate(db, cfg, chars):
    clock = FakeClock(START)
    llm = SeqLLM()
    lp = mk(db, clock, cfg, llm)
    await due(lp, chars["boyu"], clock)
    sys_msg, user_msg = llm.calls[0][0][0]["content"], llm.calls[0][0][1]["content"]
    assert "只輸出 JSON" in sys_msg and "休學" in sys_msg
    assert "年紀：24歲" in user_msg and "碩二" in user_msg and "「不可以」發生大轉折" in user_msg
    assert llm.calls[0][1]["purpose"] == "lifepath"


# ---------------------------------------------------------------------- 注入
def worst_state(char, now):
    return {"stage": "很" * L.STAGE_MAX, "last_major_at": now - DAY, "left_school": False,
            "steps": [{"at": now - 5 * DAY, "step": "投" * L.STEP_MAX}], "worry": "怕" * L.WORRY_MAX, "worry_at": now}


def test_injection_within_60_tokens(chars):
    for char in chars.values():
        sp = L.spec(char)
        m, d = sp["birthday"]
        for day in range(-3, 400, 7):
            now = START + day * DAY
            for st in (None, worst_state(char, now), {"stage": sp["stage"], "steps": []}):
                line = L.prompt_line(char, now, st)
                assert L.est_tokens(line) <= L.MAX_PROMPT_TOKENS, line
        bday = ts(f"2027-{m:02d}-{d:02d}T10:00")
        line = L.prompt_line(char, bday, worst_state(char, bday))
        assert "今天是你生日" in line and L.est_tokens(line) <= 60


def test_injection_mentions_recent_step_naturally(chars):
    char = chars["boyu"]
    st = {"stage": "資工所碩士生，趕論文", "steps": [{"at": START - 8 * DAY, "step": "終於去面試替代役"}]}
    line = L.prompt_line(char, START, st)
    assert "上禮拜終於去面試替代役" in line and "聊近況可自然提起" in line
    st["last_major_at"] = START - 2 * DAY
    st["stage"] = "替代役，在新竹上班"
    assert "這是你現在的生活：替代役，在新竹上班" in L.prompt_line(char, START, st)


def test_life_mixin_news_line_includes_lifepath(cfg, chars):
    from companion.behavior.life import LifeMixin

    class P(LifeMixin):
        def __init__(self, ctx):
            self.ctx = ctx

        def _tz(self, char):
            return "Asia/Taipei"

    ctx = SimpleNamespace(cfg=cfg, clock=FakeClock(START), news=None)
    assert P(ctx)._news_line(chars["ahqing"]) == "你今年21歲。"      # 還沒讀進度：只給年紀
    lp = L.LifePath(None, None, ctx.clock, cfg)
    lp._cache["ahqing"] = {"stage": "企管系學生，畢業後去向未定", "steps": []}
    ctx.lifepath = lp
    assert P(ctx)._news_line(chars["ahqing"]) == "你今年21歲，大三。近況：企管系學生，畢業後去向未定。"
    off = Obj({**cfg.raw(), "lifepath": {"enabled": False}})
    ctx2 = SimpleNamespace(cfg=off, clock=FakeClock(START), news=None)
    assert P(ctx2)._news_line(chars["ahqing"]).startswith("你今年21歲，大三。近況：")   # 關掉時照 yaml


# ---------------------------------------------------------------------- 年紀、年級、生日
def test_age_increments_across_birthday(chars):
    expect = {"ahqing": 21, "boyu": 24, "xiaoyu": 26, "yiheng": 29, "yunjie": 32}
    for cid, age in expect.items():
        sp = L.spec(chars[cid])
        assert L.age_on(sp, L.local_date(chars[cid], START)) == age
        m, d = sp["birthday"]
        eve, day = ts(f"2027-{m:02d}-{d:02d}T23:00") - DAY, ts(f"2027-{m:02d}-{d:02d}T00:30")
        assert L.age_on(sp, L.local_date(chars[cid], eve)) == age
        assert L.age_on(sp, L.local_date(chars[cid], day)) == age + 1
        assert f"你今年{age + 1}歲" in L.prompt_line(chars[cid], day, None)


def test_birthdays_spread_and_avoid_lunar_new_year(chars):
    bdays = [L.spec(c)["birthday"] for c in chars.values()]
    assert len(set(m for m, _ in bdays)) == len(bdays)
    assert all(m not in (1, 2) for m, _ in bdays)


def test_birthday_hints(chars):
    char = chars["ahqing"]          # 05-17，很期待
    assert "今天是你生日" in L.prompt_line(char, ts("2027-05-17T12:00"), None)
    assert "別主動討祝福或禮物" in L.prompt_line(char, ts("2027-05-17T12:00"), None)
    pre = L.prompt_line(char, ts("2027-05-15T12:00"), None)
    assert "再2天生日" in pre and "很期待" in pre and "不用主動提" in pre
    assert "生日" not in L.prompt_line(char, ts("2027-05-10T12:00"), None)
    assert "生日" not in L.prompt_line(char, ts("2027-05-18T12:00"), None)


def test_grade_follows_school_year(chars):
    sp = L.spec(chars["ahqing"])
    assert L.grade_on(sp, L.local_date(chars["ahqing"], START)) == "大三"
    assert L.grade_on(sp, L.local_date(chars["ahqing"], ts("2027-08-31T12:00"))) == "大三"
    assert L.grade_on(sp, L.local_date(chars["ahqing"], ts("2027-09-01T12:00"))) == "大四"
    assert L.grade_on(sp, L.local_date(chars["ahqing"], ts("2027-09-01T12:00")), left_school=True) == ""
    sb = L.spec(chars["boyu"])
    assert L.grade_on(sb, L.local_date(chars["boyu"], ts("2027-09-02T12:00"))) == "碩三（延畢中）"
    assert L.spec(chars["xiaoyu"])["school"] is None


_AGE = re.compile(r"(\d+)\s*歲(?!那年)")


def test_no_contradictory_age_numbers(chars):
    """identity 不再寫死現在的歲數；整份「設定＋注入」裡現在的年紀只有一個數字。"""
    for char in chars.values():
        ident = str(char.get("identity"))
        assert not _AGE.findall(ident), (char.id, _AGE.findall(ident))
        assert not re.search(r"[大碩][一二三四]", ident.split("（")[0]), char.id   # 年級也不寫死
        for day in (0, 100, 200, 300, 365, 500):
            now = START + day * DAY
            blob = ident + "\n" + L.prompt_line(char, now, {"stage": L.spec(char)["stage"], "steps": []})
            ages = set(_AGE.findall(blob))
            assert len(ages) == 1, (char.id, ages)


def test_age_and_line_deterministic(chars):
    for char in chars.values():
        assert L.prompt_line(char, START, None) == L.prompt_line(char, START, None)


# ---------------------------------------------------------------------- 決定性與一年模擬
class SimLLM:
    """模擬用的假模型：看提示裡能不能大轉折，決定提小步或大轉折（用自己的種子，決定性）。"""

    BIG = {"ahqing": [("確定要走行銷", False), ("社會新鮮人，行銷助理", True)],
           "boyu": [("口試完在改論文", False), ("研發替代役，在新竹", True)],
           "xiaoyu": [("遊戲公司試用期美術", False), ("遊戲公司正職美術", False)],
           "yiheng": [("新竹工程師，假日回台北", False), ("新竹工程師，學做便當", False)],
           "yunjie": [("店長，請了一個兼職", False), ("店長，開了烘焙課", False)]}

    def __init__(self, seed=0):
        self.seed = seed
        self.calls = 0

    async def chat_json(self, messages, schema, **kw):
        self.calls += 1
        cid = kw["character_id"]
        user = messages[1]["content"]
        rng = random.Random(f"sim:{self.seed}:{cid}:{self.calls}")
        cur = re.search(r"現在的人生階段：(.*)", user).group(1)
        if "「可以」發生大轉折" in user and rng.random() < 0.5:
            opts = [o for o in self.BIG[cid] if o[0] != cur]
            idx = 0 if cur not in [o[0] for o in self.BIG[cid]] else len(self.BIG[cid]) - len(opts)
            stage, school = (opts[0] if idx == 0 else opts[-1]) if opts else (cur, False)
            if school and "這次還不能畢業" not in user or not school:
                return {"step": "人生換了一個階段", "stage": stage, "major": True, "left_school": school,
                        "mood": 0.2, "new_worry": False, "worry": ""}
        if rng.random() < 0.1:                 # 偶爾亂來：禁止事項／不合法
            return {"step": "要搬去國外", "stage": cur, "major": False, "left_school": False, "mood": 0,
                    "new_worry": False, "worry": ""}
        return {"step": f"往前推了一小步（第{self.calls}次）", "stage": cur, "major": False, "left_school": False,
                "mood": round(rng.uniform(-0.2, 0.3), 2), "new_worry": rng.random() < 0.3, "worry": "有點緊張"}


async def simulate_year(db, cfg, chars, seed=7):
    clock = FakeClock(START)
    llm = SimLLM(seed)
    lp = L.LifePath(db, llm, clock, cfg, seed=seed)
    for _ in range(365 * 4):                    # 每 6 小時 tick 一次
        for c in chars.values():
            await lp.tick(c)
        clock.advance(DAY / 4)
    out = {}
    for c in chars.values():
        st = await lp.load(c)
        out[c.id] = {"steps": len(st["steps"]), "majors": sum(1 for s in st["steps"] if s["major"]),
                     "calls": st["calls"], "stage": st["stage"], "left_school": st.get("left_school", False),
                     "history": [(round(s["at"]), s["step"], s["stage"]) for s in st["steps"]]}
    return out


async def test_year_simulation(db, cfg, chars, capsys):
    res = await simulate_year(db, cfg, chars)
    for cid, r in res.items():
        assert 12 <= r["calls"] <= 26, (cid, r["calls"])
        assert r["majors"] <= 2, cid
        assert r["steps"] >= 8, cid
        steps = r["history"]
        majors = [i for i, s in enumerate(steps) if s[1] == "人生換了一個階段"]
        for i in majors:                         # 每個大轉折前都有 ≥3 小步、≥60 天
            prev = [j for j in majors if j < i]
            base = prev[-1] + 1 if prev else 0
            assert i - base >= 3
            assert steps[i][0] - steps[base][0] >= 60 * DAY - 1
    with capsys.disabled():
        print("\n[lifepath 一年模擬] " + "；".join(
            f"{cid}: 呼叫{r['calls']} 步{r['steps']} 大轉折{r['majors']} → {r['stage']}" for cid, r in res.items()))


async def test_same_seed_same_result(tmp_path, cfg, chars):
    from companion.db import DB
    outs = []
    for i, seed in enumerate((7, 7, 8)):
        d = await DB.open(str(tmp_path / f"s{i}.db"))
        try:
            outs.append(await simulate_year(d, cfg, chars, seed=seed))
        finally:
            await d.close()
    assert outs[0] == outs[1]
    assert outs[0] != outs[2]


def test_cannot_actually_move_out_but_can_consider():
    from companion.state.lifepath import GLOBAL_FORBID
    for t in ("搬回新竹了", "終於搬去台中", "已經搬到老家", "搬離這棟公寓"):
        assert GLOBAL_FORBID.search(t), t
    for t in ("跟家人提想搬回新竹", "考慮搬回新竹", "去看了一間房"):
        assert not GLOBAL_FORBID.search(t), t
