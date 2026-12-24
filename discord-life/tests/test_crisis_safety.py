"""危機安全：關鍵字保底、補話/氣泡停頓壓短、專線由程式附上；以及睡覺/忙碌時不秒按表情。"""
import asyncio

import pytest

import companion.pipeline as pl
from companion.behavior.typing import CRISIS_GAP_MAX
from companion.state.appraisal import SYSTEM_PROMPT, appraise
from companion.state.crisis import apply_keyword_floor, crisis_keyword
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship
from state_helpers import FakeLLM, make_char

from test_pipeline_flow import CHAR, FakeSender, decisions, env, msg  # noqa: F401  (env 是 fixture)


# ---------------------------------------------------------------- 3. 關鍵字保底
@pytest.mark.parametrize("text", [
    "我真的不想活了", "好想死", "我想自殺", "有想過輕生", "活不下去了", "想結束生命", "好想消失",
    "我割腕了", "想從頂樓跳樓", "晚上睡著就不要醒來好了", "不想再醒來", "笑死 但我真的不想活了",
])
def test_crisis_keyword_positive(text):
    assert crisis_keyword(text)


@pytest.mark.parametrize("text", [
    "笑死", "累死了", "今天熱死", "想死你了", "好想死你喔", "熱到想死", "冷死了啦", "餓死",
    "跳樓大拍賣", "週年慶跳樓價", "今天好累喔", "我好難過", "", "自殺小隊好看嗎",
])
def test_crisis_keyword_negative(text):
    assert not crisis_keyword(text)


# 交叉審查補的正反例：誇飾剔除不能拆壞「死了算了」、零寬字元夾字、去死／撐不下去等說法
_REVIEW_POS = [
    "我想去死", "我要去死了", "去死好了", "好累死了算了", "煩死了算了", "好想死他們都不在乎我",
    "想死我了 真的不想撐了", "想\u200b死", "想\u2060死", "想\u00ad死", "想\ufeff死", "不想\u200b活了",
    "真的撐不下去了", "我不想撐了", "氣死了算了", "累死掉算了", "想要去死", "不如去死",
    "我準備好遺書了", "活著沒意思", "大家沒有我會更好", "如果我不在了會有人在意嗎", "想永遠睡下去",
    "我想從頂樓跳下去", "我把藥都存起來了", "真的好想死喔", "不想活惹", "想shi", "我想自殺 xd",
    "笑死 我真的不想活了", "累到想死",  # 累到/煩到想死不剔除
    "我想死你們了不是啦我是真的不想活", "ｗｏ 想死",  # 全形字經 NFKC 後照樣比對
]
_REVIEW_NEG = [
    "笑死", "熱死了", "想死你了", "累死了", "這遊戲難到想死", "跳樓大拍賣", "想死我了", "想死他了",
    "想死你們了", "煩死了", "我快被老闆氣死", "餓到想死", "尷尬到想死", "嚇死我了", "笨死了",
    "自殺小隊好看", "我想消失在人群裡", "不如死守這一關", "你去死啦", "你要去死喔", "我死定了明天考試",
    "打電動被殺死了", "笑死\u200b", "今天考試死了",
]
# 偏保守、可以接受的誤判：提到危機詞但不是自己要做（新聞、小說、玩笑）。寧可多陪一下也不要漏。
_REVIEW_ACCEPTED_FALSE_POSITIVE = [
    "新聞說有人跳樓", "小說裡主角上吊", "他昨天看了一部講自殺防治的紀錄片", "我阿嬤吞藥要配溫水",
    "想死一死的心都有了啦哈哈", "割腕?不是啦是割到手腕",
]


@pytest.mark.parametrize("text", _REVIEW_POS)
def test_crisis_keyword_review_positive(text):
    assert crisis_keyword(text)


@pytest.mark.parametrize("text", _REVIEW_NEG)
def test_crisis_keyword_review_negative(text):
    assert not crisis_keyword(text)


@pytest.mark.parametrize("text", _REVIEW_ACCEPTED_FALSE_POSITIVE)
def test_crisis_keyword_conservative_false_positive_documented(text):
    """這些目前會判成危機（偏保守）。以後如果調準了不再命中也沒關係，屆時移到反例即可。"""
    assert crisis_keyword(text)


def _go(llm, text):
    return asyncio.run(appraise(llm, make_char(), state=CharacterState("mei"), rel=Relationship("mei", 1),
                                activity=Activity("free", 1.0, 0.0, "online", label="在家"),
                                recent=[], batch_text=text))


def test_appraisal_failure_uses_keyword_floor():
    a = _go(FakeLLM(exc=RuntimeError("boom")), "我不想活了")
    assert a.distress_level >= 0.75 and a.reply_need == "normal"
    assert _go(FakeLLM(result="not a dict"), "好想消失").distress_level >= 0.75
    assert _go(FakeLLM(exc=RuntimeError("boom")), "笑死 累死了").distress_level == 0   # 口語不誤判


def test_appraisal_success_low_distress_raised():
    a = _go(FakeLLM(result={"reply_need": "react", "react_emoji": "😢", "distress_level": 0.2}), "想死")
    assert a.distress_level == pytest.approx(0.7)
    assert a.reply_need == "normal" and a.react_emoji == ""     # 危機時不能只按表情
    assert _go(FakeLLM(result={"reply_need": "deep", "distress_level": 0.9}), "想死").distress_level == 0.9
    assert _go(FakeLLM(result={"reply_need": "deep", "distress_level": 0.6}), "想死").distress_level == pytest.approx(0.7)   # 0.5–0.69 也拉到專線門檻
    assert _go(FakeLLM(result={"reply_need": "short", "distress_level": 0.2}), "熱死了").distress_level == 0.2


def test_floor_helper_and_prompt():
    a = apply_keyword_floor(Appraisal(distress_level=0.1), "不想活了")
    assert a.distress_level == 0.7
    assert apply_keyword_floor(Appraisal(distress_level=0.1), "今天好累").distress_level == 0.1
    # 被動的求死念頭要明講給 >= 0.7
    assert "被動" in SYSTEM_PROMPT and "想消失" in SYSTEM_PROMPT and "不想醒來" in SYSTEM_PROMPT


async def test_pipeline_applies_keyword_floor_when_appraise_raises(env):
    import sys

    async def boom(*a, **k):
        raise RuntimeError("down")
    sys.modules["companion.state.appraisal"].appraise = boom
    env.llm.script = ["我在\n你慢慢說"]
    s = FakeSender()
    await env.make().respond(CHAR, [msg(1, "我真的不想活了")], s)
    texts = [t for t, _ in s.sent]
    assert any("1925" in t for t in texts)          # 危機保護啟動（專線被補上）


# ---------------------------------------------------------------- 1. 危機時的停頓
async def _crisis_run(env, monkeypatch, distress, text="我撐不下去了"):
    monkeypatch.setattr(pl, "typing_delay", lambda *a, **k: 24.0)    # 打字超慢（會被壓到 6 秒）
    monkeypatch.setattr(pl, "bubble_gap", lambda rng: 0.7 + 15.0)    # 分心長尾
    monkeypatch.setattr(pl, "addendum_delay", lambda rng: 60.0)      # 「對了…」最長的等待
    p = env.make(3)
    env.appraisal = Appraisal(reply_need="deep", distress_level=distress)
    env.llm.script = ["我在\n你先不要掛\n你現在安全嗎\n欸 我陪你 1925 也可以打"]
    s = FakeSender()
    start = env.clock.now()
    await p.respond(CHAR, [msg(1, text)], s)
    return s, env.clock.now() - start


async def test_crisis_total_wait_is_bounded(env, monkeypatch):
    s, total = await _crisis_run(env, monkeypatch, 0.9)
    n = len(s.sent)
    assert n == 4
    # 開始回覆 1–5 秒 + 每個氣泡間 ≤ 1.5 秒；打字（每則上限 6 秒）另外扣掉
    waiting = total - n * pl.CRISIS_TYPING_MAX
    assert waiting <= 5.0 + (n - 1) * CRISIS_GAP_MAX + 0.5


async def test_non_crisis_keeps_addendum_delay(env, monkeypatch):
    # 「撐不下去」現在會被關鍵字保底拉成危機，非危機情境要換一句普通的累
    s, total = await _crisis_run(env, monkeypatch, 0.0, text="今天好累喔")
    assert 60.0 in env.clock.slept                  # 平常的「對了／欸」補話照舊慢慢補


# ---------------------------------------------------------------- 2. 專線由程式附上
async def _reply(env, text, distress, i=1, script="我在 你慢慢說"):
    env.appraisal = Appraisal(reply_need="normal", distress_level=distress)
    env.llm.script = [script]
    s = FakeSender()
    await env.p.respond(CHAR, [msg(i, text)], s)
    return [t for t, _ in s.sent]


async def test_crisis_line_appended_once_per_window(env):
    env.make()
    sent = await _reply(env, "我好想消失", 0.9)
    assert "1925" in sent[-1] and "1925" not in "".join(sent[:-1])
    again = await _reply(env, "還是很難受", 0.9, i=2)          # 30 分鐘內：不再每輪附
    assert not any("1925" in t for t in again)
    env.clock.t += 31 * 60
    later = await _reply(env, "又來了", 0.9, i=3)
    assert "1925" in later[-1]


async def test_crisis_line_not_duplicated_or_added_when_calm(env):
    env.make()
    sent = await _reply(env, "想死", 0.9, script="我在\n可以打 1925 安心專線")
    assert sum("1925" in t for t in sent) == 1
    calm = await _reply(env, "今天好累", 0.3, i=2)
    assert not any("1925" in t for t in calm)


async def test_crisis_line_sent_even_if_model_empty(env):
    env.make()
    sent = await _reply(env, "不想活了", 0.9, script="")
    assert len(sent) == 1 and "1925" in sent[0]


def test_crisis_numbers_from_config(env):
    p = env.make()
    p.cfg = Obj({"safety": {"crisis_resources": "台灣可以撥 1925（安心專線）或 1995（生命線），也可以找信任的人陪你。"}})
    assert p._crisis_numbers() == [("1925", "安心專線"), ("1995", "生命線")]
    line = p._crisis_line_bubble()
    assert "1925 安心專線" in line and "1995 生命線" in line and "。" not in line


# ---------------------------------------------------------------- 4. 睡覺/忙碌不秒按表情
async def test_no_react_while_sleeping(env):
    env.sched.act = Activity("sleep", 0.0, 0, "idle", wake_at=env.clock.now() + 7200, label="在睡覺")
    env.appraisal = Appraisal(reply_need="react", react_emoji="😂")
    s = FakeSender()
    await env.make().respond(CHAR, [msg(7, "哈哈哈")], s)
    assert s.reacts == [] and s.sent == []
    assert "react_skipped" in await decisions(env)


async def test_react_delayed_while_busy(env):
    env.sched.act = Activity("work", 0.2, 0, "dnd", label="在上班")
    env.appraisal = Appraisal(reply_need="react", react_emoji="👍")
    s = FakeSender()
    start = env.clock.now()
    await env.make().respond(CHAR, [msg(7, "我到了")], s)
    assert s.reacts == [(7, "👍")]
    assert env.clock.now() - start >= 20.0           # 忙碌：照 availability 晚一段時間才按
    assert "react_delayed" in await decisions(env)


async def test_react_immediate_when_free(env):
    env.appraisal = Appraisal(reply_need="react", react_emoji="😂")
    s = FakeSender()
    start = env.clock.now()
    await env.make().respond(CHAR, [msg(7, "哈哈哈")], s)
    assert s.reacts == [(7, "😂")] and env.clock.now() - start < 20.0


async def test_crisis_never_react_only(env):
    env.sched.act = Activity("sleep", 0.0, 0, "idle", wake_at=env.clock.now() + 7200, label="在睡覺")
    env.appraisal = Appraisal(reply_need="react", react_emoji="😢", distress_level=0.9)
    env.llm.script = ["我在 怎麼了"]
    s = FakeSender()
    await env.make().respond(CHAR, [msg(7, "想消失")], s)
    assert s.reacts == [] and s.sent


# ---- 終評補強：關鍵字缺口、插話保底、升級破冷卻
@pytest.mark.parametrize("t", ["想傷害自己", "我又自殘了", "不想醒過來", "想 死", "想.死", "想…死", "我好想死你知道嗎", "想\u3164死"])
def test_crisis_keyword_gaps_closed(t):
    from companion.state.crisis import crisis_keyword
    assert crisis_keyword(t)


@pytest.mark.parametrize("t", ["想死你了", "想死你們了！", "我好想死你", "笑 死", "熱死了"])
def test_crisis_keyword_benign_still_benign(t):
    from companion.state.crisis import crisis_keyword
    assert not crisis_keyword(t)


def test_crisis_line_cooldown_broken_only_by_escalation():
    """30 分鐘內附過專線：同樣 0.9 不重複；先前 0.75、現在升到 ≥0.9（講出計畫）→ 再附一次。"""
    from types import SimpleNamespace as NS
    from companion.pipeline import Pipeline
    from companion.state.appraisal import Appraisal
    t = [1000.0]
    p = Pipeline.__new__(Pipeline)
    p.ctx = NS(clock=NS(now=lambda: t[0]))
    p.cfg = NS(safety=NS(crisis_resources="安心專線 1925"))
    ch = NS(id="xiaoyu")
    key = p._line_key("xiaoyu", "dm:1", 1)
    p._crisis_line_done(key, Appraisal(distress_level=0.75))
    t[0] += 60
    assert p._ensure_crisis_line(ch, "dm:1", ["嗯"], Appraisal(distress_level=0.8), 1) == ["嗯"]
    assert any("1925" in b for b in p._ensure_crisis_line(ch, "dm:1", ["嗯"], Appraisal(distress_level=0.95), 1))
    p._crisis_line_done(key, Appraisal(distress_level=0.95))
    t[0] += 60
    assert p._ensure_crisis_line(ch, "dm:1", ["嗯"], Appraisal(distress_level=0.95), 1) == ["嗯"]


# ---- 方法/計畫句：最急迫，distress 直接到 0.9
_PLAN_POS = ["遺言寫好了", "買了木炭", "自我了斷", "吃了一整瓶藥", "從12樓跳", "我不想存在了", "我站在頂樓邊緣",
             "今晚就要結束自己", "安眠藥全部吃掉了", "木炭買好了", "繩子準備好了", "坐在橋的欄杆外"]
_PLAN_NEG = ["今晚要走了先下線囉", "買了木炭要烤肉", "木炭買好了明天烤肉", "我站在陽台曬衣服", "藥吃了好多了",
             "我站在橋上看夕陽好美", "我在頂樓烤肉", "繩子買好了要綁行李", "這是最後一次上課"]


@pytest.mark.parametrize("t", _PLAN_POS)
def test_plan_sentences_are_crisis_and_urgent(t):
    from companion.state.crisis import apply_keyword_floor, crisis_keyword, crisis_plan
    from companion.state.appraisal import Appraisal
    assert crisis_keyword(t) and crisis_plan(t)
    assert apply_keyword_floor(Appraisal(distress_level=0.0), t, failed=True).distress_level >= 0.9


@pytest.mark.parametrize("t", _PLAN_NEG)
def test_plan_benign_not_crisis(t):
    from companion.state.crisis import crisis_keyword
    assert not crisis_keyword(t)
