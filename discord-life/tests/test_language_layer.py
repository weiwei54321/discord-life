"""語言層：反問煞車、範例對話不追問、max_bubbles / emoji_rate 接上、AI 腔過濾。"""
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from companion.behavior.mimic import post_overrides
from companion.behavior.postprocess import _cfg_mult, _strip_ai_tone, postprocess
from companion.pipeline import MIDNIGHT_HINT, NO_Q_HINT, Pipeline, _assistant_turns, _is_q
from companion.types import Appraisal, CharacterState, Obj, Relationship

ROOT = Path(__file__).resolve().parent.parent
CFG13 = Obj({"behavior": {"safe_cap_mult": 1.3}})
QUIET = {"period_drop": 0.0, "exclaim_collapse": 0.0, "tilde": 0.0, "bubble_split": 0.0, "haha_len": [2, 2]}


def mkchar(**ss):
    return Obj({"texting_habits": dict(QUIET), "speech_style": ss})


def pp(text, char=None, plan="normal", seed=0, cfg=CFG13, **kw):
    st = CharacterState("c", mood=0.0, energy=0.0)
    rel = Relationship("c", 1)
    return postprocess(text, plan=plan, char=char or mkchar(), state=st, rel=rel, rng=random.Random(seed),
                       cfg=cfg, **kw)


# ------------------------------------------------------------------ 1. 反問偵測與煞車
@pytest.mark.parametrize("s", ["你吃飯了嗎", "在幹嘛", "怎麼了", "怎麼了啦哈哈", "你要不要一起去", "為什麼啦",
                               "是不是很累", "他罵什麼", "你呢", "剛下班\n你咧 今天還好嗎", "吧?", "好喔？"])
def test_is_q_detects_questions_without_question_mark(s):
    assert _is_q(s)


@pytest.mark.parametrize("s", ["什麼都好", "沒什麼", "笑死", "蛤 超扯", "我也是欸", "不知道為什麼",
                               "怎麼可能", "誰知道", "要不要都可以", "剛下班\n累死", "好啦好啦"])
def test_is_q_ignores_statements(s):
    assert not _is_q(s)


def test_assistant_turns_groups_bubbles():
    h = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "剛下班"},
         {"role": "assistant", "content": "你咧"}, {"role": "user", "content": "b"},
         {"role": "assistant", "content": "笑死"}]
    assert _assistant_turns(h) == ["剛下班\n你咧", "笑死"]


def _pipe(seed=0):
    return Pipeline(SimpleNamespace(cfg=Obj({}), rng=random.Random(seed)))


def _hist(*assistant_turns):
    out = []
    for t in assistant_turns:
        out.append({"role": "user", "content": "嗨"})
        out.append({"role": "assistant", "content": t})
    return out


DAY = datetime(2027, 3, 3, 14)
NIGHT = datetime(2027, 3, 3, 2)
CHAR = Obj({"speech_style": {"catchphrases": ["欸", "嗯", "哈哈", "真的假的"]}})


def test_two_question_turns_always_brake():
    for seed in range(20):
        hints = _pipe(seed)._hints(_hist("你在幹嘛", "吃飯了嗎"), CHAR, DAY, Appraisal(), "normal", False)
        assert NO_Q_HINT in hints


def test_one_question_turn_brakes_about_half():
    n = sum(NO_Q_HINT in _pipe(seed)._hints(_hist("笑死", "你吃飯了嗎"), CHAR, DAY, Appraisal(), "normal", False)
            for seed in range(400))
    assert 140 < n < 260


def test_no_brake_when_last_turn_not_question():
    for seed in range(20):
        hints = _pipe(seed)._hints(_hist("你吃飯了嗎", "笑死"), CHAR, DAY, Appraisal(), "normal", False)
        assert NO_Q_HINT not in hints


def test_midnight_question_not_stacked_with_followups_or_brake():
    p = _pipe(0)
    assert MIDNIGHT_HINT in p._hints(_hist("笑死"), CHAR, NIGHT, Appraisal(), "normal", False)
    assert MIDNIGHT_HINT not in p._hints(_hist("笑死"), CHAR, NIGHT, Appraisal(), "normal", False,
                                         has_followups=True)
    hints = p._hints(_hist("你在幹嘛", "吃飯了嗎"), CHAR, NIGHT, Appraisal(), "normal", False)
    assert NO_Q_HINT in hints and MIDNIGHT_HINT not in hints


def test_filler_catchphrases_not_banned():
    hints = _pipe(0)._hints(_hist("欸 嗯 哈哈 真的假的"), CHAR, DAY, Appraisal(), "normal", False)
    ban = [h for h in hints if "先別再用" in h]
    assert ban and "真的假的" in ban[0]
    assert "「欸」" not in ban[0] and "「嗯」" not in ban[0] and "「哈哈」" not in ban[0]


# ------------------------------------------------------------------ 2. 範例對話一半以上不追問
CHAR_FILES = sorted(p for p in (ROOT / "characters").glob("*.yaml") if p.name not in ("_crossovers.yaml", "_events.yaml"))


@pytest.mark.parametrize("path", CHAR_FILES, ids=lambda p: p.name)
def test_examples_mostly_not_questions(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    ex = data.get("example_dialogues") or []
    assert ex
    asking = [e for e in ex if any(_is_q(str(c)) for c in e["char"])]
    assert len(asking) * 2 < len(ex), [e["char"] for e in asking]
    assert "想講的話我在" not in path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ 3. max_bubbles / emoji_rate / safe_cap_mult
def test_config_safe_cap_mult_lowered():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["behavior"]["safe_cap_mult"] <= 1.5
    assert _cfg_mult(Obj({})) == 1.3


def test_max_bubbles_limits_deep_and_merges():
    text = "\n".join(["第一句", "第二句", "第三句", "第四句", "第五句"])
    out = pp(text, char=mkchar(max_bubbles=2), plan="deep")
    assert len(out) == 2 and "第五句" in out[1]
    assert len(pp(text, char=mkchar(), plan="deep")) == 5          # 沒設定就照 plan × mult


def test_max_bubbles_limits_normal_and_letter_exempt():
    text = "一\n二\n三\n四\n五\n六\n七"
    cfg = Obj({"behavior": {"safe_cap_mult": 3.0}})
    assert len(pp(text, char=mkchar(max_bubbles=3), plan="normal", cfg=cfg)) == 3
    assert len(pp(text, char=mkchar(max_bubbles=2), plan="letter", cfg=cfg)) == 7


def test_emoji_rate_thins_emoji():
    def kept(rate):
        return sum("😂" in "".join(pp("笑死😂", char=mkchar(emoji_rate=rate), seed=s)) for s in range(300))
    assert kept(0.03) < 60
    assert kept(0.4) == 300
    assert all(pp("😂", char=mkchar(emoji_rate=0.0), seed=s) == ["😂"] for s in range(5))   # 只有表情 → 不刪光
    assert pp("笑死😂", char=mkchar()) == ["笑死😂"]                                         # 沒設定不處理


def test_emoji_habit_override_keeps_emoji():
    char = mkchar(emoji_rate=0.03)
    ov = post_overrides([{"kind": "emoji", "k": "😂"}], char)
    assert ov["emoji_rate"] >= 0.34
    assert all("😂" in "".join(pp("笑死😂", char=char, seed=s, habits=ov)) for s in range(50))


# ------------------------------------------------------------------ 4. AI 腔過濾
@pytest.mark.parametrize("src,want", [
    ("我能理解你的感受，早點睡啦", "早點睡啦"),
    ("嗯，我能理解你的感受。那個主管真的很扯", "嗯，那個主管真的很扯"),
    ("先去吃飯\n希望這對你有幫助", "先去吃飯"),
    ("你已經很棒了！明天再說", "明天再說"),
    ("總而言之，先睡覺", "先睡覺"),
])
def test_ai_tone_removed(src, want):
    assert _strip_ai_tone(src).replace("\n", "") == want


def test_ai_tone_keeps_everyday_and_protected():
    assert _strip_ai_tone("辛苦了，今天早點休息") == "辛苦了，今天早點休息"
    t = "我是 AI，我能理解你的感受"
    assert _strip_ai_tone(t) == t                       # 承認 AI 的句子不動
    assert _strip_ai_tone("我能理解你的感受") == "我能理解你的感受"   # 刪完為空 → 保留原句
    assert pp("我能理解你的感受，早點睡啦") == ["早點睡啦"]


# ------------------------------------------------------------------ 審查修正
YIHENG = ROOT / "characters" / "yiheng.yaml"


def _yiheng():
    data = yaml.safe_load(YIHENG.read_text(encoding="utf-8"))
    return Obj(data)


def test_crisis_hotline_survives_max_bubbles_any_seed():
    """yiheng max_bubbles=2、normal：三行的危機回覆，1925 專線每個 seed 都要留著。"""
    char = _yiheng()
    assert int(char.get("speech_style").get("max_bubbles")) == 2
    text = "欸你先不要一個人扛\n我在，慢慢說就好\n如果真的撐不住，打 1925 安心專線，24 小時都有人接"
    for seed in range(200):
        out = pp(text, char=char, plan="normal", seed=seed)
        joined = "".join(out)
        assert "1925" in joined, (seed, out)
        assert "慢慢說" in joined and len(out) <= 2, (seed, out)


def test_normal_extra_bubbles_merged_not_dropped():
    out = pp("一\n二\n三\n四", char=mkchar(max_bubbles=2), plan="normal")
    assert out == ["一", "二 三 四"]


SIX_LINES = ("今天真的累爆了欸\n早上被老闆叫去罵一頓\n中午又沒時間吃飯\n下午開會開到快睡著\n"
             "晚上還要加班到九點\n回家只想躺著什麼都不做")


@pytest.mark.parametrize("plan,nchar", [("short", 15), ("normal", 25)])
def test_merged_bubble_not_wall_of_text(plan, nchar):
    """6 行輸入：合併後那則不可以變字牆（≤ 每則上限 × 2），而且是整段捨棄、不切半句。"""
    lim = int(nchar * 1.3) * 2
    for seed in range(50):
        out = pp(SIX_LINES, plan=plan, seed=seed)
        assert len(out[-1]) <= lim, (seed, out)
        assert out[-1].startswith("今天" if plan == "short" else "早上"), out
        for part in out[-1].split(" "):
            assert part in SIX_LINES.split("\n"), (seed, out)


def test_merged_bubble_keeps_protected_beyond_budget():
    out = pp(SIX_LINES + "\n真的撐不住可以打 1925 安心專線", plan="short")
    assert len(out) == 1 and out[0].endswith("真的撐不住可以打 1925 安心專線"), out
    rest = out[0].replace("真的撐不住可以打 1925 安心專線", "").strip()
    assert len(rest) <= int(15 * 1.3) * 2


def test_short_plan_never_cuts_half_sentence():
    """short 上限 1 則：「好啊，那我們明天下午見」不可以被拆了再丟掉後半。"""
    char = Obj({"texting_habits": {**QUIET, "bubble_split": 1.0}, "speech_style": {}})
    for seed in range(200):
        out = pp("好啊，那我們明天下午見", char=char, plan="short", seed=seed)
        assert len(out) == 1 and "明天下午見" in out[0], (seed, out)


def test_split_still_happens_when_room():
    char = Obj({"texting_habits": {**QUIET, "bubble_split": 1.0}, "speech_style": {}})
    st = CharacterState("c", mood=0.0, energy=1.0)
    out = postprocess("好啊，那我們明天下午見", plan="normal", char=char, state=st, rel=Relationship("c", 1),
                      rng=random.Random(0), cfg=CFG13)
    assert out == ["好啊", "那我們明天下午見"]


@pytest.mark.parametrize("src,want", [
    ("聽起來你真的很累欸，早點睡", "聽起來你真的很累欸，早點睡"),
    ("…好啦，總而言之就是很煩", "…好啦，就是很煩"),
    ("總的來說還不錯啦", "還不錯啦"),
])
def test_ai_tone_regressions(src, want):
    assert _strip_ai_tone(src) == want


@pytest.mark.parametrize("s", ["聽起來超好吃欸", "你真的很誇張欸哈哈", "我懂啦，換我也會很煩", "總之先吃飯再說",
                               "沒事啦，我在這裡等你下班", "…算了啦", "好喔～那明天見", "希望明天不要下雨"])
def test_ai_tone_keeps_normal_taiwanese_chat(s):
    assert _strip_ai_tone(s) == s


def test_emoji_regex_excludes_kaomoji_symbols():
    from companion.behavior.postprocess import _EMOJI
    for ch in "♪☆♡★✓♥♫":
        assert not _EMOJI.search(ch), ch
    for ch in ["😂", "❤️", "✨", "☀", "⚡", "✅", "❌", "⭐", "☕"]:
        assert _EMOJI.search(ch), ch
    assert all(pp("好耶♪", char=mkchar(emoji_rate=0.0), seed=s) == ["好耶♪"] for s in range(20))


@pytest.mark.parametrize("s", ["我還在想吃什麼", "我也是這樣想呢", "看你要不要啦", "我不知道要去哪", "是呢",
                               "我在想晚餐要吃什麼"])
def test_is_q_ignores_embedded_and_soft_endings(s):
    assert not _is_q(s)


@pytest.mark.parametrize("s", ["要不要一起去", "然後呢", "那明天呢", "你覺得呢", "怎麼辦呢", "你想吃什麼",
                               "在想什麼", "你要不要一起去啦"])
def test_is_q_still_detects(s):
    assert _is_q(s)


# 句尾「沒」（完成貌／有…沒）與句尾單獨「哪」也是問句
@pytest.mark.parametrize("s", ["吃飽沒", "睡了沒", "你吃了沒", "你吃飽沒啊", "作業寫完沒", "你有去沒", "你去過沒",
                               "你人在哪", "你想去哪", "現在在哪啊"])
def test_is_q_mei_na_tail(s):
    assert _is_q(s)


@pytest.mark.parametrize("s", ["我還沒", "錢都沒", "我也沒", "還好沒", "都沒", "什麼都沒", "我有點沒",
                               "我的天哪", "哪裡哪裡", "我不知道要去哪", "我還在想要去哪"])
def test_is_q_mei_na_statements(s):
    assert not _is_q(s)


def test_opencc_does_not_rewrite_traditional_text():
    from companion.behavior.postprocess import _opencc
    cc = _opencc()
    assert cc.convert("我都支持你") == "我都支持你"      # s2twp 會誤改成「支援」
    assert cc.convert("這則信息") == "這則信息"
    assert cc.convert("这个软件") == "這個軟體"          # 真的是簡體才轉＋台灣用語
