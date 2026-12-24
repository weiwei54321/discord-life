"""後處理：同一段對話的安慰詞去重、照打時放寬長句上限、一般截斷不在句子中間斷。"""
import random

from companion.behavior import postprocess as pp
from companion.behavior.postprocess import (PLAN_LIMITS, _cap, _cut, _dedupe_comfort, asked_verbatim,
                                            postprocess, reset_comfort_memory)
from companion.types import CharacterState, Obj, Relationship

CFG = Obj({"behavior": {"safe_cap_mult": 1.3}})
CHAR = Obj({"texting_habits": {"period_drop": 0.0, "exclaim_collapse": 0.0, "tilde": 0.0, "bubble_split": 0.0,
                               "haha_len": [2, 5]}})


def run(text, uid=1, cid="c", plan="normal", seed=1, **kw):
    st = CharacterState(cid, mood=0.0, energy=0.5)
    rel = Relationship(cid, uid)
    return postprocess(text, plan=plan, char=CHAR, state=st, rel=rel, rng=random.Random(seed), cfg=CFG, **kw)


# ---------------------------------------------------------------- 安慰詞去重
def test_comfort_phrase_not_repeated_in_same_conversation():
    assert run("辛苦了，先去洗個澡吧") == ["辛苦了，先去洗個澡吧"]       # 第一次照講
    out = run("辛苦了，吃點東西再睡")
    assert out == ["吃點東西再睡"]                                       # 第二次刪掉那一小句
    out = run("慢慢來 不急")
    assert out == ["慢慢來 不急"]                                        # 別的安慰詞第一次可以講
    assert run("抱抱 慢慢來就好") == ["抱抱"]


def test_comfort_kept_when_reply_would_be_empty():
    run("抱抱")
    assert run("抱抱～") == ["抱抱～"]                                    # 刪掉就空了 → 保留原樣


def test_comfort_repeat_inside_one_reply_and_per_user():
    assert run("你不是一個人\n真的，你不是一個人，我陪你") == ["你不是一個人", "真的，我陪你"]
    assert run("辛苦了", uid=1) == ["辛苦了"]
    assert run("辛苦了", uid=2) == ["辛苦了"]                             # 另一個使用者不受影響
    assert run("辛苦了", uid=2, cid="d") == ["辛苦了"]                    # 另一個角色也不受影響


def test_im_here_only_standalone():
    assert run("我在") == ["我在"]
    assert run("我在吃飯，等等回你") == ["我在吃飯，等等回你"]            # 「我在吃飯」不是安慰詞
    assert run("嗯，我在喔，你說") == ["嗯，你說"]


def test_comfort_memory_expires_after_six_hours():
    key = ("c", "9")
    assert _dedupe_comfort("慢慢來", key, now=1000.0) == "慢慢來"
    assert _dedupe_comfort("慢慢來，好嗎", key, now=1000.0 + 3600) == "好嗎"
    assert _dedupe_comfort("慢慢來，好嗎", key, now=1000.0 + 3600 + 6 * 3600 + 1) == "慢慢來，好嗎"


def test_crisis_and_protected_replies_untouched():
    run("你不是一個人，慢慢來")
    crisis = "你不是一個人，慢慢來\n可以打 1925 安心專線，24 小時都有人"
    out = run(crisis)
    assert out[0] == "你不是一個人，慢慢來" and "1925" in out[1]
    ai = "我是 AI 沒錯，辛苦了"
    run("辛苦了")
    assert run(ai) == [ai]


def test_lru_bounded():
    reset_comfort_memory()
    for i in range(pp.COMFORT_MAX_KEYS + 50):
        _dedupe_comfort("抱抱", ("c", str(i)), now=1.0)
    assert len(pp._comfort_mem) == pp.COMFORT_MAX_KEYS


def test_no_dedupe_without_user_key():
    class R:
        familiarity = affection = tension = 0.0
    st = CharacterState("c", mood=0.0, energy=0.5)
    for _ in range(2):
        assert postprocess("辛苦了", plan="normal", char=CHAR, state=st, rel=R(), rng=random.Random(1),
                           cfg=CFG) == ["辛苦了"]


# ---------------------------------------------------------------- 照打放寬
LONG = "今天天氣很好我們去公園散步，看到很多小朋友在玩溜滑梯。後來又去吃了冰，芒果冰超大一碗。回家的路上還下了一點雨！"


def test_asked_verbatim_detection_uses_last_message():
    for t in ("幫我照打這段", "可以把剛剛那段打一遍嗎", "複製給我", "念給我聽", "再重複一次你剛說的", "貼一段給我"):
        assert asked_verbatim(t), t
    assert not asked_verbatim("今天好累")
    assert not asked_verbatim("幫我照打\n算了不用")                        # 只看最後一則
    assert not asked_verbatim(None)


def test_verbatim_relaxes_limit_and_cuts_at_sentence_end():
    per = int(PLAN_LIMITS["normal"][1] * 1.3)
    normal = run(LONG)
    assert max(len(b) for b in normal) <= int(per * 1.45 * 1.15) + 1
    out = run(LONG, user_text="可以照打一遍給我嗎")
    joined = "".join(out)
    assert joined == LONG                                                 # 不到 80 字：整段照留
    assert len(out[0]) > per


def test_verbatim_long_text_ends_on_sentence():
    text = "一二三四五六七八九十。" * 12                                    # 132 字
    out = _cap([text], "normal", 1.3, None, random.Random(1), verbatim=True)
    per = max(int(int(PLAN_LIMITS["normal"][1] * 1.3) * 2.5), 80)        # 81
    assert 70 <= len(out[0]) <= per and out[0].endswith("。")


def test_normal_cut_prefers_sentence_end():
    # 上限內沒有句末，但略超過一點就有 → 停在句末，不切在句子中間
    s = "我今天去了一趟很遠的地方買東西好累喔。然後回家睡覺"
    assert _cut(s, 17) == "我今天去了一趟很遠的地方買東西好累喔。"
    # 上限內有句末 → 照舊停在那裡
    assert _cut("我等等再跟你說。今天發生的事情真的超扯的啦", 12) == "我等等再跟你說。"
    # 完全沒有標點 → 硬切
    assert _cut("欸" * 40, 19) == "欸" * 19


def test_short_plan_hard_limit_unchanged_without_rng():
    per = int(PLAN_LIMITS["short"][1] * 1.3)
    assert len(_cap(["欸" * 40], "short", 1.3, None)[0]) == per


# ---------------------------------------------------------------- pipeline 有把對方訊息傳進來
async def test_pipeline_passes_user_text_to_postprocess(db, clock, monkeypatch):
    import companion.pipeline as P
    from human_helpers import FakeSender, ScriptLLM, appraisal_json, dm_msg, make_char, make_ctx, ts
    seen = {}
    real = P.postprocess

    def spy(text, **kw):
        seen["user_text"] = kw.get("user_text")
        return real(text, **kw)

    monkeypatch.setattr(P, "postprocess", spy)
    clock.t = ts(2026, 12, 21, 14)
    ctx = make_ctx(db, clock, ScriptLLM(replies=["好啦"], appraisals=[appraisal_json(reply_need="short")]))
    p = P.Pipeline(ctx)
    ctx.pipeline = p
    await p.respond(make_char(), [dm_msg(1, "幫我照打這段", created=clock.now())], FakeSender())
    assert seen.get("user_text") and "照打" in seen["user_text"]
