import random

from companion.behavior.postprocess import postprocess, PLAN_LIMITS
from companion.types import CharacterState, Obj, Relationship

CFG = Obj({"behavior": {"safe_cap_mult": 2.0}})


def mkchar(**habits):
    base = {"period_drop": 0.85, "exclaim_collapse": 0.6, "tilde": 0.15, "bubble_split": 0.5, "haha_len": [2, 5], "typo": 0.03}
    base.update(habits)
    return Obj({"texting_habits": base})


def run(text, rng, char=None, plan="normal", mood=0.0, energy=0.0, aff=0.0, **kw):
    st = CharacterState("c", mood=mood, energy=energy)
    rel = Relationship("c", 1, affection=aff)
    return postprocess(text, plan=plan, char=char or mkchar(tilde=0.0, bubble_split=0.0), state=st, rel=rel, rng=rng, cfg=CFG, **kw)


def test_period_kept_probability():
    rng = random.Random(1)
    kept = sum(run("好喔。", rng)[0].endswith("。") for _ in range(1000))
    assert 0.10 <= kept / 1000 <= 0.20  # ≈ 1 - 0.85


def test_ellipsis_not_eaten_by_period_drop():
    """「好吧...」「嗯。。」這種刪節號不能被當成句號砍掉一個（會變「好吧..」）；單一句號照常刪。"""
    from companion.behavior.postprocess import single_period_end
    assert single_period_end("好喔。") and single_period_end("ok.")
    assert not any(single_period_end(t) for t in ("好吧...", "好吧..", "嗯。。", "欸…", "喔…。", "嗯"))
    rng = random.Random(11)
    char = mkchar(period_drop=1.0, tilde=0.0, bubble_split=0.0, exclaim_collapse=0.0)
    for text in ("好吧...", "嗯。。", "那就這樣吧.."):
        for _ in range(50):
            assert run(text, rng, char=char)[0] == text
    assert run("好喔。", rng, char=char)[0] == "好喔"


def test_period_kept_more_when_mood_bad():
    rng = random.Random(2)
    kept = sum(run("好喔。", rng, mood=-1.0)[0].endswith("。") for _ in range(1000))
    assert kept / 1000 > 0.4


def test_exclaim_collapse_rate():
    rng = random.Random(3)
    n = sum(run("太好了！！！", rng)[0] == "太好了！" for _ in range(1000))
    assert 0.5 <= n / 1000 <= 0.7  # energy 0 -> p = 0.6


def test_tilde_rate_and_not_after_punct():
    rng = random.Random(4)
    ch = mkchar(tilde=0.3, bubble_split=0.0)
    n = sum(run("晚安", rng, char=ch)[0].endswith("～") for _ in range(1000))
    assert 0.25 <= n / 1000 <= 0.35
    assert not any(run("真的嗎？", rng, char=ch)[0].endswith("～") for _ in range(200))


def test_bubble_split_rate():
    rng = random.Random(5)
    ch = mkchar(bubble_split=1.0, tilde=0.0)
    out = [run("我今天去了公司，然後下班就回家了", rng, char=ch, energy=1.0) for _ in range(200)]
    assert all(len(o) == 2 for o in out)
    assert out[0][0] == "我今天去了公司"
    ch0 = mkchar(bubble_split=0.0, tilde=0.0)
    assert all(len(run("我今天去了公司，然後下班就回家了", rng, char=ch0)) == 1 for _ in range(50))


def test_haha_len_range():
    rng = random.Random(6)
    lens = {len(run("哈哈哈哈哈哈哈哈", rng, char=mkchar(haha_len=[2, 4], tilde=0, bubble_split=0))[0]) for _ in range(300)}
    assert lens == {2, 3, 4}


def test_opencc_and_layout_deterministic():
    rng = random.Random(7)
    out = run("# 标题\n1. 视频软件\n- 内存", rng, plan="deep")
    assert out == ["標題", "影片軟體", "記憶體"]


def test_newline_split_and_safe_caps():
    rng = random.Random(8)
    out = run("一\n二\n三\n四\n五\n六", rng, plan="short")
    assert len(out) == 2  # 1 * 2.0
    long = "字" * 200
    out = run(long, rng, plan="normal")
    assert len(out) == 1 and len(out[0]) <= 50
    out = run("字" * 500, rng, plan="deep")
    assert sum(map(len, out)) <= 200


def test_truncated_trims_to_sentence():
    rng = random.Random(9)
    out = run("今天天氣很好。我們去公園走走，然後", rng, truncated=True)
    assert out == ["今天天氣很好"] or out == ["今天天氣很好。"]


def test_honest_ai_and_crisis_preserved():
    rng = random.Random(10)
    t = "對，我是 AI。" + "不過我會一直陪你" * 20 + "，我是AI沒騙你"
    out = run(t, rng, plan="short")
    assert any("我是 AI" in b for b in out)
    out = run("你可以撥 1925（安心專線）" + "。" * 0 + "或 1995 生命線，也可以找信任的人陪你，別一個人撐著，我很擔心你" * 3, rng, plan="short")
    assert "1925" in "".join(out) and "1995" in "".join(out)


def test_empty():
    assert run("  \n ", random.Random(0)) == []
    assert PLAN_LIMITS["short"] == (1, 15)
