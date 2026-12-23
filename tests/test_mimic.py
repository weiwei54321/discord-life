"""學對方的說話習慣＋越熟打字越隨便（companion/behavior/mimic.py、postprocess 的 casual）。"""
from __future__ import annotations

import json
import random

import pytest

from companion.behavior import mimic as M
from companion.behavior.postprocess import casualness, postprocess
from companion.pipeline import Pipeline
from companion.types import Appraisal, CharacterState, Obj, Relationship
from human_helpers import StubRng, decisions, make_char, make_ctx

DAY = 86400.0
CFG = Obj({"behavior": {"safe_cap_mult": 2.0}})


class P(Pipeline):        # Pipeline 已經包含 MimicMixin
    pass


def rows_over(days: int, texts, *, now=1_750_000_000.0):
    """texts 每天各一份，分佈在 days 天（舊→新）。"""
    out = []
    for d in range(days, 0, -1):
        for i, t in enumerate(texts):
            out.append((now - d * DAY + i * 60, t))
    return out


async def put(db, text, at, *, uid=1, char="c1", role="user", guild=None, scope=None):
    await db.execute(
        "INSERT INTO messages(character_id, guild_id, channel_id, author_id, role, content, discord_msg_id, created_at,"
        " extracted, scope_key) VALUES (?,?,?,?,?,?,?,?,0,?)",
        (char, guild, 500, uid if role == "user" else 0, role, text, None, at,
         scope or (f"ch:500" if guild else f"dm:{uid}")))


def rel_of(fam=60.0, stage="acquaintance", **kw):
    return Relationship("c1", 1, affection=50.0, trust=40.0, familiarity=fam, stage=stage, **kw)


# ---------------------------------------------------------------- 掃描
def test_scan_counts_messages_days_and_ignores_noise():
    rows = rows_over(3, ["笑死 這也太誇張", "真的假的XD", "是喔"]) + [
        (1_750_000_000.0 - 3600, "https://www.youtube.com/watch?v=XD"),
        (1_750_000_000.0 - 3500, "<@123> @阿明 [圖片]"),
        (1_750_000_000.0 - 3400, "母湯"),
        (1_750_000_000.0 - 3300, "/remind 明天 XD"),
    ]
    sc = M.scan(rows)
    st = sc["stats"]
    assert st["笑死"]["n"] == 3 and st["笑死"]["days"] == 3
    assert st["XD"]["n"] == 3                    # 網址裡的 XD、指令裡的 XD 都不算
    assert st["是喔"]["kind"] == "phrase"
    assert "www" not in st                       # 網址不是笑聲
    assert sc["n"] == 10                         # 指令、只有網址/@ 的訊息不算
    cands = {c["k"] for c in M.candidates(sc, make_char())}
    assert {"笑死", "XD", "是喔", "真的假的"} <= cands
    assert "母湯" not in cands                   # 只出現一次


def test_same_day_burst_and_names_and_profanity_are_not_habits():
    now = 1_750_000_000.0
    rows = [(now - 100 * i, "真假") for i in range(10)]                     # 全部在同一天
    rows += rows_over(3, ["阿哲", "好扯"])
    sc = M.scan(rows)
    cands = {c["k"] for c in M.candidates(sc, make_char())}
    assert "真假" not in cands and "阿哲" not in cands and "好扯" in cands
    assert M.excluded("好扯", "word", make_char(), names=("好扯哥",))
    assert M.excluded("幹", "word", make_char()) and M.excluded("靠北喔", "phrase", make_char())
    assert M._phrase("小明") == "" and M._phrase("欸欸欸欸") == "欸欸" and M._phrase("好喔～") == "好喔"


def test_character_own_style_is_not_learned():
    boyu = make_char(speech_style={"tone": "很宅，愛用「笑死」「XD」", "catchphrases": ["笑死", "確實", "嗯"]},
                     texting_habits={"description": "笑的時候常打 www", "haha_len": [2, 4],
                                     "mimic_avoid": ["好扯"]})
    sc = M.scan(rows_over(3, ["笑死", "XD", "www", "真假", "嗯嗯", "好扯"]))
    cands = {c["k"] for c in M.candidates(sc, boyu)}
    assert cands == {"真假"}


def test_laugh_emoji_kaomoji_punct():
    rows = rows_over(4, ["哈哈哈哈哈哈哈", "好可愛🥹", "(´・ω・`)", "真的嗎？？？", "你看"])
    sc = M.scan(rows)
    got = {c["k"]: c for c in M.candidates(sc, make_char())}
    assert got[M.HAHA_LONG]["meta"]["len"] == 7
    assert {"🥹", "(´・ω・`)", "？？？"} <= set(got)
    loud = make_char(texting_habits={"description": "開心會打「哈哈哈」😂🥹，很少連打「！」", "haha_len": [3, 7]})
    assert not {M.HAHA_LONG, "🥹"} & {c["k"] for c in M.candidates(sc, loud)}
    shy = make_char(speech_style={"emoji_rate": 0.03})
    assert "🥹" not in {c["k"] for c in M.candidates(sc, shy)}
    assert M.excluded("！！！", "punct", loud) and not M.excluded("？？？", "punct", loud)
    stiff = make_char(texting_habits={"description": "", "haha_len": [1, 2], "mimic_avoid": ["kaomoji"]})
    left = {c["k"] for c in M.candidates(sc, stiff)}
    assert "(´・ω・`)" not in left and "🥹" in left


def test_occasional_long_laugh_is_not_a_habit():
    rows = rows_over(4, ["哈哈哈哈哈哈", "哈哈", "哈哈哈", "哈哈"])
    assert M.HAHA_LONG not in {c["k"] for c in M.candidates(M.scan(rows), make_char())}


# ---------------------------------------------------------------- 學與忘
def test_evolve_one_at_a_time_cap_and_fade():
    now = 1_750_000_000.0
    sc = M.scan(rows_over(5, ["笑死", "笑死XD", "真假"]))
    cands = M.candidates(sc, make_char())
    st, got, faded = M.evolve({}, sc, cands, now=now, can_adopt=True, max_habits=3, fade_s=30 * DAY)
    assert got == "笑死" and len(st["habits"]) == 1 and st["adopt_at"] == now and not faded
    st2, got2, _ = M.evolve(st, sc, cands, now=now, can_adopt=False, max_habits=3, fade_s=30 * DAY)
    assert got2 == "" and len(st2["habits"]) == 1
    full = {"habits": [{"k": k, "kind": "word", "at": now, "last": now} for k in ("XD", "真假")]}
    st3, got3, _ = M.evolve(full, sc, cands, now=now, can_adopt=True, max_habits=2, fade_s=30 * DAY)
    assert got3 == "" and len(st3["habits"]) == 2
    old = {"habits": [{"k": "好扯", "kind": "word", "at": now - 90 * DAY, "last": now - 31 * DAY}]}
    st4, _, faded4 = M.evolve(old, sc, [], now=now, can_adopt=False, max_habits=3, fade_s=30 * DAY)
    assert faded4 == ["好扯"] and st4["habits"] == []
    # 對方還在用 → 更新最後使用時間，不會忘
    st5, _, faded5 = M.evolve({"habits": [{"k": "笑死", "kind": "word", "at": now - 90 * DAY,
                                           "last": now - 40 * DAY}]}, sc, [], now=now, can_adopt=False,
                              max_habits=3, fade_s=30 * DAY)
    assert not faded5 and st5["habits"][0]["last"] > now - 6 * DAY


def test_overlapping_habit_is_skipped():
    now = 1_750_000_000.0
    sc = M.scan(rows_over(4, ["好喔", "好喔", "喔喔"]))
    cands = M.candidates(sc, make_char())
    st = {"habits": [{"k": "喔", "kind": "particle", "at": now, "last": now}]}
    new, got, _ = M.evolve(st, sc, cands, now=now, can_adopt=True, max_habits=3, fade_s=30 * DAY)
    assert got == ""                             # 「好喔」「喔喔」都跟「喔」重疊


def test_hint_texts():
    h = M.mimic_hint({"k": "笑死", "kind": "word"})
    assert "對方常講的「笑死」" in h and "不要每句都用" in h
    g = M.mimic_hint({"k": "笑死", "kind": "word"}, in_guild=True)
    assert "正在回的這個人" in g
    assert "哈哈哈哈哈" in M.mimic_hint({"k": M.HAHA_LONG, "kind": "laugh_long"})
    assert "☕\uFE0F" in M.mimic_hint({"k": "☕", "kind": "emoji"})
    assert all(not any(ch.isdigit() for ch in M.mimic_hint({"k": k, "kind": kind}))
               for k, kind in (("啦", "particle"), ("www", "laugh_w"), ("QQ", "kaomoji"), ("？？？", "punct")))


def test_post_overrides_lengthen_laugh_and_keep_exclaims():
    char = make_char()          # haha_len [2, 3]、exclaim_collapse 1.0
    ov = M.post_overrides([{"k": M.HAHA_LONG, "kind": "laugh_long", "meta": {"len": 8}},
                           {"k": "！！！", "kind": "punct"}], char)
    assert ov["haha_len"][1] >= 6 and ov["haha_len"][0] <= ov["haha_len"][1]
    assert ov["exclaim_collapse"] == 0.5
    rng = random.Random(3)
    st, rel = CharacterState("c1", mood=0.0, energy=0.5), Relationship("c1", 1)
    lens = {len(postprocess("哈哈", plan="normal", char=char, state=st, rel=rel, rng=rng, cfg=CFG, habits=ov)[0])
            for _ in range(200)}
    assert max(lens) >= 6
    lens0 = {len(postprocess("哈哈", plan="normal", char=char, state=st, rel=rel, rng=rng, cfg=CFG)[0])
             for _ in range(200)}
    assert max(lens0) <= 3


# ---------------------------------------------------------------- 越熟越隨便
def test_casualness_is_smooth_and_zero_when_not_familiar():
    vals = [casualness(Relationship("c", 1, familiarity=f)) for f in range(0, 101)]
    assert vals[5] == 0.0 and vals[25] == 0.0 and vals[75] == 1.0 and vals[100] == 1.0
    assert abs(vals[50] - 0.5) < 1e-9
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    assert max(b - a for a, b in zip(vals, vals[1:])) < 0.04          # 沒有階梯
    assert casualness(Relationship("c", 1, familiarity=90, tension=0.5)) == 0.0
    assert casualness(Relationship("c", 1, familiarity=90), mult=0.5) == 0.5


def _pp(text, rng, fam, **kw):
    char = Obj({"texting_habits": {"period_drop": 0.5, "exclaim_collapse": 0.6, "tilde": 0.0, "bubble_split": 0.4,
                                   "haha_len": [2, 4]}})
    st = CharacterState("c", mood=0.0, energy=0.5)
    rel = Relationship("c", 1, affection=30.0, familiarity=fam)
    return postprocess(text, plan="deep", char=char, state=st, rel=rel, rng=rng, cfg=CFG, **kw)


def test_postprocess_unchanged_when_not_familiar():
    text = "好喔。那我先去洗澡了，等等再聊。\n今天真的好累！！！哈哈哈"
    for seed in range(30):
        a = _pp(text, random.Random(seed), 5.0)
        b = _pp(text, random.Random(seed), 20.0)
        c = _pp(text, random.Random(seed), 90.0, casual=0.0)
        assert a == b == c


def test_postprocess_more_casual_when_close():
    rng = random.Random(11)
    kept_far = sum(_pp("好喔。", rng, 5.0)[0].endswith("。") for _ in range(1000)) / 1000
    kept_near = sum(_pp("好喔。", rng, 95.0)[0].endswith("。") for _ in range(1000)) / 1000
    assert 0.42 <= kept_far <= 0.58 and kept_near < 0.25
    long = "我今天去了公司開會，然後下班就直接回家了"
    split_far = sum(len(_pp(long, rng, 5.0)) == 2 for _ in range(1000)) / 1000
    split_near = sum(len(_pp(long, rng, 95.0)) == 2 for _ in range(1000)) / 1000
    assert split_near > split_far + 0.08
    inner = [_pp("好喔。那我先去洗澡", rng, 95.0) for _ in range(300)]
    assert any(o == ["好喔 那我先去洗澡"] for o in inner)
    assert all("好喔 那" not in "".join(_pp("好喔。那我先去洗澡", rng, 5.0)) for _ in range(200))
    crisis = _pp("可以打 1925。安心專線有人陪你", rng, 95.0, casual=1.0, habits={"bubble_split": 0.0})
    assert "1925。安心" in "".join(crisis)


def test_casual_hint_levels():
    ch = make_char()
    assert M.casual_hint(ch, rel_of(10, "stranger")) == ""
    assert M.casual_hint(ch, rel_of(90, "stranger")) == ""          # 很常聊但沒好感：describe 說還不熟
    mid = M.casual_hint(ch, rel_of(50))
    assert "隨意一點" in mid and "暱稱" not in mid
    hi = M.casual_hint(ch, rel_of(90, "close"))
    assert "省略稱呼" in hi and "暱稱" not in hi
    assert "暱稱" in M.casual_hint(ch, rel_of(90, "close", nickname="阿明仔"))
    assert "阿明仔" not in M.casual_hint(ch, rel_of(90, "close", nickname="阿明仔"))   # 暱稱本身 describe 已經說過
    assert M.casual_hint(ch, rel_of(90, "close", tension=0.6)) == ""
    stiff = make_char(texting_habits={"casual": 0.0})
    assert M.casual_hint(stiff, rel_of(90, "close")) == ""


# ---------------------------------------------------------------- mixin（真 DB）
async def _seed(db, now, days, texts, **kw):
    for d in range(days, 0, -1):
        for i, t in enumerate(texts):
            await put(db, t, now - d * DAY + i * 60, **kw)


@pytest.mark.asyncio
async def test_adopts_slowly_then_hints(db, clock):
    ctx = make_ctx(db, clock)
    p = P(ctx)
    char = make_char()
    now = clock.now()
    await _seed(db, now, 6, ["笑死", "笑死 XD", "笑死 今天好熱"])
    calm = Appraisal()
    # 不熟：不掃描、不學、不抽亂數
    ctx.rng = StubRng(0, values=[0.0])
    assert await p._mimic_hints(char, 1, rel_of(10, "stranger"), calm, "normal", False) == []
    assert ctx.rng.values == [0.0] and await db.fetchone("SELECT 1 FROM kv WHERE key='mimic:c1:1'") is None
    # 夠熟了（過了快取時間）：學會最招牌的一個，這輪剛好提示
    clock.advance(3601)
    out = await p._mimic_hints(char, 1, rel_of(60), calm, "normal", False)
    assert any("「笑死」" in h for h in out), out
    st = json.loads((await db.fetchone("SELECT value FROM kv WHERE key='mimic:c1:1'"))["value"])
    assert [h["k"] for h in st["habits"]] == ["笑死"]
    assert "mimic_adopt" in await decisions(db)
    # 剛學完：就算重掃也不會馬上學第二個
    e = await p._mimic_state(char, 1, rel_of(60), fresh=True)
    assert [h["k"] for h in e["state"]["habits"]] == ["笑死"]
    # 之後又聊了 5 天 → 學第二個
    t0 = clock.now()
    for d in range(1, 6):
        await put(db, "笑死 XD", t0 + d * DAY - 7200)
    clock.advance(5 * DAY)
    e = await p._mimic_state(char, 1, rel_of(62), fresh=True)
    assert [h["k"] for h in e["state"]["habits"]] == ["笑死", "XD"]


@pytest.mark.asyncio
async def test_cache_ttl_avoids_rescanning(db, clock):
    ctx = make_ctx(db, clock)
    p = P(ctx)
    char = make_char()
    await _seed(db, clock.now(), 6, ["笑死"])
    e1 = await p._mimic_state(char, 1, rel_of(60))
    clock.advance(600)
    e2 = await p._mimic_state(char, 1, rel_of(60))
    assert e2 is e1
    clock.advance(3600)
    assert (await p._mimic_state(char, 1, rel_of(60))) is not e1


@pytest.mark.asyncio
async def test_distress_turns_everything_off(db, clock):
    ctx = make_ctx(db, clock)
    p = P(ctx)
    char = make_char()
    await _seed(db, clock.now(), 6, ["笑死", "哈哈哈哈哈哈哈"])
    ctx.rng = StubRng(0, values=[0.0] * 5)
    await p._mimic_state(char, 1, rel_of(90, "close"))
    sad = Appraisal(distress_level=0.6)
    assert await p._mimic_hints(char, 1, rel_of(90, "close"), sad, "normal", False) == []
    assert p._mimic_post(char, 1, rel_of(90, "close"), sad) == {"casual": 0.0}
    calm = p._mimic_post(char, 1, rel_of(90, "close"), Appraisal())
    assert calm.get("habits", {}).get("haha_len")             # 學會笑很長 → 後處理跟著改


@pytest.mark.asyncio
async def test_guild_uses_only_the_replied_users_habits(db, clock):
    ctx = make_ctx(db, clock)
    p = P(ctx)
    char = make_char()
    await _seed(db, clock.now(), 6, ["笑死", "笑死啦"], uid=2, guild=9)
    await _seed(db, clock.now(), 6, ["好", "嗯"], uid=1, guild=9)
    ctx.rng = StubRng(0, values=[0.0] * 5)
    r1 = Relationship("c1", 1, familiarity=60, stage="acquaintance")
    r2 = Relationship("c1", 2, familiarity=60, stage="acquaintance")
    out1 = await p._mimic_hints(char, 1, r1, Appraisal(), "normal", True)
    assert not any("笑死" in h for h in out1)
    out2 = await p._mimic_hints(char, 2, r2, Appraisal(), "normal", True)
    assert any("「笑死」" in h and "正在回的這個人" in h for h in out2), out2


@pytest.mark.asyncio
async def test_recently_used_habit_is_not_hinted_again(db, clock):
    ctx = make_ctx(db, clock)
    p = P(ctx)
    char = make_char()
    await _seed(db, clock.now(), 6, ["笑死"])
    await put(db, "笑死 你很誇張", clock.now() - 60, role="assistant", scope="dm:1")
    ctx.rng = StubRng(0, values=[0.0] * 5)
    out = await p._mimic_hints(char, 1, rel_of(60), Appraisal(), "normal", False)
    assert not any("笑死" in h for h in out)


@pytest.mark.asyncio
async def test_mimicry_zero_never_learns_and_habits_fade(db, clock):
    ctx = make_ctx(db, clock)
    p = P(ctx)
    await _seed(db, clock.now(), 6, ["笑死"])
    stone = make_char(temperament={"mimicry": 0.0})
    e = await p._mimic_state(stone, 1, rel_of(95, "close"))
    assert e["state"].get("habits") in (None, []) and e["scan"] is None
    char = make_char()
    e = await p._mimic_state(char, 1, rel_of(60), fresh=True)
    assert [h["k"] for h in e["state"]["habits"]] == ["笑死"]
    clock.advance(40 * DAY)                      # 對方一個多月沒再講
    e = await p._mimic_state(char, 1, rel_of(60), fresh=True)
    assert e["state"]["habits"] == [] and "mimic_fade" in await decisions(db)


@pytest.mark.asyncio
async def test_no_rng_drawn_without_habits_and_describe(db, clock):
    ctx = make_ctx(db, clock)
    p = P(ctx)
    char = make_char()
    ctx.rng = StubRng(0, values=[0.0])
    await p._mimic_hints(char, 1, rel_of(60), Appraisal(), "normal", False)
    assert ctx.rng.values == [0.0]
    await _seed(db, clock.now(), 6, ["笑死", "欸 真假"])
    await ctx.rel.get("c1", 1)
    await db.execute("UPDATE relationships SET familiarity=60, stage='acquaintance' WHERE character_id='c1'")
    txt = await p.mimic_describe(char, 1)
    assert "mimicry 0.50" in txt and "笑死" in txt and "欸" in txt     # 欸 是角色自己的口頭禪 → 列在不學
    assert await db.fetchone("SELECT 1 FROM kv WHERE key='mimic:c1:1'") is None   # 只看不寫
