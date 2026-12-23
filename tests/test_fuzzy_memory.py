"""想起來的事會隨時間變模糊：companion/memory/fuzzy.py 與 Retriever.render。"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import pytest_asyncio

from companion.memory import MemorySystem, fuzzy
from companion.memory.fuzzy import CLEAR, FUZZY, FUZZY_MARK, FUZZY_RULE, VAGUE, VAGUE_MARK
from companion.memory.retrieve import recency, relative_time
from companion.types import Obj

TZ = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 23, 15, 0, tzinfo=TZ).timestamp()
DAY = 86400.0
BANNED = ("記憶", "紀錄", "資料庫")
CHAR = Obj({"id": "ahqing", "name": "阿晴"})
U = 111


def mem(**kw):
    d = {"id": 1, "importance": 1, "access_count": 1, "created_at": NOW - 200 * DAY, "updated_at": None,
         "content": "他去台南玩，吃了牛肉湯", "category": "event", "sensitivity": "normal", "keywords": [],
         "emotion": "", "score": 0.6}
    d.update(kw)
    if d["updated_at"] is None:
        d["updated_at"] = d["created_at"]
    return d


def haze(m, *, now=NOW, char="ahqing", strength=1.0, revised=False):
    r = recency(fuzzy.fresh_ts(m), now, m["importance"], m["access_count"])
    return fuzzy.assess(char, m, now, TZ, retention=r, strength=strength, revised=revised)


# ------------------------------------------------------------------ 層級
def test_old_trivia_blurs_and_recent_general_stays_clear():
    assert haze(mem(importance=1, created_at=NOW - 200 * DAY)).tier == FUZZY
    assert haze(mem(importance=3, created_at=NOW - 20 * DAY)).tier == CLEAR
    assert haze(mem(importance=3, created_at=NOW - 30 * DAY, id=7)).tier == CLEAR
    # 一般的事放了大半年、又很少想起 → 不會是清楚的
    assert haze(mem(importance=3, created_at=NOW - 200 * DAY)).tier in (VAGUE, FUZZY)


def test_recalled_often_stays_sharper():
    def fuzzy_share(ac):
        return sum(haze(mem(id=i, importance=3, access_count=ac, created_at=NOW - 300 * DAY)).tier == FUZZY
                   for i in range(200))
    assert fuzzy_share(12) < fuzzy_share(1)
    assert fuzzy_share(12) == 0


def test_strong_cue_is_clearer():
    blur = lambda s: haze(mem(importance=2, created_at=NOW - 60 * DAY, score=s)).blur
    assert blur(0.95) < blur(0.46)


@pytest.mark.parametrize("kw", [
    {"importance": 4}, {"importance": 5},
    {"category": "promise"}, {"category": "self"},
    {"sensitivity": "private"},
    {"content": "他對花生過敏"},
    {"content": "他阿嬤去年過世了"},
    {"content": "他的生日是 3/14"},
    {"content": "他在吃抗憂鬱的藥"},
    {"content": "他騎車出過車禍"},
    {"keywords": ["氣喘"]},
    {"emotion": "很難過"},
    {"created_at": NOW - 10 * DAY},                               # 最近的
    {"created_at": NOW - 300 * DAY, "updated_at": NOW - 5 * DAY},  # 很久以前說過，但前幾天又被提起
])
def test_never_blurred(kw):
    h = haze(mem(**kw))
    assert h.tier == CLEAR and h.reason


def test_recently_corrected_stays_clear_for_a_while():
    m = mem(importance=1, created_at=NOW - 40 * DAY)
    assert haze(m).tier != CLEAR
    assert haze(m, revised=True).tier == CLEAR
    old = mem(importance=1, created_at=NOW - 200 * DAY)
    assert haze(old, revised=True).tier == FUZZY          # 更正很久以前的事，不會永遠清楚


def test_stable_within_a_day_and_not_global_random():
    ms = [mem(id=i, importance=2, created_at=NOW - 45 * DAY) for i in range(60)]
    random.seed(1)
    a = [haze(m).tier for m in ms]
    random.seed(999)
    b = [haze(m, now=NOW + 3 * 3600).tier for m in ms]        # 同一個本地日期、幾小時後
    assert a == b
    days = [[haze(m, now=NOW + d * DAY).tier for m in ms] for d in range(1, 8)]
    assert any(t != a for t in days)                           # 換天會有起伏
    assert len({t for row in days for t in row} | set(a)) >= 2


def test_seed_depends_on_character_memory_and_local_date():
    s = fuzzy.day_seed("ahqing", 1, NOW, TZ)
    assert s == fuzzy.day_seed("ahqing", 1, NOW + 3600, TZ)
    assert s != fuzzy.day_seed("xiaoyu", 1, NOW, TZ)
    assert s != fuzzy.day_seed("ahqing", 2, NOW, TZ)
    assert s != fuzzy.day_seed("ahqing", 1, NOW + DAY, TZ)
    assert 0.0 <= s < 1.0


def test_strength_scales_blur():
    ms = [mem(id=i, importance=2, created_at=NOW - 40 * DAY) for i in range(100)]
    rank = lambda st: sum(fuzzy.RANK[haze(m, strength=st).tier] for m in ms)
    assert rank(0.3) < rank(1.0) < rank(2.0)


def test_read_cfg_defaults_and_overrides():
    assert fuzzy.read_cfg(Obj({})) == (True, 1.0)
    assert fuzzy.read_cfg(Obj({"memory": {"recall_k": 5}})) == (True, 1.0)
    assert fuzzy.read_cfg(Obj({"memory": {"fuzzy_enabled": False}}))[0] is False
    assert fuzzy.read_cfg(Obj({"memory": {"fuzzy_enabled": "false"}}))[0] is False
    assert fuzzy.read_cfg(Obj({"memory": {"fuzzy_enabled": None, "fuzzy_strength": None}})) == (True, 1.0)
    assert fuzzy.read_cfg(Obj({"memory": {"fuzzy_strength": 0}}))[0] is False
    assert fuzzy.read_cfg(Obj({"memory": {"fuzzy_strength": "abc"}})) == (True, 1.0)
    assert fuzzy.read_cfg(Obj({"memory": {"fuzzy_strength": 99}})) == (True, 3.0)
    assert fuzzy.read_cfg(None) == (True, 1.0)


# ------------------------------------------------------------------ 措辭
def test_wording_is_approximate_and_never_mentions_storage():
    for age in (8, 15, 25, 40, 50, 70, 100, 130, 200, 250, 300, 370, 400, 500, 800, 1200):
        ts = NOW - age * DAY
        for seed in (0.0, 0.3, 0.6, 0.95):
            for t in (fuzzy.approx_time(ts, NOW, TZ, seed=seed), fuzzy.hazy_time(ts, NOW, TZ, seed=seed)):
                assert t and not any(ch.isdigit() for ch in t)
                assert "週前" not in t and "天前" not in t
                assert not any(b in t for b in BANNED)
    assert fuzzy.approx_time(NOW - 40 * DAY, NOW, TZ, seed=0.0) == "好像是上個月"
    assert "秋天" in fuzzy.approx_time(NOW - 100 * DAY, NOW, TZ, seed=0.9)     # 九月中 → 今年秋天
    assert fuzzy.approx_time(NOW - 300 * DAY, NOW, TZ, seed=0.9) == "好像是今年年初的時候"
    assert not any(b in FUZZY_RULE for b in BANNED)
    assert not any(b in VAGUE_MARK + FUZZY_MARK for b in BANNED)
    assert VAGUE_MARK in FUZZY_RULE and FUZZY_MARK in FUZZY_RULE


def test_render_line_keeps_content_untouched():
    ts = NOW - 200 * DAY
    exact = relative_time(ts, NOW, TZ)
    c = "他去台南玩，吃了牛肉湯"
    assert fuzzy.render_line(CLEAR, c, ts, NOW, TZ, exact=exact) == f"{exact}：{c}"
    v = fuzzy.render_line(VAGUE, c, ts, NOW, TZ, exact=exact, seed=0.0)
    assert v.endswith(c + VAGUE_MARK) and exact not in v
    assert fuzzy.render_line(VAGUE, "喜歡貓", ts, NOW, TZ, exact=exact).endswith("：喜歡貓")   # 短短一句不用標
    f = fuzzy.render_line(FUZZY, c, ts, NOW, TZ, exact=exact)
    assert f.startswith(FUZZY_MARK) and f.endswith("：" + c)


def test_sharpen_lines_removes_hedges():
    lines = [f"{FUZZY_MARK}很久以前：他去台南玩", f"好像是上個月：他去台南玩，吃了牛肉湯{VAGUE_MARK}",
             "大概兩個月前吧：喜歡貓", "三週前：他養了一隻貓叫麻糬"]
    assert fuzzy.sharpen_lines(lines) == ["很久以前：他去台南玩", "上個月：他去台南玩，吃了牛肉湯",
                                          "大概兩個月前：喜歡貓", "三週前：他養了一隻貓叫麻糬"]
    assert fuzzy.sharpen_lines([]) == []


# ------------------------------------------------------------------ 接上 Retriever（真的 DB、假的嵌入）
class LLM:
    DIM = 64

    def __init__(self):
        self.calls = []

    async def embed(self, texts):
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t:
                out[i, ord(ch) % self.DIM] += 1
            out[i] /= max(1e-9, float(np.linalg.norm(out[i])))
        return out

    async def chat_json(self, *a, **kw):   # 模糊不能多呼叫模型
        self.calls.append(kw.get("purpose"))
        raise AssertionError("no LLM calls expected")

    async def chat(self, *a, **kw):
        self.calls.append("chat")
        raise AssertionError("no LLM calls expected")


def make_cfg(**mem_kw):
    m = {"recall_k": 8, "recall_min_score": 0.1, "extract_every_msgs": 10, "extract_idle_min": 15,
         "dup_cos": 0.8, "weights": {"cos": 0.6, "recency": 0.15, "importance": 0.15, "keyword": 0.1}}
    m.update(mem_kw)
    return Obj({"memory": m, "models": {"embed": "fake"}, "behavior": {"timezone": "Asia/Taipei"},
                "reasoning": {"extraction": {"effort": "low"}}})


@pytest_asyncio.fixture
async def env(db, clock):
    clock.t = NOW
    llm = LLM()
    ms = MemorySystem(db, llm, clock, random.Random(1), make_cfg())
    await ms.start()
    yield ms, db, clock, llm
    await ms.stop()


async def add_mem(ms, text, *, imp=3, age_days=0.0, sens="normal", category="event"):
    saved = ms.clock.t
    ms.clock.t = saved - age_days * DAY
    vec = (await ms.llm.embed([text]))[0]
    mid = await ms.store.add(character_id=CHAR.id, subject_user_id=U, guild_id=None, category=category,
                             content=text, keywords=[], importance=imp, sensitivity=sens, emotion="", vec=vec)
    ms.clock.t = saved
    return mid


def line_of(lines, text):
    hit = [x for x in lines if x.endswith(text) or x.endswith(text + VAGUE_MARK)]
    assert hit, lines
    return hit[0]


async def test_recall_renders_three_kinds(env):
    ms, db, clock, llm = env
    fresh = "他今天在學做蛋餅"
    big = "他養的柴犬叫做小黑"
    trivia = "他說過那間拉麵店的湯太鹹，麵也普通"
    await add_mem(ms, fresh, imp=3)
    await add_mem(ms, big, imp=5, age_days=200)
    await add_mem(ms, trivia, imp=1, age_days=200)
    r = ms.retriever
    assert line_of(await r.recall(CHAR.id, U, fresh, in_guild=False), fresh) == f"今天：{fresh}"
    exact_old = relative_time(NOW - 200 * DAY, NOW, TZ)          # 設定的時區是 Asia/Taipei（UTC+8）
    assert exact_old == "七個月前"
    assert line_of(await r.recall(CHAR.id, U, big, in_guild=False), big) == f"{exact_old}：{big}"
    t = line_of(await r.recall(CHAR.id, U, trivia, in_guild=False), trivia)
    assert t.startswith(FUZZY_MARK) and exact_old not in t
    assert llm.calls == []


async def test_same_day_never_gets_blurrier(env):
    ms, db, clock, llm = env
    trivia = "他說過那間拉麵店的湯太鹹，麵也普通"
    mid = await add_mem(ms, trivia, imp=1, age_days=200)
    r = ms.retriever
    ranks = []
    for i in range(8):
        clock.t = NOW + i * 600
        line = line_of(await r.recall(CHAR.id, U, trivia, in_guild=False), trivia)
        ranks.append(2 if line.startswith(FUZZY_MARK) else 0 if "個月前：" in line else 1)
    assert ranks == sorted(ranks, reverse=True)            # 越想越清楚，不會反過來
    # 今天稍早想起來是清楚的 → 今天剩下的時間都清楚；昨天的不算數
    today = datetime.fromtimestamp(clock.t, TZ).date().isoformat()
    r._haze[(CHAR.id, mid)] = (today, CLEAR)
    assert line_of(await r.recall(CHAR.id, U, trivia, in_guild=False), trivia).startswith("七個月前：")
    r._haze[(CHAR.id, mid)] = ("2000-01-01", CLEAR)
    hits = [dict(m) for m in ms.store.candidates(CHAR.id, U, False)[0] if m["id"] == mid]
    for h in hits:
        h["access_count"], h["score"] = 1, 0.5
    assert (await r.hazes(CHAR.id, hits))[0].tier == FUZZY


async def test_recently_corrected_version_stays_clear(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他每天喝兩杯咖啡", imp=1, age_days=300)
    new = await add_mem(ms, "他改成每天喝一杯咖啡", imp=1, age_days=40)
    await ms.store.supersede(old, new)
    plain = await add_mem(ms, "他改成每天喝一杯紅茶", imp=1, age_days=40)
    lines = await ms.retriever.recall(CHAR.id, U, "他改成每天喝一杯咖啡", in_guild=False)
    assert line_of(lines, "他改成每天喝一杯咖啡") == "一個月前：他改成每天喝一杯咖啡"
    lines = await ms.retriever.recall(CHAR.id, U, "他改成每天喝一杯紅茶", in_guild=False)
    assert line_of(lines, "他改成每天喝一杯紅茶") != "一個月前：他改成每天喝一杯紅茶"
    assert plain


async def test_disabled_by_config_and_sharp_mode(env, db, clock):
    ms, _, _, llm = env
    trivia = "他說過那間拉麵店的湯太鹹，麵也普通"
    await add_mem(ms, trivia, imp=1, age_days=200)
    hits = await ms.retriever.search(CHAR.id, U, trivia, in_guild=False)
    sharp = await ms.retriever.render(CHAR.id, hits, sharp=True)
    assert line_of(sharp, trivia) == f"七個月前：{trivia}"
    off = MemorySystem(db, llm, clock, random.Random(1), make_cfg(fuzzy_enabled=False))
    await off.start()
    assert line_of(await off.retriever.recall(CHAR.id, U, trivia, in_guild=False), trivia) == f"七個月前：{trivia}"
    await off.stop()
    zero = MemorySystem(db, llm, clock, random.Random(1), make_cfg(fuzzy_strength=0))
    await zero.start()
    assert line_of(await zero.retriever.recall(CHAR.id, U, trivia, in_guild=False), trivia) == f"七個月前：{trivia}"
    await zero.stop()


async def test_private_stays_out_of_guild_and_clear_in_dm(env):
    ms, db, clock, llm = env
    secret = "他跟女朋友吵架後分開了一陣子"
    await add_mem(ms, secret, imp=2, age_days=200, sens="private")
    assert not any(secret in x for x in await ms.retriever.recall(CHAR.id, U, secret, in_guild=True))
    assert line_of(await ms.retriever.recall(CHAR.id, U, secret, in_guild=False), secret) == f"七個月前：{secret}"


async def test_haze_report_for_debug(env):
    ms, db, clock, llm = env
    await add_mem(ms, "他說過那間拉麵店的湯太鹹，麵也普通", imp=1, age_days=200)
    await add_mem(ms, "他跟女朋友吵架後分開了一陣子", imp=2, age_days=200, sens="private")
    rep = await ms.retriever.haze_report(CHAR.id, U)
    assert len(rep) == 2 and any("模糊" in x for x in rep)
    assert not any("女朋友" in x for x in rep)                  # 私密的不顯示內容
    assert ms.retriever._haze == {}                             # 除錯不寫當日快取
