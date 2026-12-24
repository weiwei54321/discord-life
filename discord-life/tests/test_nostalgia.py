"""共同回憶的懷舊提示（companion/memory/nostalgia.py 與 MemorySystem.recall 的接線）。"""
from __future__ import annotations

import asyncio
import json
import random
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import pytest_asyncio

from companion.memory import MemorySystem, fuzzy, nostalgia
from companion.memory.nostalgia import MARK
from companion.types import Obj

TZ = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 23, 15, 0, tzinfo=TZ).timestamp()
DAY = 86400.0
CHAR = Obj({"id": "ahqing", "name": "阿晴"})
U = 111
BANNED = ("記憶", "紀錄", "資料庫")

SCHEMA = """
CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, guild_id INT, channel_id INT,
 author_id INT, role TEXT, content TEXT, discord_msg_id INT, created_at REAL, extracted INT DEFAULT 0, scope_key TEXT);
CREATE TABLE memories(id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, subject_user_id INT, guild_id INT,
 category TEXT, content TEXT, keywords TEXT, importance INT, sensitivity TEXT, emotion TEXT, created_at REAL,
 updated_at REAL, last_accessed_at REAL, access_count INT DEFAULT 0, superseded_by INT, embedding BLOB,
 embedding_model TEXT, due_at REAL, followup_question TEXT, followup_done INT DEFAULT 0, last_spoken_at REAL);
CREATE TABLE kv(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE core_profiles(character_id TEXT, user_id INT, content TEXT, updated_at REAL,
 PRIMARY KEY(character_id,user_id));
CREATE TABLE diaries(id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, user_id INT, period TEXT,
 start_at REAL, end_at REAL, content TEXT, embedding BLOB, created_at REAL);
"""


class FakeDB:
    def __init__(self):
        self.c = sqlite3.connect(":memory:")
        self.c.row_factory = lambda cur, row: {d[0]: v for d, v in zip(cur.description, row)}
        self.c.executescript(SCHEMA)

    async def execute(self, sql, params=()):
        cur = self.c.execute(sql, tuple(params))
        self.c.commit()
        return cur.lastrowid

    async def executemany(self, sql, seq):
        self.c.executemany(sql, seq)
        self.c.commit()

    async def fetchone(self, sql, params=()):
        return self.c.execute(sql, tuple(params)).fetchone()

    async def fetchall(self, sql, params=()):
        return self.c.execute(sql, tuple(params)).fetchall()


class FakeClock:
    def __init__(self, t=NOW):
        self.t = t

    def now(self):
        return self.t

    async def sleep(self, s):
        await asyncio.sleep(3600)


class FakeLLM:
    DIM = 64

    async def embed(self, texts):
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t:
                out[i, ord(ch) % self.DIM] += 1
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    async def chat_json(self, *a, **kw):
        raise AssertionError("no LLM calls expected")


class AlwaysRng(random.Random):
    """每次都「中」：random() 回 0，間隔固定取最小值，方便測頻率。"""

    def random(self):
        return 0.0

    def randint(self, a, b):
        return a


def make_cfg(**mem_kw):
    m = {"recall_k": 5, "recall_min_score": 0.45, "extract_every_msgs": 10, "extract_idle_min": 15,
         "dup_cos": 0.8, "weights": {"cos": 0.6, "recency": 0.15, "importance": 0.15, "keyword": 0.1}}
    m.update(mem_kw)
    return Obj({"memory": m, "models": {"embed": "fake"}, "behavior": {"timezone": "Asia/Taipei"},
                "reasoning": {"extraction": {"effort": "low"}}})


@pytest_asyncio.fixture
async def env():
    db, clock = FakeDB(), FakeClock()
    ms = MemorySystem(db, FakeLLM(), clock, AlwaysRng(1), make_cfg())
    await ms.start()
    yield ms, db, clock
    await ms.stop()


async def add_mem(ms, text, *, imp=3, age_days=60.0, sens="normal", category="event", emotion="", user=U,
                  kws=()):
    saved = ms.clock.t
    ms.clock.t = saved - age_days * DAY
    vec = (await ms.llm.embed([text]))[0]
    mid = await ms.store.add(character_id=CHAR.id, subject_user_id=user, guild_id=None, category=category,
                             content=text, keywords=list(kws), importance=imp, sensitivity=sens, emotion=emotion,
                             vec=vec)
    ms.clock.t = saved
    return mid


async def turns(ms, n, query="zzzz qqqq", *, user=U, in_guild=False, step=60.0, distress=None):
    """模擬 n 輪對話（每輪前進 step 秒），回傳每輪的懷舊提示（沒有就是 None）。"""
    out = []
    for _ in range(n):
        ms.clock.t += step
        lines = await ms.recall(CHAR, user, query, in_guild=in_guild, distress=distress)
        out.append(next((x for x in lines if x.startswith(MARK)), None))
    return out


def m(**kw):
    d = {"id": 1, "category": "event", "content": "他去墾丁衝浪結果被浪打到吃了一嘴沙", "keywords": [],
         "importance": 3, "sensitivity": "normal", "emotion": "", "created_at": NOW - 60 * DAY,
         "updated_at": NOW - 60 * DAY, "last_spoken_at": None}
    d.update(kw)
    return d


# ------------------------------------------------------------------ 挑選條件
def test_eligible_basic():
    assert nostalgia.eligible(m(), NOW)
    assert nostalgia.eligible(m(category="joke", importance=2), NOW)
    assert nostalgia.eligible(m(importance=2, emotion="很好笑"), NOW)


@pytest.mark.parametrize("kw", [
    {"category": "self"}, {"category": "promise"}, {"category": "preference"}, {"category": "fact"},
    {"created_at": NOW - 10 * DAY, "updated_at": NOW - 10 * DAY},     # 太近
    {"created_at": NOW - 400 * DAY, "updated_at": NOW - 400 * DAY},   # 超過一年
    {"updated_at": NOW - 5 * DAY},                                    # 最近又被提起
    {"last_spoken_at": NOW - 20 * DAY},                               # 最近說出口過
    {"importance": 1, "category": "joke"},                            # 瑣事
    {"importance": 2},                                                # 沒情緒、不有趣、不重要
    {"created_at": 0, "updated_at": 0},
])
def test_not_eligible(kw):
    assert not nostalgia.eligible(m(**kw), NOW)


@pytest.mark.parametrize("kw", [
    {"sensitivity": "private"},
    {"content": "他阿嬤去年過世了"},
    {"content": "他騎車出了車禍住院"},
    {"content": "他被前任家暴過"},
    {"content": "他說過想自殺"},
    {"content": "他被性侵過"},
    {"content": "他的生日在三月"},
    {"keywords": ["憂鬱"]},
])
def test_sensitive_never_picked(kw):
    assert nostalgia.sensitive(m(**kw))
    assert not nostalgia.eligible(m(**kw), NOW)


def test_joke_with_xiaosi_not_treated_as_trauma():
    assert nostalgia.eligible(m(category="joke", content="他把鹽當糖加進咖啡，笑死"), NOW)


def test_cooldown_in_eligible():
    assert not nostalgia.eligible(m(id=5), NOW, {"5": NOW - 30 * DAY})
    assert nostalgia.eligible(m(id=5), NOW, {"5": NOW - 61 * DAY})
    assert nostalgia.eligible(m(id=5), NOW, {"6": NOW - 1 * DAY})


def test_sad_event_rendered_as_care_not_joke():
    sad = m(content="他跟女友分手，那陣子很低落", emotion="難過")
    assert nostalgia.is_sad(sad)
    line = nostalgia.render(sad, "兩個月前")
    assert line.startswith(MARK) and "關心" in line and "後來怎麼樣" in line and "不要拿來開玩笑" in line
    assert "還記得" not in line
    joke = nostalgia.render(m(category="joke", content="他把鹽當糖"), "三個月前")
    assert "還記得" in joke and "接不上就不要硬提" in joke
    for line in (nostalgia.render(sad, "x"), joke, nostalgia.render(m(), "x")):
        assert not any(b in line for b in BANNED)


def test_distressed():
    assert nostalgia.distressed("今天好開心", 0.6)
    assert not nostalgia.distressed("今天好開心", 0.2)
    assert not nostalgia.distressed("今天好開心")
    assert nostalgia.distressed("我好難過，一直想哭")
    assert nostalgia.distressed("我不想活了")


def test_sharpen_lines_drops_nostalgia():
    lines = ["三週前：他喜歡拉麵", nostalgia.render(m(), "兩個月前")]
    assert fuzzy.sharpen_lines(lines) == ["三週前：他喜歡拉麵"]


# ------------------------------------------------------------------ 接線、頻率、冷卻
@pytest.mark.asyncio
async def test_frequency_warmup_and_gap(env):
    ms, db, clock = env
    for i in range(12):
        await add_mem(ms, f"他第{i}次去夜市套圈圈全部落空", category="joke", age_days=40 + i)
    got = await turns(ms, 30)
    fired = [i for i, x in enumerate(got) if x]
    assert fired and fired[0] == nostalgia.WARMUP_TURNS          # 前三輪不給，第四輪才可能
    gaps = [b - a for a, b in zip(fired, fired[1:])]
    assert gaps and min(gaps) >= nostalgia.GAP_MIN               # 每 5 輪以上才一次
    assert len(fired) <= 30 // nostalgia.GAP_MIN + 1


@pytest.mark.asyncio
async def test_real_rng_is_low_frequency():
    db, clock = FakeDB(), FakeClock()
    ms = MemorySystem(db, FakeLLM(), clock, random.Random(7), make_cfg())
    await ms.start()
    for i in range(40):
        await add_mem(ms, f"他第{i}次去夜市套圈圈全部落空", category="joke", age_days=30 + i)
    got = await turns(ms, 100)
    fired = [i for i, x in enumerate(got) if x]
    assert 3 <= len(fired) <= 100 // nostalgia.GAP_MIN
    assert all(b - a >= nostalgia.GAP_MIN for a, b in zip(fired, fired[1:]))
    await ms.stop()


@pytest.mark.asyncio
async def test_new_session_warms_up_again(env):
    ms, db, clock = env
    for i in range(5):
        await add_mem(ms, f"他第{i}次去夜市套圈圈全部落空", category="joke", age_days=40 + i)
    got = await turns(ms, 4)
    assert got[3]
    clock.t += 5 * 3600                                          # 隔了五小時：新的一段對話
    got = await turns(ms, 3)
    assert got == [None, None, None]


@pytest.mark.asyncio
async def test_cooldown_same_memory_60_days(env):
    ms, db, clock = env
    mid = await add_mem(ms, "他去墾丁衝浪結果被浪打到吃了一嘴沙", category="joke")
    got = await turns(ms, 4)
    assert got[3] and "墾丁" in got[3]
    row = await db.fetchone("SELECT value FROM kv WHERE key=?", (f"nostalgia:{CHAR.id}:{U}",))
    assert str(mid) in json.loads(row["value"])
    assert not any(await turns(ms, 30))                          # 只有這一條：冷卻中不會再挑
    clock.t += 61 * DAY                                          # 過了 60 天（記憶也還在一年內）
    got = await turns(ms, 4)
    assert got[3] and "墾丁" in got[3]


@pytest.mark.asyncio
async def test_distress_blocks(env):
    ms, db, clock = env
    await add_mem(ms, "他去墾丁衝浪結果被浪打到吃了一嘴沙", category="joke")
    assert not any(await turns(ms, 8, distress=0.8))
    assert not any(await turns(ms, 8, query="我今天好難過，一直想哭"))
    assert any(await turns(ms, 8))


@pytest.mark.asyncio
async def test_guild_and_sensitive_excluded(env):
    ms, db, clock = env
    await add_mem(ms, "他去墾丁衝浪結果被浪打到吃了一嘴沙", category="joke")
    assert not any(await turns(ms, 10, in_guild=True))          # 群組不給
    ms2_user = 222
    await add_mem(ms, "他跟家人大吵一架", sens="private", user=ms2_user, emotion="生氣")
    await add_mem(ms, "他阿公去年過世", user=ms2_user, emotion="難過")
    await add_mem(ms, "他自己說過喜歡香菜", category="self", user=ms2_user)
    await add_mem(ms, "他上週去爬山", user=ms2_user, age_days=7)
    assert not any(await turns(ms, 20, user=ms2_user))


@pytest.mark.asyncio
async def test_nostalgia_tracked_for_note_spoken(env):
    ms, db, clock = env
    mid = await add_mem(ms, "他去墾丁衝浪結果被浪打到吃了一嘴沙", category="joke")
    got = await turns(ms, 4)
    assert got[3]
    used = await ms.note_spoken(CHAR, U, "欸你還記得上次去墾丁衝浪吃了一嘴沙嗎哈哈")
    assert used == [mid]


@pytest.mark.asyncio
async def test_forget_and_forget_all(env):
    ms, db, clock = env
    a = await add_mem(ms, "他去墾丁衝浪結果被浪打到吃了一嘴沙", category="joke")
    await ms.forget(CHAR.id, U, a)
    assert not any(await turns(ms, 10))                          # forget 過的不會出現
    await add_mem(ms, "他第一次煮泡麵就把鍋子燒焦", category="joke")
    clock.t += 5 * 3600
    got = await turns(ms, 4)
    assert got[3] and "泡麵" in got[3]
    await ms.forget_all(CHAR.id, U)
    assert await db.fetchone("SELECT value FROM kv WHERE key=?", (f"nostalgia:{CHAR.id}:{U}",)) is None
    clock.t += 61 * DAY
    assert not any(await turns(ms, 20))                          # forget_all 後不會再出現


@pytest.mark.asyncio
async def test_can_be_disabled():
    db, clock = FakeDB(), FakeClock()
    ms = MemorySystem(db, FakeLLM(), clock, AlwaysRng(1), make_cfg(nostalgia_enabled=False))
    await ms.start()
    await add_mem(ms, "他去墾丁衝浪結果被浪打到吃了一嘴沙", category="joke")
    assert not any(await turns(ms, 10))
    await ms.stop()
