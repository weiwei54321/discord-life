"""模組 C（memory）測試：使用自備假物件，不碰網路、不 import companion.db/llm/clock。"""
from __future__ import annotations

import asyncio
import random
import sqlite3
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import pytest_asyncio

from companion.memory import MemorySystem, log_message, recent_messages, relative_time
from companion.types import Obj

pytestmark = pytest.mark.asyncio

TZ = timezone(timedelta(hours=8))
T0 = datetime(2026, 5, 1, 12, 0, tzinfo=TZ).timestamp()  # 週五
DAY = 86400.0

SCHEMA = """
CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, guild_id INT, channel_id INT,
 author_id INT, role TEXT, content TEXT, discord_msg_id INT, created_at REAL, extracted INT DEFAULT 0, scope_key TEXT);
CREATE TABLE memories(id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, subject_user_id INT, guild_id INT,
 category TEXT, content TEXT, keywords TEXT, importance INT, sensitivity TEXT, emotion TEXT, created_at REAL,
 updated_at REAL, last_accessed_at REAL, access_count INT DEFAULT 0, superseded_by INT, embedding BLOB,
 embedding_model TEXT, due_at REAL, followup_question TEXT, followup_done INT DEFAULT 0);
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
    def __init__(self, t=T0):
        self.t = t

    def now(self):
        return self.t

    async def sleep(self, s):
        await asyncio.sleep(3600)  # 背景迴圈在測試中不應自行前進；stop() 會取消


class FakeLLM:
    DIM = 64

    def __init__(self):
        self.script: list = []
        self.calls: list[dict] = []
        self.embed_calls = 0

    async def embed(self, texts):
        self.embed_calls += 1
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t:
                out[i, ord(ch) % self.DIM] += 1
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    async def chat_json(self, messages, schema, *, purpose, character_id=None, params=None, reasoning=None, **kw):
        self.calls.append({"purpose": purpose, "messages": messages, "reasoning": reasoning})
        if not self.script:
            raise AssertionError(f"unscripted chat_json call: {purpose}")
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt(messages) if callable(nxt) else nxt


def make_cfg(**mem):
    m = {"recall_k": 5, "recall_min_score": 0.45, "extract_every_msgs": 10, "extract_idle_min": 15,
         "dup_cos": 0.8, "weights": {"cos": 0.6, "recency": 0.15, "importance": 0.15, "keyword": 0.1}}
    m.update(mem)
    return Obj({"memory": m, "models": {"embed": "fake-embed"}, "behavior": {"timezone": "Asia/Taipei"},
                "reasoning": {"extraction": {"effort": "low"}, "utility": {"enabled": False}}})


CHAR = Obj({"id": "ahqing", "name": "阿晴"})
U = 111


@pytest_asyncio.fixture
async def env():
    db, clock, llm = FakeDB(), FakeClock(), FakeLLM()
    ms = MemorySystem(db, llm, clock, random.Random(1), make_cfg())
    await ms.start()
    yield ms, db, clock, llm
    await ms.stop()


async def add_mem(ms, text, *, user=U, char="ahqing", sens="normal", imp=3, kws=(), category="fact", age_days=0.0):
    clock = ms.clock
    saved = clock.t
    clock.t = saved - age_days * DAY
    vec = (await ms.llm.embed([text]))[0]
    mid = await ms.store.add(character_id=char, subject_user_id=user, guild_id=None, category=category,
                             content=text, keywords=list(kws), importance=imp, sensitivity=sens, emotion="",
                             vec=vec)
    clock.t = saved
    return mid


async def msg(db, clock, role, text, *, author=U, scope=f"dm:{U}", char="ahqing", guild=None, ch=1):
    return await log_message(db, clock, character_id=char, guild_id=guild, channel_id=ch, author_id=author,
                             role=role, content=text, discord_msg_id=0, scope_key=scope)


# ------------------------------------------------------------------ relative time
async def test_relative_time():
    now = T0
    f = lambda d: relative_time(now - d * DAY, now, TZ)
    assert f(0) == "今天"
    assert relative_time(now - 3600, now, TZ) == "今天"
    assert f(1) == "昨天" and f(2) == "前天"
    assert f(3) == "三天前" and f(6) == "六天前"
    assert f(7) == "一週前" and f(14) == "兩週前" and f(21) == "三週前"
    assert f(31) == "一個月前" and f(60) == "兩個月前" and f(92) == "三個月前"
    assert f(400) == "一年前" and f(800) == "兩年前"


# ------------------------------------------------------------------ retrieval
async def test_recall_scope_filters(env):
    ms, db, clock, llm = env
    pub = await add_mem(ms, "她最近在學吉他", imp=4)
    priv = await add_mem(ms, "她最近在學吉他但是心情很差去看醫生", sens="private", imp=5)
    other_user = await add_mem(ms, "她最近在學吉他", user=222)
    other_char = await add_mem(ms, "她最近在學吉他", char="xiaoyu")
    q = "她最近在學吉他"
    dm = await ms.recall(CHAR, U, q, in_guild=False)
    texts = " | ".join(dm)
    assert "學吉他" in texts and "心情很差" in texts
    assert len(dm) == 2  # 別的使用者/角色的不會進來
    guild = await ms.recall(CHAR, U, q, in_guild=True)
    assert len(guild) == 1 and "心情很差" not in guild[0]
    assert guild[0].startswith("今天：")


async def test_superseded_excluded_and_cache(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他住在台北")
    new = await add_mem(ms, "他搬到高雄了")
    assert ms.store.cache_size("ahqing") == 2
    await ms.store.supersede(old, new)
    assert ms.store.cache_size("ahqing") == 1
    res = await ms.recall(CHAR, U, "他住在台北", in_guild=False)
    assert all("台北" not in r for r in res)
    row = await db.fetchone("SELECT superseded_by FROM memories WHERE id=?", (old,))
    assert row["superseded_by"] == new
    # 重啟後從 DB 載入的快取與記憶體一致
    ms2 = MemorySystem(db, llm, clock, random.Random(1), make_cfg())
    await ms2.start()
    assert ms2.store.cache_size("ahqing") == 1
    await ms2.stop()


async def test_score_order_threshold_and_access(env):
    ms, db, clock, llm = env
    a = await add_mem(ms, "喜歡喝珍珠奶茶")
    await add_mem(ms, "週末會去爬山健行", imp=3)
    res = await ms.recall(CHAR, U, "喜歡喝珍珠奶茶", in_guild=False)
    assert len(res) == 1 and "珍珠奶茶" in res[0]  # 另一筆低於門檻被丟掉
    assert await ms.recall(CHAR, U, "zzzzzz qqqq", in_guild=False) == []
    row = await db.fetchone("SELECT access_count, last_accessed_at FROM memories WHERE id=?", (a,))
    assert row["access_count"] == 1


async def test_recency_and_importance_ordering(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "養了一隻柴犬叫麻糬", imp=1, age_days=60)
    new = await add_mem(ms, "養了一隻柴犬叫麻糬", imp=1, age_days=1)
    res = await ms.retriever.search("ahqing", U, "養了一隻柴犬叫麻糬", in_guild=False)
    assert [r["id"] for r in res] == [new, old]
    assert res[0]["score"] > res[1]["score"]
    # 重要度 5 幾乎不衰退：兩個月前的重要記憶勝過一天前的瑣事
    imp5 = await add_mem(ms, "對花生過敏", imp=5, age_days=60)
    triv = await add_mem(ms, "對花生過敏", imp=1, age_days=1)
    res = await ms.retriever.search("ahqing", U, "對花生過敏", in_guild=False, k=2)
    assert res[0]["id"] == imp5 and res[1]["id"] == triv


async def test_keyword_boost(env):
    ms, db, clock, llm = env
    plain = await add_mem(ms, "週末固定去游泳健身房", imp=3)
    kw = await add_mem(ms, "週末固定去游泳健身房", imp=3, kws=["泳"])
    res = await ms.retriever.search("ahqing", U, "游泳", in_guild=False, k=2)
    assert res and res[0]["id"] == kw


# ------------------------------------------------------------------ extraction
def item(content, **kw):
    d = {"content": content, "category": "fact", "importance": 3, "sensitivity": "normal",
         "keywords": [], "emotion": "", "subject_user_id": None, "follow_up": None}
    d.update(kw)
    return d


async def fill(db, clock, n=3):
    for i in range(n):
        await msg(db, clock, "user", f"我住在台北我在念書{i}")
        await msg(db, clock, "assistant", "是喔")


async def test_extraction_add_update_duplicate(env):
    ms, db, clock, llm = env
    await fill(db, clock)
    llm.script = [{"items": [item("他住在台北", keywords=["台北"], importance=3),
                             item("阿晴說她怕蟑螂", category="self")]}]
    n = await ms.extractor.extract_scope(CHAR, f"dm:{U}", U)
    assert n == 2
    assert (await db.fetchone("SELECT COUNT(*) c FROM messages WHERE extracted=0"))["c"] == 0
    cats = {r["category"] for r in await db.fetchall("SELECT category FROM memories")}
    assert cats == {"fact", "self"}
    old = (await db.fetchone("SELECT id FROM memories WHERE content='他住在台北'"))["id"]
    assert llm.calls[0]["reasoning"] == {"effort": "low"}

    # UPDATE → 新增並讓舊的被取代
    await msg(db, clock, "user", "我搬到台北市了")
    llm.script = [{"items": [item("他住在台北市", importance=4)]},
                  lambda m: {"action": "UPDATE", "target_id": old}]
    assert await ms.extractor.extract_scope(CHAR, f"dm:{U}", U) == 1
    new = (await db.fetchone("SELECT id, importance FROM memories WHERE content='他住在台北市'"))
    assert (await db.fetchone("SELECT superseded_by FROM memories WHERE id=?", (old,)))["superseded_by"] == new["id"]
    assert ms.store.cache_size("ahqing") == 2  # self + 新的

    # DUPLICATE → 不新增，舊的重要度/access 提升
    await msg(db, clock, "user", "對啊我住台北市")
    llm.script = [{"items": [item("他住在台北市", importance=5)]},
                  lambda m: {"action": "DUPLICATE", "target_id": new["id"]}]
    assert await ms.extractor.extract_scope(CHAR, f"dm:{U}", U) == 0
    row = await db.fetchone("SELECT importance, access_count FROM memories WHERE id=?", (new["id"],))
    assert row["importance"] == 5 and row["access_count"] == 1
    assert (await db.fetchone("SELECT COUNT(*) c FROM memories"))["c"] == 3


async def test_contradict_supersedes(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他不喝咖啡")
    await msg(db, clock, "user", "我現在每天都喝咖啡")
    llm.script = [{"items": [item("他不喝咖啡了現在每天喝咖啡")]},
                  {"action": "CONTRADICT", "target_id": old}]
    # 相似度不足 dup_cos 時不會問合併 → 直接 ADD；此處調低門檻讓它進入合併判斷
    ms.cfg.memory.raw()["dup_cos"] = 0.5
    await ms.extractor.extract_scope(CHAR, f"dm:{U}", U)
    assert (await db.fetchone("SELECT superseded_by FROM memories WHERE id=?", (old,)))["superseded_by"] is not None


async def test_low_similarity_skips_merge_call(env):
    ms, db, clock, llm = env
    await add_mem(ms, "他在台北工作")
    await msg(db, clock, "user", "我養了貓")
    llm.script = [{"items": [item("她養了兩隻橘貓叫年糕")]}]  # 只有一次 chat_json（無合併判斷）
    assert await ms.extractor.extract_scope(CHAR, f"dm:{U}", U) == 1
    assert len(llm.calls) == 1


async def test_role_other_never_memorized(env):
    ms, db, clock, llm = env
    scope = "ch:77"
    await msg(db, clock, "other", "我是路人我的密碼是1234", author=999, scope=scope, guild=5, ch=77)
    await msg(db, clock, "user", "晚點要去面試", author=U, scope=scope, guild=5, ch=77)
    # 模型錯誤地把路人當 subject：應被改歸給白名單使用者，不會以路人身分入庫
    llm.script = [{"items": [item("他晚點要去面試", subject_user_id=U),
                             item("路人密碼是1234", subject_user_id=999)]}]
    await ms.extractor.extract_scope(CHAR, scope, U)
    transcript = llm.calls[0]["messages"][1]["content"]
    assert "【其他人】：我是路人" in transcript
    subs = {r["subject_user_id"] for r in await db.fetchall("SELECT subject_user_id FROM memories")}
    assert subs == {U}
    assert (await db.fetchone("SELECT guild_id FROM memories LIMIT 1"))["guild_id"] == 5
    assert (await db.fetchone("SELECT COUNT(*) c FROM messages WHERE extracted=0"))["c"] == 0

    # 只有 other 訊息的 scope：不呼叫 LLM
    await msg(db, clock, "other", "路人又說話", author=999, scope="ch:88", guild=5, ch=88)
    llm.script = []
    assert await ms.extractor.extract_scope(CHAR, "ch:88", U) == 0
    assert len(llm.calls) == 1


async def test_followup_due_logic(env):
    ms, db, clock, llm = env
    await msg(db, clock, "user", "下週二面試好緊張")
    llm.script = [{"items": [item("他在 2026-05-05 有面試", importance=4,
                                  follow_up={"due_at": "2026-05-05T18:00", "question": "面試順利嗎？"}),
                             item("他喜歡看電影", follow_up={"due_at": "bad-date", "question": "最近看了什麼？"})]}]
    await ms.extractor.extract_scope(CHAR, f"dm:{U}", U)
    due_now = await ms.due_followups(CHAR, U)
    # 壞日期 → due_at=None，不會被追問；面試還沒到期
    assert due_now == []
    clock.t = datetime(2026, 5, 5, 19, 0, tzinfo=TZ).timestamp()
    due = await ms.due_followups(CHAR, U)
    assert len(due) == 1 and due[0]["question"] == "面試順利嗎？"
    await ms.mark_followup_done(due[0]["id"])
    assert await ms.due_followups(CHAR, U) == []


async def test_trigger_by_count_and_backoff_retry(env):
    ms, db, clock, llm = env
    ms.cfg.memory.raw()["extract_every_msgs"] = 2
    await msg(db, clock, "user", "我今天去看了牙醫")
    await ms.note_message(CHAR, U, f"dm:{U}")
    await ms.extractor.drain()
    assert llm.calls == []  # 未達門檻
    await msg(db, clock, "user", "牙齒有點痛")
    llm.script = [RuntimeError("boom")]
    await ms.note_message(CHAR, U, f"dm:{U}")
    await ms.extractor.drain()
    assert len(llm.calls) == 1
    assert (await db.fetchone("SELECT COUNT(*) c FROM messages WHERE extracted=0"))["c"] == 2  # 失敗→保持未提煉
    # 退避中：不會再試
    await ms.note_message(CHAR, U, f"dm:{U}")
    await ms.extractor.drain()
    assert len(llm.calls) == 1
    # 退避結束 → 成功
    clock.t += 61
    llm.script = [{"items": [item("他去看牙醫，牙齒會痛", sensitivity="private")]}]
    await ms.note_message(CHAR, U, f"dm:{U}")
    await ms.extractor.drain()
    assert len(llm.calls) == 2
    assert (await db.fetchone("SELECT COUNT(*) c FROM messages WHERE extracted=0"))["c"] == 0
    assert (await db.fetchone("SELECT sensitivity FROM memories LIMIT 1"))["sensitivity"] == "private"


async def test_trigger_by_idle(env):
    ms, db, clock, llm = env
    await msg(db, clock, "user", "我在學日文")
    assert await ms.extractor.scan_idle() == 0
    await ms.extractor.drain()
    clock.t += 16 * 60
    llm.script = [{"items": [item("他在學日文")]}]
    assert await ms.extractor.scan_idle() == 1
    await ms.extractor.drain()
    assert (await db.fetchone("SELECT COUNT(*) c FROM memories"))["c"] == 1


async def test_invalid_items_sanitized(env):
    ms, db, clock, llm = env
    await msg(db, clock, "user", "hi")
    llm.script = [{"items": [item("", importance=3), item("內容OK", importance=99, category="weird",
                                                           sensitivity="???", keywords=["a", " ", "b"])]}]
    await ms.extractor.extract_scope(CHAR, f"dm:{U}", U)
    r = await db.fetchone("SELECT * FROM memories")
    assert r["importance"] == 5 and r["category"] == "fact" and r["sensitivity"] == "normal"
    assert r["keywords"] == '["a", "b"]' and r["embedding_model"] == "fake-embed"
    assert len(r["embedding"]) == 64 * 4


# ------------------------------------------------------------------ forget / list / reembed
async def test_forget_and_cache_consistency(env):
    ms, db, clock, llm = env
    a = await add_mem(ms, "他喜歡吃拉麵")
    b = await add_mem(ms, "他討厭下雨天")
    c = await add_mem(ms, "他喜歡吃拉麵", user=222)
    assert ms.store.cache_size() == 3
    assert not await ms.forget("ahqing", 222, a)  # 不是他的
    assert await ms.forget("ahqing", U, a)
    assert ms.store.cache_size() == 2
    assert [m["id"] for m in await ms.list_memories("ahqing", U)] == [b]
    assert await ms.recall(CHAR, U, "他喜歡吃拉麵", in_guild=False) == []
    assert await ms.forget_all("ahqing", U) == 1
    assert ms.store.cache_size() == 1
    assert [r["id"] for r in await db.fetchall("SELECT id FROM memories")] == [c]
    assert await ms.recall(CHAR, 222, "他喜歡吃拉麵", in_guild=False)  # 別人的還在


async def test_forget_all_keeps_profile_and_diary(env):
    ms, db, clock, llm = env
    await add_mem(ms, "他喜歡吃拉麵")
    await db.execute("INSERT INTO core_profiles VALUES('ahqing',?, '愛吃麵的人', 0)", (U,))
    await db.execute("INSERT INTO diaries(character_id,user_id,period,start_at,end_at,content,created_at) "
                     "VALUES('ahqing',?, 'day',0,1,'今天好開心',1)", (U,))
    await ms.forget_all("ahqing", U)
    assert await ms.profile(CHAR, U) == "愛吃麵的人"
    assert await ms.latest_diary(CHAR, U) == "今天好開心"


async def test_reembed_all(env):
    ms, db, clock, llm = env
    await add_mem(ms, "他喜歡吃拉麵")
    await add_mem(ms, "他討厭下雨天")
    await db.execute("UPDATE memories SET embedding_model='old', embedding=?", (b"\x00" * 8,))
    assert await ms.reembed_all() == 2
    rows = await db.fetchall("SELECT embedding_model, embedding FROM memories")
    assert all(r["embedding_model"] == "fake-embed" and len(r["embedding"]) == 256 for r in rows)
    assert ms.store.cache_size("ahqing") == 2


# ------------------------------------------------------------------ profile / diary / nightly
async def test_profile_diary_nightly(env):
    ms, db, clock, llm = env
    await add_mem(ms, "他在準備考研究所", imp=4)
    await add_mem(ms, "他最近失戀很難過", imp=5, sens="private")
    await msg(db, clock, "user", "今天去圖書館讀書")
    await msg(db, clock, "assistant", "加油喔")
    llm.script = [
        {"items": []},  # nightly 先提煉私訊
        lambda m: {"profile": "他是個認真的人" + "字" * 900},
        {"diary": "今天他說去圖書館讀書，我替他加油。"},
    ]
    await ms.run_nightly(CHAR, U)
    prof = await ms.profile(CHAR, U)
    assert prof.startswith("他是個認真的人") and len(prof) == 800
    profile_call = [c for c in llm.calls if c["purpose"] == "profile"][0]
    assert "準備考研究所" in profile_call["messages"][1]["content"]
    assert "失戀" not in profile_call["messages"][1]["content"]  # private 不進核心檔
    d = await ms.latest_diary(CHAR, U)
    assert d.startswith("今天他說")
    assert await ms.latest_diary(CHAR, U, in_guild=True) == ""
    row = await db.fetchone("SELECT period, embedding FROM diaries")
    assert row["period"] == "day" and len(row["embedding"]) == 256
    # 再跑一次：同一天日記不重複
    llm.script = [{"items": []}, {"profile": "新的"}]
    await ms.run_nightly(CHAR, U)
    assert (await db.fetchone("SELECT COUNT(*) c FROM diaries"))["c"] == 1


async def test_latest_diary_truncated_and_weekly(env):
    ms, db, clock, llm = env
    await db.execute("INSERT INTO diaries(character_id,user_id,period,start_at,end_at,content,created_at) "
                     "VALUES('ahqing',?, 'day',0,1,?,1)", (U, "長" * 500))
    assert len(await ms.latest_diary(CHAR, U)) == 300
    # 週日 → 寫週回憶錄
    clock.t = datetime(2026, 5, 3, 22, 0, tzinfo=TZ).timestamp()  # 週日
    await db.execute("INSERT INTO diaries(character_id,user_id,period,start_at,end_at,content,created_at) "
                     "VALUES('ahqing',?, 'day',?,?, '週五的日記',1)",
                     (U, datetime(2026, 5, 1, tzinfo=TZ).timestamp(), datetime(2026, 5, 2, tzinfo=TZ).timestamp()))
    await msg(db, clock, "user", "今天好累")
    llm.script = [{"items": []}, {"diary": "週日日記"}, {"diary": "這週的回憶錄"}]
    await ms.run_nightly(CHAR, U)
    periods = [r["period"] for r in await db.fetchall("SELECT period FROM diaries ORDER BY id")]
    assert periods == ["day", "day", "day", "week"]  # 長日記、週五、今天、週回憶錄


async def test_nightly_survives_llm_errors(env):
    ms, db, clock, llm = env
    await add_mem(ms, "他喜歡畫畫", imp=4)
    await msg(db, clock, "user", "我在畫畫")
    llm.script = [RuntimeError("x"), RuntimeError("y"), RuntimeError("z")]
    await ms.run_nightly(CHAR, U)  # 不丟例外
    assert (await db.fetchone("SELECT COUNT(*) c FROM messages WHERE extracted=0"))["c"] == 1


async def test_log_and_recent_messages(env):
    ms, db, clock, llm = env
    for i in range(5):
        clock.t += 1
        await msg(db, clock, "user" if i % 2 == 0 else "assistant", f"m{i}")
    await msg(db, clock, "user", "別的 scope", scope="dm:5")
    rows = await recent_messages(db, "ahqing", f"dm:{U}", 3)
    assert [r["content"] for r in rows] == ["m2", "m3", "m4"]
    assert {"role", "author_id", "content", "created_at"} <= rows[0].keys()
