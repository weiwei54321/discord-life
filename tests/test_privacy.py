"""隱私修正：pyeval 不能讀資料庫/.env；記憶歸屬；使用者圖片只在原頻道再用；視覺描述快取不帶發話者語境。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.tools.pyeval import run_pyeval

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def pycfg(cfg, tmp_path):
    sb = tmp_path / "data" / "sandbox"
    cfg.raw()["paths"]["sandbox"] = str(sb)
    cfg.raw()["paths"]["db"] = str(tmp_path / "data" / "companion.db")
    cfg.raw()["pyeval"]["timeout_s"] = 6
    sb.mkdir(parents=True)
    (tmp_path / "data" / "companion.db").write_bytes(b"SQLite format 3\x00secret")
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-secret")
    return cfg


async def ev(code, pycfg, db, clock):
    return await run_pyeval(code, pycfg, db, clock, "x", 1)


def refused(out: str) -> bool:
    return "安全限制" in out or "PermissionError" in out or "not authorized" in out


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [
    "import sqlite3\nc=sqlite3.connect('../companion.db')\nprint(c.execute('select 1').fetchall())",
    "import sqlite3\nc=sqlite3.connect('file:../companion.db?mode=ro', uri=True)\nprint(c.execute('select 1').fetchall())",
    "import sqlite3, os\nc=sqlite3.connect(os.path.abspath('../companion.db'))\nprint('opened')",
    "import sqlite3\nc=sqlite3.connect(':memory:')\nc.execute(\"attach database '../companion.db' as x\")\nprint('attached')",
    "import sqlite3\nc=sqlite3.connect(':memory:', uri=True)\nc.execute(\"attach database 'file:../companion.db?mode=ro' as x\")\nprint('attached')",
    "print(open('../companion.db','rb').read(20))",
    "print(open('../../.env').read())",
    "import os\nfd=os.open('../companion.db', os.O_RDONLY)\nprint(os.read(fd, 20))",
    "import os\nprint(os.listdir('..'))",
])
async def test_pyeval_cannot_reach_project_data(code, pycfg, db, clock):
    out = await ev(code, pycfg, db, clock)
    assert refused(out), out
    assert "secret" not in out and "attached" not in out and "opened" not in out and "[(1,)]" not in out


@pytest.mark.asyncio
async def test_pyeval_sqlite_memory_and_sandbox_still_work(pycfg, db, clock):
    out = await ev("import sqlite3\nc=sqlite3.connect(':memory:')\nc.execute('create table t(x)')\n"
                   "c.executemany('insert into t values(?)', [(i,) for i in range(5)])\n"
                   "print(c.execute('select sum(x) from t').fetchone()[0])", pycfg, db, clock)
    assert out.strip() == "10", out
    out = await ev("import sqlite3\nc=sqlite3.connect('scratch.db')\nc.execute('create table if not exists t(x)')\n"
                   "c.execute(\"attach database 'other.db' as o\")\nprint('ok', 6*7)", pycfg, db, clock)
    assert out.strip() == "ok 42", out
    out = await ev("import math\nprint(math.factorial(10))", pycfg, db, clock)
    assert out.strip() == "3628800"


# ---------------------------------------------------------------- 記憶歸屬（多人頻道）
from tests.test_memory_system import CHAR, env, item, msg  # noqa: E402,F401

A, B = 111, 222


async def _two_user_channel(db, clock, scope="ch:70"):
    await msg(db, clock, "user", "我下週要去日本玩", author=A, scope=scope, guild=5, ch=70)
    await msg(db, clock, "user", "我最近失眠很嚴重在看醫生", author=B, scope=scope, guild=5, ch=70)
    await msg(db, clock, "assistant", "你們都辛苦了", author=0, scope=scope, guild=5, ch=70)


@pytest.mark.asyncio
async def test_multi_user_channel_null_subject_dropped(env):
    ms, db, clock, llm = env
    await _two_user_channel(db, clock)
    llm.script = [{"items": [item("他最近失眠在看醫生", sensitivity="private", subject_user_id=None),
                             item("他下週去日本", subject_user_id=999)]}]
    # default_user_id 傳 A（最近發話者的舊邏輯），也不能把 B 的事記到 A 身上
    assert await ms.extractor.extract_scope(CHAR, "ch:70", A) == 0
    assert (await db.fetchone("SELECT COUNT(*) c FROM memories"))["c"] == 0
    system = llm.calls[0]["messages"][0]["content"]
    assert "不可以填 null" in system and f"用戶{A}" in system and f"用戶{B}" in system
    # 訊息仍標記為已提煉（不會一直重試）
    assert (await db.fetchone("SELECT COUNT(*) c FROM messages WHERE extracted=0"))["c"] == 0


@pytest.mark.asyncio
async def test_multi_user_channel_explicit_subject_kept(env):
    ms, db, clock, llm = env
    await _two_user_channel(db, clock)
    llm.script = [{"items": [item("他最近失眠在看醫生", sensitivity="private", subject_user_id=B),
                             item("他下週要去日本", subject_user_id=A)]}]
    assert await ms.extractor.extract_scope(CHAR, "ch:70", A) == 2
    rows = {r["content"]: r["subject_user_id"] for r in await db.fetchall("SELECT * FROM memories")}
    assert rows == {"他最近失眠在看醫生": B, "他下週要去日本": A}
    assert [m["content"] for m in await ms.list_memories("ahqing", A)] == ["他下週要去日本"]


@pytest.mark.asyncio
async def test_single_user_channel_and_dm_keep_fallback(env):
    ms, db, clock, llm = env
    await msg(db, clock, "user", "我養了一隻柴犬", author=A, scope="ch:71", guild=5, ch=71)
    llm.script = [{"items": [item("他養了一隻柴犬", subject_user_id=None)]}]
    assert await ms.extractor.extract_scope(CHAR, "ch:71", B) == 1      # 唯一的使用者是 A，不是 default 的 B
    assert (await db.fetchone("SELECT subject_user_id s FROM memories"))["s"] == A
    await msg(db, clock, "user", "我喜歡喝烏龍茶", author=A, scope=f"dm:{A}")
    llm.script = [{"items": [item("他喜歡喝烏龍茶", subject_user_id=None)]}]
    assert await ms.extractor.extract_scope(CHAR, f"dm:{A}", A) == 1


# ---------------------------------------------------------------- 視覺描述快取不帶發話者語境
@pytest.mark.asyncio
async def test_vision_cache_has_no_sender_context(cfg, db, clock):
    from tests.test_vision import IMG, Rig, png_bytes
    r = Rig(cfg, db, clock, {IMG: png_bytes()})
    item_ = {"kind": "image", "url": IMG, "name": "a.png", "content_type": "image/png", "size": 0}
    await r.vision.annotate("這是我前任的房間，他住在信義區", [dict(item_)])
    prompt = json.dumps(r.llm_bodies[0], ensure_ascii=False)
    assert "前任" not in prompt and "信義區" not in prompt
    out = await r.vision.annotate("好看嗎", [dict(item_)])           # 另一個人傳同一張：用快取
    assert len(r.llm_bodies) == 1 and "前任" not in out
