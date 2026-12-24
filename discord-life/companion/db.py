from __future__ import annotations

import asyncio
import os
import sqlite3

import aiosqlite

SCHEMA_VERSION = 4

_SCHEMA_V1 = [
    """CREATE TABLE IF NOT EXISTS character_state(
        character_id TEXT PRIMARY KEY, mood REAL, energy REAL, social REAL,
        last_tick_at REAL, activity TEXT)""",
    """CREATE TABLE IF NOT EXISTS relationships(
        character_id TEXT, user_id INTEGER, affection REAL, trust REAL, familiarity REAL,
        longing REAL, stage TEXT, nickname TEXT, last_interaction_at REAL, msg_count INTEGER,
        dm_channel_id INTEGER, PRIMARY KEY(character_id, user_id))""",
    """CREATE TABLE IF NOT EXISTS user_settings(
        user_id INTEGER PRIMARY KEY, timezone TEXT, quiet_start TEXT, quiet_end TEXT,
        proactive_on INTEGER DEFAULT 1, call_me TEXT)""",
    """CREATE TABLE IF NOT EXISTS messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, guild_id INTEGER,
        channel_id INTEGER, author_id INTEGER, role TEXT, content TEXT, discord_msg_id INTEGER,
        created_at REAL, extracted INTEGER DEFAULT 0, scope_key TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_messages_scope ON messages(character_id, scope_key, id)",
    """CREATE TABLE IF NOT EXISTS memories(
        id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, subject_user_id INTEGER,
        guild_id INTEGER, category TEXT, content TEXT, keywords TEXT, importance INTEGER,
        sensitivity TEXT, emotion TEXT, created_at REAL, updated_at REAL, last_accessed_at REAL,
        access_count INTEGER DEFAULT 0, superseded_by INTEGER, embedding BLOB,
        embedding_model TEXT, due_at REAL, followup_question TEXT, followup_done INTEGER DEFAULT 0)""",
    "CREATE INDEX IF NOT EXISTS idx_memories_char_user ON memories(character_id, subject_user_id)",
    """CREATE TABLE IF NOT EXISTS core_profiles(
        character_id TEXT, user_id INTEGER, content TEXT, updated_at REAL,
        PRIMARY KEY(character_id, user_id))""",
    """CREATE TABLE IF NOT EXISTS diaries(
        id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, user_id INTEGER, period TEXT,
        start_at REAL, end_at REAL, content TEXT, embedding BLOB, created_at REAL)""",
    """CREATE TABLE IF NOT EXISTS daily_plans(
        character_id TEXT, date TEXT, plan_json TEXT, PRIMARY KEY(character_id, date))""",
    """CREATE TABLE IF NOT EXISTS scheduled_actions(
        id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, user_id INTEGER,
        channel_id INTEGER, kind TEXT, due_at REAL, payload_json TEXT, status TEXT DEFAULT 'pending')""",
    "CREATE INDEX IF NOT EXISTS idx_sched_due ON scheduled_actions(status, due_at)",
    """CREATE TABLE IF NOT EXISTS channel_config(
        guild_id INTEGER, channel_id INTEGER, chime_in_allowed INTEGER DEFAULT 0,
        PRIMARY KEY(guild_id, channel_id))""",
    "CREATE TABLE IF NOT EXISTS allow_users(user_id INTEGER PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS allow_guilds(guild_id INTEGER PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT)",
    """CREATE TABLE IF NOT EXISTS tool_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, character_id TEXT, user_id INTEGER,
        code TEXT, output TEXT, duration_ms INTEGER)""",
    """CREATE TABLE IF NOT EXISTS usage_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, character_id TEXT, purpose TEXT,
        model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, cost REAL)""",
    "CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_log(ts)",
    """CREATE TABLE IF NOT EXISTS decision_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, character_id TEXT, user_id INTEGER,
        decision TEXT, detail_json TEXT)""",
]

# 之後的 migration 加在這裡：{目標版本: [SQL, ...]}
_SCHEMA_V2 = [
    """CREATE TABLE IF NOT EXISTS media_cache(
        key TEXT PRIMARY KEY, description TEXT, created_at REAL)""",
]

_SCHEMA_V3 = [
    "ALTER TABLE user_settings ADD COLUMN media_reuse INTEGER DEFAULT 1",
    """CREATE TABLE IF NOT EXISTS media_library(
        id INTEGER PRIMARY KEY AUTOINCREMENT, guild_id INTEGER, uploader_id INTEGER,
        sha256 TEXT UNIQUE, path TEXT, kind TEXT, description TEXT, category TEXT, tags TEXT,
        embedding BLOB, created_at REAL, last_used_at REAL, use_count INTEGER DEFAULT 0,
        removed INTEGER DEFAULT 0)""",
    "CREATE INDEX IF NOT EXISTS idx_media_guild ON media_library(guild_id, removed)",
]

_MIGRATIONS: dict[int, list[str]] = {1: _SCHEMA_V1, 2: _SCHEMA_V2, 3: _SCHEMA_V3}

# v4：記憶修正/編輯的稽核紀錄；memories.source 標記來源（extract|user_edit|correction）。
_SCHEMA_V4 = [
    "ALTER TABLE memories ADD COLUMN source TEXT DEFAULT 'extract'",
    """CREATE TABLE IF NOT EXISTS memory_audit(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, character_id TEXT, user_id INTEGER,
        memory_id INTEGER, action TEXT, old_content TEXT, new_content TEXT, source TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_memory_audit_mem ON memory_audit(memory_id)",
]
_MIGRATIONS[4] = _SCHEMA_V4

# v5：人味功能（劇情弧、特殊日子、吵架張力、刪改訊息）。獨立註冊，與其他版本的區塊互不影響。
_SCHEMA_V5 = [
    "ALTER TABLE relationships ADD COLUMN tension REAL DEFAULT 0",
    "ALTER TABLE relationships ADD COLUMN tension_at REAL",
    "ALTER TABLE user_settings ADD COLUMN birthday TEXT",
    "ALTER TABLE messages ADD COLUMN deleted_at REAL",
    """CREATE TABLE IF NOT EXISTS story_arcs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, character_id TEXT, arc_id TEXT, started_at REAL,
        phase_idx INTEGER DEFAULT 0, phase_started_at REAL, ended_at REAL)""",
    "CREATE INDEX IF NOT EXISTS idx_story_arcs_char ON story_arcs(character_id, ended_at)",
]
_MIGRATIONS[5] = _SCHEMA_V5

# v6：身分組白名單（只在白名單伺服器內有效）
_SCHEMA_V6 = [
    "CREATE TABLE IF NOT EXISTS allow_roles(role_id INTEGER PRIMARY KEY)",
]
_MIGRATIONS[6] = _SCHEMA_V6

# v7：更多角色狀態、白名單每日對話額度
_SCHEMA_V7 = [
    "ALTER TABLE character_state ADD COLUMN extra_json TEXT",
    "ALTER TABLE allow_users ADD COLUMN daily_quota INTEGER",
]
_MIGRATIONS[7] = _SCHEMA_V7

# v8：記憶「上次真的說出口」的時間（翻舊帳冷卻用；單純被檢索不算）
_SCHEMA_V8 = [
    "ALTER TABLE memories ADD COLUMN last_spoken_at REAL",
]
_MIGRATIONS[8] = _SCHEMA_V8

# v9：訊息存作者（清理過的）顯示名稱，群組歷史才認得出不在這一批的人（舊資料為 NULL，退回「群友A/B」）
_SCHEMA_V9 = [
    "ALTER TABLE messages ADD COLUMN author_name TEXT",
]
_MIGRATIONS[9] = _SCHEMA_V9


class DB:
    def __init__(self, conn: aiosqlite.Connection):
        self._conn = conn
        self._lock = asyncio.Lock()

    @classmethod
    async def open(cls, path: str) -> "DB":
        if path != ":memory:":
            d = os.path.dirname(os.path.abspath(path))
            os.makedirs(d, exist_ok=True)
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.execute("PRAGMA busy_timeout=5000")
        await conn.execute("PRAGMA foreign_keys=ON")
        db = cls(conn)
        await db._migrate()
        return db

    async def _migrate(self) -> None:
        await self._conn.execute("CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT)")
        await self._conn.commit()
        row = await self.fetchone("SELECT value FROM kv WHERE key='schema_version'")
        cur = int(row["value"]) if row else 0
        for ver in sorted(_MIGRATIONS):
            if ver <= cur:
                continue
            async with self._lock:
                for sql in _MIGRATIONS[ver]:
                    try:
                        await self._conn.execute(sql)
                    except sqlite3.OperationalError as e:   # 欄位已存在（手動補過/重跑）→ 略過
                        if "duplicate column" not in str(e).lower():
                            raise
                await self._conn.execute(
                    "INSERT INTO kv(key,value) VALUES('schema_version',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(ver),))
                await self._conn.commit()

    async def execute(self, sql, params=()) -> int:
        async with self._lock:
            cur = await self._conn.execute(sql, tuple(params))
            rid = cur.lastrowid
            await cur.close()
            await self._conn.commit()
            return rid

    async def executemany(self, sql, seq) -> None:
        async with self._lock:
            await self._conn.executemany(sql, list(seq))
            await self._conn.commit()

    async def fetchone(self, sql, params=()) -> dict | None:
        async with self._conn.execute(sql, tuple(params)) as cur:
            row = await cur.fetchone()
        return dict(row) if row else None

    async def fetchall(self, sql, params=()) -> list[dict]:
        async with self._conn.execute(sql, tuple(params)) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def close(self) -> None:
        async with self._lock:
            await self._conn.close()
