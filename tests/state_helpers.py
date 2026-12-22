"""module B 測試用假物件（不 import companion.db/llm/clock）。"""
from __future__ import annotations

import random
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

from companion.types import Obj

SCHEMA = """
CREATE TABLE character_state(character_id TEXT PRIMARY KEY, mood REAL, energy REAL, social REAL, last_tick_at REAL, activity TEXT);
CREATE TABLE relationships(character_id TEXT, user_id INTEGER, affection REAL, trust REAL, familiarity REAL, longing REAL, stage TEXT, nickname TEXT, last_interaction_at REAL, msg_count INTEGER, dm_channel_id INTEGER, PRIMARY KEY(character_id,user_id));
CREATE TABLE daily_plans(character_id TEXT, date TEXT, plan_json TEXT, PRIMARY KEY(character_id,date));
CREATE TABLE kv(key TEXT PRIMARY KEY, value TEXT);
"""


class FakeDB:
    def __init__(self):
        self.c = sqlite3.connect(":memory:")
        self.c.row_factory = sqlite3.Row
        self.c.executescript(SCHEMA)

    async def execute(self, sql, params=()):
        cur = self.c.execute(sql, params)
        self.c.commit()
        return cur.lastrowid

    async def executemany(self, sql, seq):
        self.c.executemany(sql, seq)
        self.c.commit()

    async def fetchone(self, sql, params=()):
        r = self.c.execute(sql, params).fetchone()
        return dict(r) if r else None

    async def fetchall(self, sql, params=()):
        return [dict(r) for r in self.c.execute(sql, params).fetchall()]


class FakeClock:
    def __init__(self, t: float):
        self.t = t

    def now(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


class FakeLLM:
    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.calls = result, exc, []

    async def chat_json(self, messages, schema, **kw):
        self.calls.append((messages, schema, kw))
        if self.exc:
            raise self.exc
        return self.result


def ts(y, mo, d, h=0, mi=0, tz="Asia/Taipei"):
    return datetime(y, mo, d, h, mi, tzinfo=ZoneInfo(tz)).timestamp()


def rng_factory(seed: str):
    return random.Random(seed)


def make_char(**over):
    d = {
        "id": "mei", "name": "小美", "stance": "友善的鄰家女孩",
        "temperament": {"mood_baseline": 0.2, "mood_volatility": 0.15, "mood_recovery_hours": 6,
                        "chronotype": "night", "sociability": 0.6, "attachment": "secure"},
        "schedule": {
            "timezone": "Asia/Taipei", "jitter_min": 20,
            "weekday": [
                {"start": "01:30", "end": "09:30", "activity": "sleep"},
                {"start": "10:00", "end": "17:00", "activity": "work", "label": "在趕稿", "availability": 0.3},
            ],
            "weekend": [{"start": "03:00", "end": "11:00", "activity": "sleep"}],
            "random_events": [
                {"text": "今天被主管盯", "prob": 0.5, "window": "afternoon", "mood": -0.2, "energy": -0.1},
                {"text": "下午喝到好喝的咖啡", "prob": 0.5, "window": "afternoon", "mood": 0.1},
            ],
        },
        "presence": {"sleep": "idle", "work": "dnd", "free": "online"},
    }
    d.update(over)
    return Obj(d)
