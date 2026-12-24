"""人味功能測試共用：真 DB + 真 state/pipeline，LLM/記憶/Discord 用假物件。"""
from __future__ import annotations

import random
from datetime import datetime
from types import SimpleNamespace as NS
from zoneinfo import ZoneInfo

from companion.config import load_config
from companion.pipeline import Pipeline
from companion.state.arcs import ArcManager
from companion.state.calendar import SpecialDays
from companion.state.engine import StateEngine
from companion.state.quarrel import TensionEngine
from companion.state.relationship import RelationshipStore
from companion.state.schedule import Scheduler
from companion.types import AppContext, ChatResult, Obj

TZ = ZoneInfo("Asia/Taipei")
ROOT_CFG = "config.yaml"


def ts(y, mo, d, h=0, mi=0) -> float:
    return datetime(y, mo, d, h, mi, tzinfo=TZ).timestamp()


def make_char(**over) -> Obj:
    d = {
        "id": "c1", "name": "小雨", "identity": "插畫師", "interests": ["貓"],
        "speech_style": {"typing_cps": [30, 30], "catchphrases": ["欸"]},
        "texting_habits": {"description": "少打句號", "period_drop": 1.0, "exclaim_collapse": 1.0, "tilde": 0.0,
                           "bubble_split": 0.0, "haha_len": [2, 3], "typo": 0.0},
        "temperament": {"grudge": 0.4, "curiosity": 0.5},
        "schedule": {"timezone": "Asia/Taipei", "jitter_min": 0,
                     "weekday": [{"start": "00:00", "end": "24:00", "activity": "free", "availability": 1.0}],
                     "weekend": [{"start": "00:00", "end": "24:00", "activity": "free", "availability": 1.0}]},
    }
    d.update(over)
    return Obj(d)


class FakeAccess:
    def __init__(self, allowed=(1,)):
        self.allowed = set(allowed)

    def user_allowed(self, uid, guild_id=None):
        return uid in self.allowed

    def is_owner(self, uid):
        return False


class FakeMem:
    async def recall(self, char, uid, query, *, in_guild, k=None):
        return []

    async def profile(self, char, uid):
        return ""

    async def latest_diary(self, char, uid):
        return ""

    async def due_followups(self, char, uid):
        return []

    async def mark_followup_done(self, mid):
        pass

    async def note_message(self, char, uid, scope):
        pass


class ScriptLLM:
    """chat：依序吐出文字；chat_json（appraisal）：依序吐出 dict（用完回 {}）。"""

    def __init__(self, replies=(), appraisals=()):
        self.replies = list(replies)
        self.appraisals = list(appraisals)
        self.calls = []

    async def chat(self, messages, *, purpose, character_id=None, params=None, tools=None, reasoning=None,
                   session_id=None, user_id=None, critical=False):
        self.calls.append(dict(messages=[dict(m) for m in messages], purpose=purpose))
        return ChatResult(text=self.replies.pop(0) if self.replies else "嗯")

    async def chat_json(self, messages, schema, **kw):
        self.calls.append(dict(messages=messages, purpose=kw.get("purpose")))
        return self.appraisals.pop(0) if self.appraisals else {}

    async def today_cost(self):
        return 0.0

    async def embed(self, texts):
        import numpy as np
        return np.ones((len(texts), 4), dtype="float32") / 2


class FakeSender:
    def __init__(self, interrupted=False):
        self.sent, self.reacts = [], []
        self._int = interrupted

    async def show_typing(self, s):
        pass

    async def send(self, text, *, reply_to=None):
        self.sent.append(text)
        return 9000 + len(self.sent)

    async def edit(self, mid, text):
        pass

    async def delete(self, mid):
        self.__dict__.setdefault("deleted", []).append(mid)

    async def react(self, mid, emoji):
        self.reacts.append((mid, emoji))

    def interrupted(self):
        return self._int


def appraisal_json(**over):
    d = {"reply_need": "normal", "react_emoji": "", "valence_impact": 0.0, "intensity": 0.1, "user_emotion": "",
         "distress_level": 0.0, "affection_delta": 0.0, "retrieval_query": "x", "needs_tool": False,
         "tool_kinds": [], "topics": [], "directed_hostility": 0.0, "apology": False}
    d.update(over)
    return d


def make_ctx(db, clock, llm=None, *, cfg_over: dict | None = None, allowed=(1,), seed=1, arcs=True,
             special=True, tension=True) -> AppContext:
    cfg = load_config(ROOT_CFG)
    if cfg_over:
        from companion.runtime import _deep_merge
        _deep_merge(cfg.raw(), cfg_over)
    sched = Scheduler(db, clock, rng_factory=lambda s: random.Random(s))
    rng = random.Random(seed)
    ctx = AppContext(cfg=cfg, db=db, llm=llm or ScriptLLM(), clock=clock, rng=rng, access=FakeAccess(allowed),
                     state=StateEngine(db, clock, rng, sched), rel=RelationshipStore(db, clock), sched=sched,
                     mem=FakeMem())
    if arcs:
        ctx.arcs = sched.arcs = ArcManager(db, clock, lambda s: random.Random(s))
    if special:
        ctx.special_days = SpecialDays(db, clock, cfg)
    if tension:
        ctx.tension = TensionEngine(db, clock, cfg)
    ctx.pipeline = Pipeline(ctx)
    return ctx


def dm_msg(mid=1, text="在幹嘛", uid=1, channel=500, created=0.0):
    from companion.types import Msg
    return Msg(discord_id=mid, channel_id=channel, guild_id=None, author_id=uid, author_name="阿明", content=text,
               created_at=created, is_dm=True)


async def decisions(db):
    return [r["decision"] for r in await db.fetchall("SELECT decision FROM decision_log ORDER BY id")]


class StubRng(random.Random):
    """可預先指定 random() 回傳值；用完就走真亂數（種子固定）。"""

    def __init__(self, seed=0, values=()):
        super().__init__(seed)
        self.values = list(values)

    def random(self):
        return self.values.pop(0) if self.values else super().random()

    def getrandbits(self, k):          # 讓 choice/shuffle 走 getrandbits，不吃掉 values
        return super().getrandbits(k)


__all__ = ["NS"]
