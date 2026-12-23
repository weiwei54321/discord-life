"""整合：舊版資料庫升級、對話中糾正記憶（走完整 Pipeline）。"""
import asyncio
import hashlib
import json
import random

import httpx
import numpy as np
import pytest
import aiosqlite

from companion import db as dbmod
from companion.types import AppContext, Msg, Activity
from companion.config import load_config, load_characters
from companion.clock import Clock
from companion.db import DB
from companion.llm import LLM
from companion.access import Access
from companion.state.engine import StateEngine
from companion.state.relationship import RelationshipStore
from companion.state.schedule import Scheduler
from companion.memory import MemorySystem
from companion.pipeline import Pipeline

OWNER = 4242


@pytest.mark.asyncio
async def test_upgrade_from_v3_database(tmp_path):
    """模擬使用者 VPS 上已經在 v3 的資料庫，啟動後要依序升到最新版且資料不丟。"""
    path = str(tmp_path / "old.db")
    async with aiosqlite.connect(path) as raw:
        for ver in (1, 2, 3):
            for sql in dbmod._MIGRATIONS[ver]:
                await raw.execute(sql)
        await raw.execute("CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT)")
        await raw.execute("INSERT OR REPLACE INTO kv VALUES('schema_version','3')")
        await raw.execute("INSERT INTO relationships(character_id,user_id,affection,trust,familiarity,longing,stage,"
                          "nickname,last_interaction_at,msg_count) VALUES('xiaoyu',1,50,40,20,0.1,'close','阿',1.0,9)")
        await raw.execute("INSERT INTO memories(character_id,subject_user_id,category,content,keywords,importance,"
                          "sensitivity,created_at,updated_at) VALUES('xiaoyu',1,'fact','喜歡貓','[]',3,'normal',1,1)")
        await raw.commit()
    db = await DB.open(path)
    ver = await db.fetchone("SELECT value FROM kv WHERE key='schema_version'")
    assert int(ver["value"]) == max(dbmod._MIGRATIONS)
    rel = await db.fetchone("SELECT * FROM relationships WHERE character_id='xiaoyu'")
    assert rel["msg_count"] == 9 and "tension" in rel
    assert await db.fetchone("SELECT content FROM memories")
    for t in ("memory_audit", "story_arcs", "media_library", "media_cache"):
        assert await db.fetchone("SELECT name FROM sqlite_master WHERE name=?", (t,)), t
    await db.close()
    db2 = await DB.open(path)      # 再開一次要冪等
    await db2.close()


# ---------- 糾正記憶 ----------
def _vec(text, dim=1024):
    v = np.zeros(dim, dtype=np.float32)
    for ch in text:
        v[int(hashlib.md5(ch.encode()).hexdigest(), 16) % dim] += 1.0
    return (v / (np.linalg.norm(v) or 1.0)).tolist()


@pytest.mark.asyncio
async def test_correction_flows_through_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "t")
    monkeypatch.setenv("OWNER_ID", str(OWNER))
    cfg = load_config()
    cfg.raw()["paths"]["db"] = str(tmp_path / "t.db")
    cfg.raw()["paths"]["sandbox"] = str(tmp_path / "sb")
    cfg.raw()["behavior"]["timing"]["late_enabled"] = False
    cfg.raw()["memory"]["recall_min_score"] = 0.0   # 假的雜湊向量相似度偏低；真實 embedding 不需要
    chars = load_characters(cfg)
    char = chars["xiaoyu"]
    state_box = {"target": None, "correcting": False, "corrections_called": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if req.url.path.endswith("/embeddings"):
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return httpx.Response(200, json={"data": [{"index": i, "embedding": _vec(t)} for i, t in enumerate(inputs)],
                                             "model": "m", "usage": {"prompt_tokens": 1, "cost": 0}})
        rf = (body.get("response_format") or {}).get("json_schema", {})
        props = (rf.get("schema") or {}).get("properties", {})
        if rf:
            state_box.setdefault("schema_tops", []).append((rf.get("schema") or {}).get("type"))
        if "reply_need" in props:
            out = {"reply_need": "normal", "react_emoji": "", "valence_impact": 0.0, "intensity": 0.3,
                   "user_emotion": "", "distress_level": 0.0, "affection_delta": 0.0,
                   "retrieval_query": "咖啡", "needs_tool": False, "topics": [], "tool_kinds": [],
                   "memory_correction": state_box["correcting"],
                   "correction_hint": "不喝咖啡了" if state_box["correcting"] else ""}
            text = json.dumps(out)
        elif "action" in props:
            state_box["corrections_called"] += 1
            text = json.dumps({"action": "UPDATE", "target_id": state_box["target"],
                               "new_content": "使用者已經戒咖啡了", "importance": 4,
                               "sensitivity": "normal", "confidence": 0.9})
        elif "items" in props:
            state_box["extracts"] = state_box.get("extracts", 0) + 1
            if state_box["extracts"] > 1:
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps({"items": []})}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}})
            text = json.dumps({"items": [{"content": "使用者很愛喝咖啡", "category": "fact", "importance": 4,
                                          "sensitivity": "normal", "keywords": ["咖啡"], "emotion": "", "follow_up": None}]})
        elif props:
            text = json.dumps({k: ("x" if v.get("type") == "string" else None) for k, v in props.items()})
        else:
            text = "喔對欸 我記錯了"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text},
                                                      "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost": 1e-5}})

    class Sender:
        def __init__(self): self.sent = []
        async def show_typing(self, s): pass
        async def send(self, text, *, reply_to=None): self.sent.append(text); return len(self.sent)
        async def edit(self, i, t): pass
        async def delete(self, i): self.__dict__.setdefault("deleted", []).append(i)
        async def react(self, i, e): pass
        def interrupted(self): return False

    clock = Clock(speed=10000.0)
    rng = random.Random(3)
    db = await DB.open(cfg.paths.db)
    llm = LLM(cfg, db, clock, transport=httpx.MockTransport(handler))
    access = Access(cfg, db, OWNER); await access.load()
    sched = Scheduler(db, clock, lambda s: random.Random(s))

    async def awake(c, at=None):
        return Activity(name="free", availability=1.0, until=clock.now() + 3600, presence="online", label="在家")
    sched.current_activity = awake
    state = StateEngine(db, clock, rng, sched)
    rel = RelationshipStore(db, clock)
    mem = MemorySystem(db, llm, clock, rng, cfg); await mem.start()
    ctx = AppContext(cfg=cfg, db=db, llm=llm, clock=clock, rng=rng, access=access, state=state,
                     rel=rel, sched=sched, mem=mem, characters=chars)
    ctx.pipeline = Pipeline(ctx)

    now = clock.now()

    async def say(i, text):
        m = Msg(discord_id=5000 + i, channel_id=OWNER, guild_id=None, author_id=OWNER, author_name="我",
                content=text, created_at=now + i, is_dm=True, mentioned=True)
        s = Sender()
        await ctx.pipeline.respond(char, [m], s)
        return s

    for i in range(10):
        await say(i, "我超愛喝咖啡" if i == 0 else f"今天好累 {i}")
    for _ in range(60):
        row = await db.fetchone("SELECT id FROM memories WHERE superseded_by IS NULL")
        if row:
            break
        await asyncio.sleep(0.1)
    assert row, "先要有一筆舊記憶"
    state_box["target"] = row["id"]

    state_box["correcting"] = True
    dbg = await mem.retriever.search(char.id, OWNER, "我早就不喝咖啡了啦 不喝咖啡了", in_guild=False, k=6)
    assert dbg, ("search 沒有回傳候選", await db.fetchall("SELECT id,superseded_by FROM memories"))
    spy = {"calls": 0}
    orig = mem.correct_async
    def spy_fn(*a, **k):
        spy["calls"] += 1
        return orig(*a, **k)
    mem.correct_async = spy_fn
    from companion.state import appraisal as ap
    probe = await ap.appraise(llm, char, state=await state.get(char), rel=await rel.get(char.id, OWNER),
                              activity=await sched.current_activity(char), recent=[], batch_text="我早就不喝咖啡了啦")
    assert probe.memory_correction, ("appraisal 沒標記更正", probe)
    s = await say(20, "我早就不喝咖啡了啦")
    assert s.sent
    assert spy["calls"] == 1, ("pipeline 沒呼叫 correct_async", spy, state_box, await db.fetchall("SELECT decision, detail_json FROM decision_log ORDER BY id DESC LIMIT 4"))
    for _ in range(60):
        if state_box["corrections_called"]:
            await asyncio.sleep(0.2)
            break
        await asyncio.sleep(0.1)
    old = await db.fetchone("SELECT superseded_by FROM memories WHERE id=?", (row["id"],))
    assert old["superseded_by"] not in (None, 0), ("舊記憶應被新版取代", state_box, await db.fetchall("SELECT * FROM memory_audit"), await db.fetchall("SELECT ts,decision FROM decision_log ORDER BY id DESC LIMIT 6"))
    dump = await db.fetchall("SELECT id, content, source, superseded_by FROM memories")
    assert await db.fetchone("SELECT 1 FROM memories WHERE content LIKE '%戒咖啡%' AND superseded_by IS NULL"), dump
    assert await db.fetchone("SELECT 1 FROM memory_audit WHERE action='UPDATE'")
    # 回歸：所有送出的 json_schema 最上層必須是合法的 object（曾因重複包裝使情緒評估在線上全部失效）
    assert state_box["schema_tops"] and all(t == "object" for t in state_box["schema_tops"]), state_box["schema_tops"]
    await mem.stop(); await llm.aclose(); await db.close()
