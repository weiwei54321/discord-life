"""記憶更正（對話中）、/memory edit|show|history 的核心方法、稽核表與 schema v4。"""
from __future__ import annotations

import asyncio
import random

import numpy as np
import pytest
import pytest_asyncio

from companion.memory import MemorySystem, log_message
from companion.state.appraisal import appraise, correction_signal
from companion.types import Obj

pytestmark = pytest.mark.asyncio

CHAR = Obj({"id": "ahqing", "name": "阿晴"})
U, V = 111, 222


class LLM:
    DIM = 64

    def __init__(self):
        self.script: list = []
        self.calls: list[dict] = []

    async def embed(self, texts):
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t:
                out[i, ord(ch) % self.DIM] += 1
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    async def chat_json(self, messages, schema, *, purpose, character_id=None, params=None, reasoning=None, **kw):
        self.calls.append({"purpose": purpose, "messages": messages})
        if not self.script:
            raise AssertionError(f"unscripted chat_json: {purpose}")
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest_asyncio.fixture
async def env(db, clock):
    cfg = Obj({"memory": {"recall_k": 5, "recall_min_score": 0.1, "extract_every_msgs": 10, "extract_idle_min": 15,
                          "dup_cos": 0.8, "weights": {"cos": 0.6, "recency": 0.15, "importance": 0.15, "keyword": 0.1}},
               "models": {"embed": "fake"}, "behavior": {"timezone": "Asia/Taipei"},
               "reasoning": {"extraction": {"effort": "low"}}})
    llm = LLM()
    ms = MemorySystem(db, llm, clock, random.Random(1), cfg)
    await ms.start()
    yield ms, db, clock, llm
    await ms.stop()


async def add_mem(ms, text, *, user=U, sens="normal", imp=3):
    vec = (await ms.llm.embed([text]))[0]
    return await ms.store.add(character_id="ahqing", subject_user_id=user, guild_id=None, category="preference",
                              content=text, keywords=[], importance=imp, sensitivity=sens, emotion="", vec=vec)


def corr(action, target=None, new="", conf=0.9, imp=3, sens="normal"):
    return {"action": action, "target_id": target, "new_content": new, "importance": imp,
            "sensitivity": sens, "confidence": conf}


async def row(db, mid):
    return await db.fetchone("SELECT * FROM memories WHERE id=?", (mid,))


async def audits(db):
    return await db.fetchall("SELECT * FROM memory_audit ORDER BY id")


def ctx_of(*pairs):
    return [{"id": i, "content": c} for i, c in pairs]


# ------------------------------------------------------------------ schema
async def test_schema_v4(db):
    v = await db.fetchone("SELECT value FROM kv WHERE key='schema_version'")
    assert int(v["value"]) >= 4
    cols = {r["name"] for r in await db.fetchall("PRAGMA table_info(memories)")}
    assert "source" in cols
    acols = {r["name"] for r in await db.fetchall("PRAGMA table_info(memory_audit)")}
    assert {"id", "ts", "character_id", "user_id", "memory_id", "action", "old_content", "new_content",
            "source"} <= acols


# ------------------------------------------------------------------ correct()
async def test_correct_update(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他每天都喝咖啡", imp=3)
    llm.script = [corr("UPDATE", old, "他已經不喝咖啡了", imp=3)]
    res = await ms.extractor.correct(CHAR, U, "我早就不喝咖啡了", ctx_of((old, "他每天都喝咖啡")))
    assert res["action"] == "UPDATE" and res["new_id"]
    o, n = await row(db, old), await row(db, res["new_id"])
    assert o["superseded_by"] == n["id"] and n["superseded_by"] is None
    assert n["content"] == "他已經不喝咖啡了" and n["source"] == "correction" and n["embedding"]
    a = await audits(db)
    assert len(a) == 1 and a[0]["action"] == "UPDATE" and a[0]["source"] == "correction"
    assert a[0]["old_content"] == "他每天都喝咖啡" and a[0]["new_content"] == "他已經不喝咖啡了"
    # 快取同步：舊的不再被檢索，新的可以
    hits = await ms.retriever.search("ahqing", U, "他已經不喝咖啡了", in_guild=False)
    assert [h["id"] for h in hits] == [n["id"]]


async def test_correct_delete_is_soft(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他養了一隻貓")
    llm.script = [corr("DELETE", old)]
    res = await ms.extractor.correct(CHAR, U, "不是啦我沒有貓", ctx_of((old, "他養了一隻貓")))
    assert res == {"action": "DELETE", "target_id": old, "new_id": None}
    o = await row(db, old)
    assert o is not None and o["superseded_by"] not in (None, 0)   # 資料還在（可稽核），但已失效
    assert await ms.list_memories("ahqing", U) == []
    assert (await audits(db))[0]["action"] == "DELETE"
    assert await ms.retriever.search("ahqing", U, "貓", in_guild=False) == []


async def test_correct_none(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他喜歡爬山")
    llm.script = [corr("NONE")]
    res = await ms.extractor.correct(CHAR, U, "哈哈對啊", ctx_of((old, "他喜歡爬山")))
    assert res["action"] == "NONE"
    assert (await row(db, old))["superseded_by"] is None and await audits(db) == []


async def test_correct_rejects_target_not_in_recalled_set(env):
    ms, db, clock, llm = env
    a = await add_mem(ms, "他喜歡咖啡")
    b = await add_mem(ms, "他住在台北")
    other = await add_mem(ms, "她討厭香菜", user=V)
    for bad in (b, other, 99999):
        llm.script = [corr("DELETE", bad)]
        res = await ms.extractor.correct(CHAR, U, "我沒有啦", ctx_of((a, "他喜歡咖啡")))
        assert res["action"] == "NONE"
    llm.script = [corr("UPDATE", b, "他住高雄")]
    assert (await ms.extractor.correct(CHAR, U, "我搬家了", ctx_of((a, "他喜歡咖啡"))))["action"] == "NONE"
    assert (await row(db, b))["superseded_by"] is None and (await row(db, other))["superseded_by"] is None
    assert await audits(db) == []


async def test_correct_rejects_other_users_memory_even_if_in_context(env):
    ms, db, clock, llm = env
    other = await add_mem(ms, "她討厭香菜", user=V)
    llm.script = [corr("DELETE", other)]
    res = await ms.extractor.correct(CHAR, U, "我沒有", ctx_of((other, "她討厭香菜")))
    assert res["action"] == "NONE" and (await row(db, other))["superseded_by"] is None


async def test_correct_guards_confidence_length_and_privacy(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他在看醫生治療胃", sens="private")
    c = ctx_of((old, "他在看醫生治療胃"))
    llm.script = [corr("DELETE", old, conf=0.2)]
    assert (await ms.extractor.correct(CHAR, U, "沒有啦", c))["action"] == "NONE"
    llm.script = [corr("UPDATE", old, "字" * 201)]
    assert (await ms.extractor.correct(CHAR, U, "記錯了", c))["action"] == "NONE"
    llm.script = [corr("UPDATE", old, "")]
    assert (await ms.extractor.correct(CHAR, U, "記錯了", c))["action"] == "NONE"
    llm.script = [{"garbage": 1}]
    assert (await ms.extractor.correct(CHAR, U, "記錯了", c))["action"] == "NONE"
    llm.script = [corr("UPDATE", old, "他胃已經好了", sens="normal")]
    res = await ms.extractor.correct(CHAR, U, "胃已經好了", c)
    assert res["action"] == "UPDATE"
    assert (await row(db, res["new_id"]))["sensitivity"] == "private"   # 不會降級


async def test_correct_empty_context_makes_no_llm_call(env):
    ms, db, clock, llm = env
    assert (await ms.extractor.correct(CHAR, U, "記錯了", []))["action"] == "NONE"
    assert llm.calls == []


async def test_correct_async_runs_in_background_and_uses_last_recall(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他每天都喝咖啡")
    mems = await ms.recall(CHAR, U, "他每天都喝咖啡", in_guild=False)
    assert mems
    gate = asyncio.Event()

    class Slow(LLM):
        async def chat_json(self, messages, schema, **kw):
            await gate.wait()
            return corr("UPDATE", old, "他不喝咖啡了")
    ms.extractor.llm = Slow()
    t = ms.correct_async(CHAR, U, "我早就不喝咖啡了", "不喝咖啡")
    assert t is not None and not t.done()       # 立刻返回、尚未完成
    assert (await row(db, old))["superseded_by"] is None
    gate.set()
    await ms.extractor.drain()
    assert (await row(db, old))["superseded_by"] not in (None, 0)


async def test_correct_async_failure_is_swallowed(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他喜歡跑步")
    await ms.recall(CHAR, U, "他喜歡跑步", in_guild=False)
    llm.script = [RuntimeError("boom")]
    ms.correct_async(CHAR, U, "記錯了啦", "")
    await ms.extractor.drain()
    assert (await row(db, old))["superseded_by"] is None


# ------------------------------------------------------------------ appraisal
async def test_correction_regex_signal():
    for t in ("我早就不喝咖啡了", "不是啦我沒有貓", "我記錯了，是週五", "更正一下", "其實我不喜歡香菜", "已經不住台北了"):
        assert correction_signal(t), t
    for t in ("今天天氣真好", "我想吃拉麵", "你在幹嘛"):
        assert not correction_signal(t), t


class _Act:
    label, name = "在家", "home"


async def test_appraise_correction_fields_backward_compatible():
    base = {"reply_need": "normal", "react_emoji": "", "valence_impact": 0, "intensity": 0, "user_emotion": "",
            "distress_level": 0, "affection_delta": 0, "retrieval_query": "", "needs_tool": False, "topics": []}

    class L:
        def __init__(self, d):
            self.d = d

        async def chat_json(self, *a, **k):
            return self.d

    kw = dict(state=None, rel=None, activity=_Act(), recent=[])
    a = await appraise(L(dict(base)), Obj({"id": "x", "name": "阿晴"}), batch_text="今天好冷", **kw)
    assert a.memory_correction is False and a.correction_hint == ""
    a = await appraise(L(dict(base)), Obj({"id": "x", "name": "阿晴"}), batch_text="我早就不喝咖啡了", **kw)
    assert a.memory_correction is True            # 只靠正規式預訊號
    a = await appraise(L({**base, "memory_correction": True, "correction_hint": "不再喝咖啡"}),
                       Obj({"id": "x", "name": "阿晴"}), batch_text="嗯嗯", **kw)
    assert a.memory_correction is True and a.correction_hint == "不再喝咖啡"


# ------------------------------------------------------------------ edit / show / history
async def test_edit_memory_flow(env):
    ms, db, clock, llm = env
    old = await add_mem(ms, "他喜歡紅茶", imp=2, sens="private")
    new_id = await ms.edit_memory("ahqing", U, old, "他現在改喝綠茶")
    n, o = await row(db, new_id), await row(db, old)
    assert o["superseded_by"] == new_id and n["importance"] == 4 and n["source"] == "user_edit"
    assert n["sensitivity"] == "private" and n["embedding"]
    a = (await audits(db))[0]
    assert a["action"] == "EDIT" and a["source"] == "user_edit" and a["old_content"] == "他喜歡紅茶"
    # 歷史：用新舊哪個 id 查都能看到整條鏈
    h_new = await ms.memory_history("ahqing", U, new_id)
    h_old = await ms.memory_history("ahqing", U, old)
    assert len(h_new) == 1 and len(h_old) == 1
    new2 = await ms.edit_memory("ahqing", U, new_id, "他喝無糖綠茶")
    assert [r["action"] for r in await ms.memory_history("ahqing", U, new2)] == ["EDIT", "EDIT"]
    shown = await ms.get_memory("ahqing", U, new2)
    assert shown["content"] == "他喝無糖綠茶" and shown["importance"] == 4


async def test_edit_ownership_and_limits(env):
    ms, db, clock, llm = env
    mine = await add_mem(ms, "他喜歡貓", user=U)
    theirs = await add_mem(ms, "她喜歡狗", user=V)
    assert await ms.edit_memory("ahqing", U, theirs, "被改掉了") is None
    assert (await row(db, theirs))["content"] == "她喜歡狗"
    assert await ms.get_memory("ahqing", U, theirs) is None
    assert await ms.memory_history("ahqing", U, theirs) == []
    with pytest.raises(ValueError):
        await ms.edit_memory("ahqing", U, mine, "字" * 201)
    with pytest.raises(ValueError):
        await ms.edit_memory("ahqing", U, mine, "   ")
    assert await ms.edit_memory("ahqing", U, 99999, "x") is None
    assert await ms.edit_memory("ahqing", U, mine, "他喜歡貓" * 50) is not None   # 剛好 200 字
    # 已被取代的舊版本不能再編輯
    assert await ms.edit_memory("ahqing", U, mine, "再改") is None
    # owner 可以動別人的
    new_id = await ms.edit_memory("ahqing", 1, theirs, "管理員修正", any_user=True)
    assert new_id and (await row(db, new_id))["subject_user_id"] == V
    assert await ms.get_memory("ahqing", 1, theirs, any_user=True)


async def test_extraction_merge_over_user_edit_is_logged(env):
    ms, db, clock, llm = env
    mid = await add_mem(ms, "他住在台北")
    edited = await ms.edit_memory("ahqing", U, mid, "他住在台北市大安區")
    for i in range(3):
        await log_message(db, clock, character_id="ahqing", guild_id=None, channel_id=1, author_id=U, role="user",
                          content=f"我搬到新北了{i}", discord_msg_id=0, scope_key=f"dm:{U}")
    item = {"content": "他住在台北市大安區附近", "category": "fact", "importance": 3, "sensitivity": "normal",
            "keywords": [], "emotion": "", "subject_user_id": None, "follow_up": None}
    llm.script = [{"items": [item]}, {"action": "CONTRADICT", "target_id": edited}]
    await ms.extractor.extract_scope(CHAR, f"dm:{U}", U)
    assert (await row(db, edited))["superseded_by"] is not None      # merge 仍可取代
    a = [r for r in await audits(db) if r["source"] == "extract"]
    assert len(a) == 1 and a[0]["action"] == "CONTRADICT" and a[0]["memory_id"] == edited   # 但一定有紀錄


# ------------------------------------------------------------------ forget audit
async def test_forget_audits_without_content_and_forget_all_scrubs(env):
    ms, db, clock, llm = env
    m1 = await add_mem(ms, "他的祕密是 X")
    assert await ms.forget("ahqing", U, m1)
    a = await audits(db)
    assert a[-1]["action"] == "FORGET" and a[-1]["source"] == "forget" and a[-1]["old_content"] is None
    m2 = await add_mem(ms, "他喜歡海")
    new = await ms.edit_memory("ahqing", U, m2, "他喜歡山")
    assert any(r["old_content"] for r in await audits(db))
    await ms.forget_all("ahqing", U)
    assert all(r["old_content"] is None and r["new_content"] is None for r in await audits(db))
    assert await ms.memory_history("ahqing", U, new) == []   # 記憶已清空
