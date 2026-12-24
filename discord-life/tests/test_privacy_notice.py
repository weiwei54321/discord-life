"""隱私與花費相關的補強：forget-all 名實相符、/privacy 與 PRIVACY.md、隱私預設值、
預算全計入與省錢模式、備援模型、套件版本下限。全部不連網。"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest

from companion.llm import LLM, BudgetExceeded, LLMError

ROOT = Path(__file__).resolve().parent.parent
CID, U, OTHER = "xiaoyu", 1001, 2002


# ------------------------------------------------------------------ forget-all
async def _seed_everything(db, clock):
    now = clock.now()
    for uid in (U, OTHER):
        await db.execute(
            "INSERT INTO memories(character_id, subject_user_id, category, content, importance, created_at) "
            "VALUES(?,?,?,?,?,?)", (CID, uid, "fact", f"{uid} 喜歡拉麵", 3, now))
        await db.execute("INSERT INTO core_profiles VALUES(?,?,?,?)", (CID, uid, f"{uid} 的印象", now))
        await db.execute("INSERT INTO diaries(character_id,user_id,period,start_at,end_at,content,created_at) "
                         "VALUES(?,?,'day',0,1,?,?)", (CID, uid, f"今天和 {uid} 聊天", now))
        await db.execute("INSERT INTO relationships(character_id,user_id,affection,trust,familiarity,longing,stage,"
                         "nickname,msg_count) VALUES(?,?,50,50,50,0,'friend','小名',3)", (CID, uid))
        await db.execute("INSERT INTO scheduled_actions(character_id,user_id,channel_id,kind,due_at,payload_json) "
                         "VALUES(?,?,1,'followup',?,'{}')", (CID, uid, now + 60))
        await db.execute("INSERT INTO tool_log(ts,character_id,user_id,code,output) VALUES(?,?,?,'1+1','2')",
                         (now, CID, uid))
        await db.execute("INSERT INTO decision_log(ts,character_id,user_id,decision,detail_json) "
                         "VALUES(?,?,?,'reply','{}')", (now, CID, uid))
        await db.execute("INSERT INTO user_settings(user_id, timezone) VALUES(?, 'Asia/Taipei')", (uid,))
        # 私訊：他自己說的＋角色回他的
        await db.execute("INSERT INTO messages(character_id,author_id,role,content,discord_msg_id,created_at,scope_key)"
                         " VALUES(?,?,'user','私訊心事',?,?,?)", (CID, uid, uid * 10 + 1, now, f"dm:{uid}"))
        await db.execute("INSERT INTO messages(character_id,author_id,role,content,discord_msg_id,created_at,scope_key)"
                         " VALUES(?,0,'assistant','角色的回覆',?,?,?)", (CID, uid * 10 + 2, now, f"dm:{uid}"))
        # 群組：他在頻道說的
        await db.execute("INSERT INTO messages(character_id,author_id,role,content,discord_msg_id,created_at,scope_key)"
                         " VALUES(?,?,'user','群組發言',?,?,'ch:9')", (CID, uid, uid * 10 + 3, now))
        for k in (f"secret:{CID}:{uid}", f"mimic:{CID}:{uid}", f"rhythm:{CID}:{uid}", f"rhythm:other:{uid}",
                  f"rhythm_user:{uid}", f"sd:{CID}:{uid}:bday", f"overlook:{CID}:dm:{uid}",
                  f"msgedit:{uid * 10 + 1}", f"quota:{uid}", f"city:{uid}", f"secret:other:{uid}"):
            await db.execute("INSERT INTO kv(key,value) VALUES(?, '1')", (k,))
    # 群組裡角色的回覆（不屬於任何單一人）
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES(?,0,'assistant','大家好',?,'ch:9')", (CID, now))
    # 前綴撞號的別人：uid 10010 不能被 1001 的規則誤刪
    await db.execute("INSERT INTO kv(key,value) VALUES(?, '1')", (f"secret:{CID}:{U}0",))


async def _count(db, sql, params=()):
    return (await db.fetchone(sql, params))["c"]


async def test_forget_all_wipes_every_table_for_that_user_only(db, clock, cfg):
    from companion.memory import MemorySystem
    await _seed_everything(db, clock)
    ms = MemorySystem(db, None, clock, random.Random(1), cfg)
    n = await ms.forget_all(CID, U)
    assert n == 1
    rep = ms.store.last_forget_report
    assert rep["memories"] == 1 and rep["messages"] == 3 and rep["diaries"] == 1 and rep["core_profiles"] == 1

    for table, col in (("memories", "subject_user_id"), ("core_profiles", "user_id"), ("diaries", "user_id"),
                       ("relationships", "user_id"), ("scheduled_actions", "user_id"), ("tool_log", "user_id"),
                       ("decision_log", "user_id")):
        assert await _count(db, f"SELECT COUNT(*) c FROM {table} WHERE {col}=?", (U,)) == 0, table
        assert await _count(db, f"SELECT COUNT(*) c FROM {table} WHERE {col}=?", (OTHER,)) == 1, table
    # messages：他的私訊（雙方）與群組發言都刪；別人的、群組裡角色的回覆保留
    assert await _count(db, "SELECT COUNT(*) c FROM messages WHERE author_id=? OR scope_key=?", (U, f"dm:{U}")) == 0
    assert await _count(db, "SELECT COUNT(*) c FROM messages WHERE author_id=? OR scope_key=?",
                        (OTHER, f"dm:{OTHER}")) == 3
    assert await _count(db, "SELECT COUNT(*) c FROM messages WHERE content='大家好'") == 1
    # kv
    keys = {r["key"] for r in await db.fetchall("SELECT key FROM kv")}
    for gone in (f"secret:{CID}:{U}", f"mimic:{CID}:{U}", f"rhythm:{CID}:{U}", f"rhythm:other:{U}",
                 f"rhythm_user:{U}", f"sd:{CID}:{U}:bday", f"overlook:{CID}:dm:{U}", f"msgedit:{U * 10 + 1}"):
        assert gone not in keys, gone
    for kept in (f"quota:{U}", f"city:{U}", f"secret:other:{U}", f"secret:{CID}:{U}0",
                 f"secret:{CID}:{OTHER}", f"rhythm_user:{OTHER}", f"msgedit:{OTHER * 10 + 1}"):
        assert kept in keys, kept
    # 使用者自己設的設定保留（提示文字有寫）
    assert await _count(db, "SELECT COUNT(*) c FROM user_settings WHERE user_id=?", (U,)) == 1
    audit = await db.fetchall("SELECT action FROM memory_audit WHERE user_id=?", (U,))
    assert [a["action"] for a in audit] == ["FORGET_ALL"]


def test_forget_all_prompt_is_honest_about_scope_and_backups(cfg):
    from companion.commands import backup_retention_weeks, forget_all_backup_note, forget_all_scope_text
    t = forget_all_scope_text()
    for word in ("記憶", "日記", "關係", "訊息", "作息", "不會刪", "/settings"):
        assert word in t, word
    # 預設 keep 7 份每日 + 4 週 → 最多約 5 週
    assert backup_retention_weeks(cfg) == 5
    assert "5 週" in forget_all_backup_note(cfg)
    cfg.raw()["backup"]["enabled"] = False
    assert backup_retention_weeks(cfg) == 0 and "沒有開自動備份" in forget_all_backup_note(cfg)


async def test_forget_all_command_reports_scope(logged_cmd):
    bot, ctx, cmd, inter = logged_cmd
    i = inter(5)
    await cmd(bot, "memory", "forget-all").callback(i)
    text = i.response.sent[0][0]
    assert "不會刪" in text and "備份" in text and "週" in text
    out = await i.response.sent[0][2]["view"].on_confirm()
    assert ctx.mem.forgot == [("all", 5)] and "3 條記憶" in out and "備份" in out


# ------------------------------------------------------------------ /privacy 與文件
@pytest.fixture
def logged_cmd(logged):
    import test_discord_layer as T
    ctx = T.make_ctx(users=[5])
    return T.make_bot(ctx), ctx, T.cmd, T.inter


@pytest.fixture
def logged(monkeypatch):
    """跟 test_discord_layer 一樣：換掉 log_message，避免碰真的資料庫。"""
    import sys
    import types
    calls = []

    async def log_message(db, clock, **kw):
        calls.append(kw)
        return 1
    mod = types.ModuleType("companion.memory.store")
    mod.log_message = log_message
    monkeypatch.setitem(sys.modules, "companion.memory.store", mod)
    return calls


async def test_privacy_command_shows_summary_to_anyone(logged_cmd):
    bot, ctx, cmd, inter = logged_cmd
    i = inter(99)                                 # 不在白名單也能看隱私說明
    await cmd(bot, "privacy").callback(i)
    text, private = i.response.sent[0][0], i.response.sent[0][1]
    assert private and "PRIVACY.md" in text and "OpenRouter" in text and "18" in text and "AI" in text
    for num in ("110", "119", "1925", "1995", "1980"):
        assert num in text, num
    assert "/memory forget-all" in text and len(text) <= 1900


def test_privacy_doc_and_readme():
    doc = (ROOT / "PRIVACY.md").read_text(encoding="utf-8")
    for word in ("OpenRouter", "SQLite", "備份", "18 歲", "AI", "專業", "110", "119", "1925", "1995", "1980",
                 "/memory forget-all", "/privacy", "保存期限"):
        assert word in doc, word
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "PRIVACY.md" in readme and "AUTO_INSTALL" in readme
    assert "copy .env.example .env" in readme and "cp .env.example .env" in readme


# ------------------------------------------------------------------ 隱私預設值
def test_privacy_defaults(cfg):
    assert cfg.access.guild_context_include_others is False
    assert cfg.privacy.purge_deleted_messages is True
    assert "send_seed" not in (cfg.raw().get("sampling") or {})


def test_crisis_resources_parse_with_pipeline_format(cfg):
    from companion.pipeline import Pipeline
    nums = Pipeline._crisis_numbers(NS(cfg=cfg))
    got = dict(nums)
    assert got["1925"] == "安心專線" and got["1995"] == "生命線" and got["1980"] == "張老師"
    # 110／119 是緊急短號：不算諮詢專線（不參與「已附專線」判斷），另外放在專線那則的說明文字裡
    assert "110" not in got and "119" not in got
    emerg = dict(Pipeline._emergency_numbers(NS(cfg=cfg)))
    assert emerg == {"110": "報案", "119": "救護"}
    assert [n for n, _ in nums[:2]] == ["1925", "1995"]   # 角色自動附的那一則仍是前兩個


def test_requirements_pin_patched_versions():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")

    def lower(name):
        m = re.search(rf"^{name}>=([\d.]+)", req, re.M | re.I)
        assert m, name
        return tuple(int(x) for x in m.group(1).split("."))
    assert lower("pypdf") >= (7, 2, 0)
    assert lower("Pillow") >= (13, 0)
    for line in req.splitlines():
        if line.strip() and not line.startswith(("#", "tzdata")):     # tzdata 用日期當版本，不設上限
            assert "<" in line, f"{line} 沒有上限"


# ------------------------------------------------------------------ 預算
def _llm(cfg, db, clock, handler):
    llm = LLM(cfg, db, clock, transport=httpx.MockTransport(handler))
    llm.backoff_base = 0.001
    return llm


def _body(usage, text="嗨"):
    return {"model": "m", "choices": [{"message": {"role": "assistant", "content": text},
                                       "finish_reason": "stop"}], "usage": usage}


async def test_missing_cost_is_estimated_from_tokens(cfg, db, clock):
    cfg.raw()["budget"]["est_cost_per_1k_tokens"] = 0.001
    llm = _llm(cfg, db, clock, lambda r: httpx.Response(200, json=_body({"prompt_tokens": 800,
                                                                        "completion_tokens": 200})))
    r = await llm.chat([{"role": "user", "content": "hi"}], purpose="reply_vision")
    assert abs(r.cost - 0.001) < 1e-12
    assert abs(await llm.today_cost() - 0.001) < 1e-12
    # 連 usage 都沒有：用字數粗估，仍然大於 0
    llm2 = _llm(cfg, db, clock, lambda r: httpx.Response(200, json=_body(None, text="好" * 100)))
    r2 = await llm2.chat([{"role": "user", "content": "嗨" * 400}], purpose="chat")
    assert r2.cost > 0
    # 明確回 0（免費模型）就照 0
    llm3 = _llm(cfg, db, clock, lambda r: httpx.Response(200, json=_body({"prompt_tokens": 5, "cost": 0})))
    assert (await llm3.chat([], purpose="chat")).cost == 0


async def test_embed_cost_counted_when_missing(cfg, db, clock):
    body = {"data": [{"index": 0, "embedding": [1.0, 0.0]}], "usage": {"prompt_tokens": 1000}}
    llm = _llm(cfg, db, clock, lambda r: httpx.Response(200, json=body))
    await llm.embed(["x"])
    row = await db.fetchone("SELECT cost FROM usage_log WHERE purpose='embed'")
    assert abs(row["cost"] - cfg.budget.est_embed_cost_per_1k_tokens) < 1e-12


async def test_reply_degrades_instead_of_going_silent(cfg, db, clock):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=_body({"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0}))
    cfg.raw()["budget"].update({"over_budget_model": "cheap/model", "over_budget_max_tokens": 50})
    llm = _llm(cfg, db, clock, handler)
    daily = cfg.budget.daily_budget_usd
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", daily * 1.1))
    tools = [{"type": "function", "function": {"name": "t"}}]
    await llm.chat([], purpose="chat", params={"max_tokens": 250}, tools=tools, reasoning={"effort": "low"})
    p = seen[-1]
    assert p["model"] == "cheap/model" and p["max_tokens"] == 50 and "tools" not in p
    assert p["reasoning"] == {"enabled": False}
    # 看圖模型不換成聊天的便宜模型
    await llm.chat([], purpose="reply_vision", model="vision/x")
    assert seen[-1]["model"] == "vision/x"
    with pytest.raises(BudgetExceeded):          # 背景呼叫照擋
        await llm.chat([], purpose="extract")
    # 超過硬上限：連回覆都停（embed 仍放行）
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", daily * 1.0))
    with pytest.raises(BudgetExceeded):
        await llm.chat([], purpose="chat")
    assert await llm.budget_mode("embed") == "ok"


async def test_per_user_daily_cap(cfg, db, clock):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=_body({"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.06}))
    cfg.raw()["budget"].update({"per_user_daily_usd": 0.1, "over_budget_max_tokens": 40})
    llm = _llm(cfg, db, clock, handler)
    sid = f"{CID}:dm:{U}"
    await llm.chat([], purpose="chat", session_id=sid, params={"max_tokens": 200})
    await llm.chat([], purpose="chat", session_id=sid, params={"max_tokens": 200})
    assert seen[-1]["max_tokens"] == 200
    assert abs(await llm.user_today_cost(U) - 0.12) < 1e-9
    await llm.chat([], purpose="chat", session_id=sid, params={"max_tokens": 200})
    assert seen[-1]["max_tokens"] == 40                     # 這個人改用省錢模式
    with pytest.raises(BudgetExceeded):
        await llm.chat([], purpose="proactive", session_id=sid)
    await llm.chat([], purpose="chat", session_id=f"{CID}:dm:{OTHER}", params={"max_tokens": 200})
    assert seen[-1]["max_tokens"] == 200                    # 別人不受影響
    await llm.chat([], purpose="chat", session_id=f"{CID}:ch:9", params={"max_tokens": 200})
    assert seen[-1]["max_tokens"] == 200                    # 群組不歸給單一人
    clock.advance(86400)
    assert await llm.user_today_cost(U) == 0.0              # 隔天重算


# ------------------------------------------------------------------ 備援模型
async def test_fallback_model_on_missing_model(cfg, db, clock):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body["model"])
        if body["model"] == cfg.models.chat:
            return httpx.Response(404, json={"error": {"message": "No endpoints found for model"}})
        return httpx.Response(200, json=_body({"prompt_tokens": 1, "cost": 0.0}, text="備援"))
    cfg.raw()["models"]["chat_fallback"] = "backup/model"
    llm = _llm(cfg, db, clock, handler)
    r = await llm.chat([], purpose="chat")
    assert r.text == "備援" and seen == [cfg.models.chat, "backup/model"]


async def test_no_fallback_for_other_4xx_or_when_unset(cfg, db, clock):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "invalid temperature"}})
    cfg.raw()["models"]["chat_fallback"] = "backup/model"
    llm = _llm(cfg, db, clock, handler)
    with pytest.raises(LLMError):
        await llm.chat([], purpose="chat")
    assert len(calls) == 1
    cfg.raw()["models"]["chat_fallback"] = ""
    llm2 = _llm(cfg, db, clock, lambda r: httpx.Response(404, text="model not found"))
    with pytest.raises(LLMError):
        await llm2.chat([], purpose="chat")
