from __future__ import annotations

import asyncio
import json
import os
import time

import httpx
import numpy as np
import pytest

from companion.access import Access
from companion.config import ConfigError, load_characters, load_config, load_dotenv
from companion.llm import LLM, BudgetExceeded, LLMError
from companion.llm_params import derive_params, reasoning_for
from companion.tools.pyeval import PYEVAL_TOOL, run_pyeval
from companion.types import CharacterState, Obj
from tests.conftest import ROOT

EXPECTED_TABLES = {"character_state", "relationships", "user_settings", "messages", "memories",
                   "core_profiles", "diaries", "daily_plans", "scheduled_actions", "channel_config",
                   "allow_users", "allow_guilds", "kv", "tool_log", "usage_log", "decision_log"}


# ---------- db ----------
async def test_db_schema_and_wal(db, tmp_path):
    rows = await db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
    assert EXPECTED_TABLES <= {r["name"] for r in rows}
    assert (await db.fetchone("PRAGMA journal_mode"))["journal_mode"] == "wal"
    from companion.db import _MIGRATIONS
    assert (await db.fetchone("SELECT value FROM kv WHERE key='schema_version'"))["value"] == str(max(_MIGRATIONS))
    rid = await db.execute("INSERT INTO kv(key,value) VALUES('a','b')")
    assert rid >= 1
    await db.executemany("INSERT INTO allow_users(user_id) VALUES(?)", [(1,), (2,)])
    assert len(await db.fetchall("SELECT * FROM allow_users")) == 2
    assert await db.fetchone("SELECT * FROM allow_users WHERE user_id=99") is None


async def test_db_reopen_idempotent(tmp_path):
    from companion.db import DB
    p = str(tmp_path / "x.db")
    d = await DB.open(p)
    await d.execute("INSERT INTO kv(key,value) VALUES('k','v')")
    await d.close()
    d = await DB.open(p)
    assert (await d.fetchone("SELECT value FROM kv WHERE key='k'"))["value"] == "v"
    await d.close()


async def test_db_concurrent_writes(db):
    await asyncio.gather(*[db.execute("INSERT INTO allow_users(user_id) VALUES(?)", (i,)) for i in range(50)])
    assert (await db.fetchone("SELECT COUNT(*) c FROM allow_users"))["c"] == 50


# ---------- llm ----------
def make_llm(cfg, db, clock, handler):
    llm = LLM(cfg, db, clock, transport=httpx.MockTransport(handler))
    llm.backoff_base = 0.001
    return llm


def ok_body(text="嗨", cost=0.0004, **msg):
    m = {"role": "assistant", "content": text}
    m.update(msg)
    return {"model": "deepseek/x", "choices": [{"message": m, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "cost": cost}}


async def test_llm_chat_success_and_payload(cfg, db, clock, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["headers"] = req.headers
        return httpx.Response(200, json=ok_body())

    llm = make_llm(cfg, db, clock, handler)
    r = await llm.chat([{"role": "user", "content": "hi"}], purpose="reply", character_id="xiaoyu",
                       params={"temperature": 0.7}, reasoning={"enabled": False})
    assert r.text == "嗨" and r.cost == 0.0004 and r.prompt_tokens == 10
    assert seen["body"]["model"] == cfg.models.chat
    assert seen["body"]["reasoning"] == {"enabled": False}
    assert seen["body"]["temperature"] == 0.7
    assert seen["headers"]["authorization"] == "Bearer sk-test"
    assert seen["headers"]["x-openrouter-title"] == "discord-life"
    row = await db.fetchone("SELECT * FROM usage_log")
    assert row["purpose"] == "reply" and row["character_id"] == "xiaoyu" and row["cost"] == 0.0004
    assert abs(await llm.today_cost() - 0.0004) < 1e-9
    await llm.aclose()


async def test_llm_provider_sent(cfg, db, clock):
    cfg.raw()["openrouter"]["provider"] = {"require_parameters": True}
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=ok_body())

    llm = make_llm(cfg, db, clock, handler)
    await llm.chat([], purpose="reply")
    assert seen["body"]["provider"] == {"require_parameters": True}


async def test_llm_retry_429_then_ok(cfg, db, clock):
    n = {"c": 0}

    def handler(req):
        n["c"] += 1
        return httpx.Response(429, json={"error": "slow"}) if n["c"] < 3 else httpx.Response(200, json=ok_body())

    llm = make_llm(cfg, db, clock, handler)
    r = await llm.chat([], purpose="reply")
    assert r.text == "嗨" and n["c"] == 3
    assert (await db.fetchone("SELECT COUNT(*) c FROM usage_log"))["c"] == 1


async def test_llm_gives_up(cfg, db, clock):
    n = {"c": 0}

    def handler(req):
        n["c"] += 1
        return httpx.Response(503, text="down")

    llm = make_llm(cfg, db, clock, handler)
    with pytest.raises(LLMError):
        await llm.chat([], purpose="reply")
    assert n["c"] == cfg.openrouter.max_retries + 1


async def test_llm_400_no_retry(cfg, db, clock):
    n = {"c": 0}

    def handler(req):
        n["c"] += 1
        return httpx.Response(400, json={"error": "bad"})

    llm = make_llm(cfg, db, clock, handler)
    with pytest.raises(LLMError):
        await llm.chat([], purpose="reply")
    assert n["c"] == 1


async def test_llm_json_strict_and_fallback(cfg, db, clock):
    bodies = []
    texts = iter(['{"a": 1}', '好的，結果如下：\n```json\n{"a": 2}\n```', "完全不是json"])

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=ok_body(next(texts)))

    llm = make_llm(cfg, db, clock, handler)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    assert await llm.chat_json([], schema, purpose="appraisal") == {"a": 1}
    assert bodies[0]["response_format"]["type"] == "json_schema"
    assert bodies[0]["response_format"]["json_schema"]["strict"] is True
    assert await llm.chat_json([], schema, purpose="appraisal") == {"a": 2}
    with pytest.raises(LLMError):
        await llm.chat_json([], schema, purpose="appraisal")


async def test_llm_embed_normalized(cfg, db, clock):
    def handler(req):
        assert req.url.path.endswith("/embeddings")
        body = json.loads(req.content)
        assert body["model"] == cfg.models.embed
        data = [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 4.0]}]
        return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 4, "cost": 1e-7}})

    llm = make_llm(cfg, db, clock, handler)
    e = await llm.embed(["a", "b"])
    assert e.dtype == np.float32 and e.shape == (2, 2)
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0)
    assert np.allclose(e[0], [0.6, 0.8]) and np.allclose(e[1], [0, 1])


async def test_llm_budget(cfg, db, clock):
    llm = make_llm(cfg, db, clock, lambda r: httpx.Response(200, json=ok_body()))
    budget = cfg.budget.daily_budget_usd
    # 70%：全部可用
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", budget * 0.7))
    await llm.chat([], purpose="proactive_msg")
    # 85%：proactive/chime 擋掉，其他可
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", budget * 0.15))
    with pytest.raises(BudgetExceeded):
        await llm.chat([], purpose="proactive_msg")
    with pytest.raises(BudgetExceeded):
        await llm.chat([], purpose="chime_gate")
    await llm.chat([], purpose="appraisal")
    # 100%：只剩 reply
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", budget * 0.2))
    with pytest.raises(BudgetExceeded):
        await llm.chat([], purpose="appraisal")
    await llm.chat([], purpose="reply")
    assert issubclass(BudgetExceeded, LLMError)


async def test_llm_budget_resets_next_day(cfg, db, clock):
    llm = make_llm(cfg, db, clock, lambda r: httpx.Response(200, json=ok_body()))
    await db.execute("INSERT INTO usage_log(ts,purpose,cost) VALUES(?,?,?)", (clock.now(), "x", 99.0))
    with pytest.raises(BudgetExceeded):
        await llm.chat([], purpose="appraisal")
    clock.advance(86400 * 2)
    await llm.chat([], purpose="appraisal")


# ---------- llm_params ----------
def st(mood=0.0, energy=0.7, social=0.5):
    return CharacterState("c", mood=mood, energy=energy, social=social)


def test_params_empty_plans(cfg):
    assert derive_params(cfg, Obj({}), st(), "none") == {}
    assert derive_params(cfg, Obj({}), st(), "react") == {}


def test_params_bounds_and_monotonic(cfg):
    char = Obj({})
    s = cfg.sampling
    lo = derive_params(cfg, char, st(-1, 0.0, 0.0), "normal")
    hi = derive_params(cfg, char, st(1, 1.0, 1.0), "normal")
    assert s.temp_min <= lo["temperature"] <= hi["temperature"] <= s.temp_max
    assert 0 <= lo["presence_penalty"] <= hi["presence_penalty"] <= 0.5
    assert lo["top_p"] < hi["top_p"] <= 0.95
    energies = [derive_params(cfg, char, st(0.2, e, 0.5), "normal") for e in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for a, b in zip(energies, energies[1:]):
        assert a["temperature"] <= b["temperature"] and a["top_p"] <= b["top_p"]
    moods = [derive_params(cfg, char, st(m, 0.7, 0.5), "normal")["temperature"] for m in (-0.5, 0.0, 0.5)]
    assert moods[0] < moods[1] < moods[2] or moods[0] == moods[1]  # 小心 |mood| 的 arousal 項
    freq = [derive_params(cfg, char, st(), "normal", r)["frequency_penalty"] for r in (0, 0.5, 1)]
    assert freq == sorted(freq) and abs(freq[0] - 0.3) < 1e-9 and abs(freq[2] - 0.5) < 1e-9


def test_params_max_tokens_and_stop(cfg):
    p = {pl: derive_params(cfg, Obj({}), st(), pl, 0.0, ["阿明"]) for pl in ("short", "normal", "deep")}
    assert [p[k]["max_tokens"] for k in ("short", "normal", "deep")] == [40, 100, 250]
    assert "\n阿明:" in p["short"]["stop"] and "\n阿明：" in p["short"]["stop"] and "\n使用者" in p["short"]["stop"]
    cfg.raw()["sampling"]["max_tokens"]["hard_cap"] = 60
    assert derive_params(cfg, Obj({}), st(), "deep")["max_tokens"] == 60


def test_params_char_base_and_extra(cfg):
    char = Obj({"speech_style": {"base_temperature": 1.0}})
    a = derive_params(cfg, char, st(), "normal")["temperature"]
    b = derive_params(cfg, Obj({}), st(), "normal")["temperature"]
    assert a > b
    cfg.raw()["sampling"]["extra"] = {"min_p": 0.05}
    assert derive_params(cfg, char, st(), "normal")["min_p"] == 0.05


def test_reasoning_for(cfg):
    assert reasoning_for(cfg, "chat") == {"enabled": False}
    assert reasoning_for(cfg, "extraction") == {"effort": "low"}
    assert reasoning_for(cfg, "nonexistent") == {"enabled": False}


# ---------- access ----------
async def test_access_rules(cfg, db):
    cfg.raw()["access"]["allow_users"] = [11]
    cfg.raw()["access"]["allow_guilds"] = [500]
    a = Access(cfg, db, owner_id=1)
    await a.load()
    assert a.is_owner(1) and not a.is_owner(11)
    assert a.user_allowed(1) and a.user_allowed(11) and not a.user_allowed(12)
    assert a.guild_allowed(500) and not a.guild_allowed(501)
    assert a.may_trigger(11, None) and not a.may_trigger(12, None)
    assert a.may_trigger(11, 500) and not a.may_trigger(12, 500) and not a.may_trigger(11, 501)
    assert a.may_trigger(1, 500) and not a.may_trigger(1, 501)
    await a.add_user(12)
    await a.add_guild(501)
    assert a.may_trigger(12, 501)
    await a.remove_user(12)
    assert not a.user_allowed(12) and a.list_users() == [11] and a.list_guilds() == [500, 501]
    # 重新載入：被移除的 config 名單不會復活
    await a.remove_user(11)
    a2 = Access(cfg, db, owner_id=1)
    await a2.load()
    assert not a2.user_allowed(11) and a2.guild_allowed(501)


async def test_access_roles(cfg, db):
    cfg.raw()["access"]["allow_users"] = []
    cfg.raw()["access"]["allow_guilds"] = [500]
    cfg.raw()["access"]["allow_roles"] = [900]
    cfg.raw()["access"]["allow_rule"] = [901]          # 別名也收
    a = Access(cfg, db, owner_id=1)
    await a.load()
    assert a.list_roles() == [900, 901]
    # 還沒看過這個人 → 不允許
    assert not a.may_trigger(20, 500)
    a.note_member(500, 20, [123, 900])
    assert a.may_trigger(20, 500) and a.user_allowed(20, 500)
    # DM 不適用、別的伺服器不適用（即使看過他）
    assert not a.may_trigger(20, None) and not a.user_allowed(20)
    a.note_member(501, 20, [900])
    assert not a.may_trigger(20, 501)
    await a.add_guild(501)
    assert a.may_trigger(20, 501)
    # 身分組被拔掉：下一則訊息起失效
    a.note_member(500, 20, [123])
    assert not a.may_trigger(20, 500)
    # owner 移除身分組：快取清空，重新載入也不會被 config 復活
    a.note_member(500, 20, [901])
    assert a.may_trigger(20, 500)
    await a.remove_role(901)
    assert not a.may_trigger(20, 500)
    a2 = Access(cfg, db, owner_id=1)
    await a2.load()
    assert a2.list_roles() == [900]


async def test_access_no_owner(cfg, db):
    a = Access(cfg, db, owner_id=0)
    await a.load()
    assert not a.is_owner(0) and not a.user_allowed(0)


# ---------- pyeval ----------
def test_pyeval_schema():
    assert PYEVAL_TOOL["function"]["name"] == "pyeval"
    assert "code" in PYEVAL_TOOL["function"]["parameters"]["properties"]


@pytest.fixture
def pycfg(cfg, tmp_path):
    cfg.raw()["paths"]["sandbox"] = str(tmp_path / "sb")
    cfg.raw()["pyeval"]["timeout_s"] = 2
    return cfg


async def test_pyeval_basic_and_log(pycfg, db, clock):
    out = await run_pyeval("print(6*7)", pycfg, db, clock, "xiaoyu", 1)
    assert out == "42"
    row = await db.fetchone("SELECT * FROM tool_log")
    assert row["code"] == "print(6*7)" and row["output"] == "42" and row["character_id"] == "xiaoyu"
    out = await run_pyeval("import os; print(os.getcwd())", pycfg, db, clock, "x", 1)
    assert out.replace("\\", "/").rstrip("/").endswith("sb")


async def test_pyeval_no_secret_env(pycfg, db, clock, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-SECRET")
    monkeypatch.setenv("TOKEN_XIAOYU", "tok-SECRET")
    out = await run_pyeval("import os; print(sorted(os.environ))", pycfg, db, clock, "x", 1)
    assert "SECRET" not in out and "OPENROUTER" not in out and "TOKEN_" not in out
    out = await run_pyeval("import os; print(os.environ.get('OPENROUTER_API_KEY'))", pycfg, db, clock, "x", 1)
    assert out == "None"


async def test_pyeval_timeout_kills(pycfg, db, clock):
    t = time.monotonic()
    out = await run_pyeval("import time\nwhile True: time.sleep(0.1)", pycfg, db, clock, "x", 1)
    assert time.monotonic() - t < 8
    assert "逾時" in out


async def test_pyeval_timeout_kills_child_tree(pycfg, db, clock, tmp_path):
    marker = tmp_path / "alive.txt"
    pycfg.raw()["pyeval"]["allow_subprocess"] = True   # 預設禁止子行程；這裡刻意放行以測試殺整棵樹
    code = (f"import subprocess,sys\n"
            f"subprocess.Popen([sys.executable,'-c',\"import time;time.sleep(4);open('{marker.as_posix()}','w').write('x')\"])\n"
            f"import time; time.sleep(30)")
    out = await run_pyeval(code, pycfg, db, clock, "x", 1)
    assert "逾時" in out
    await asyncio.sleep(5)
    assert not marker.exists()


async def test_pyeval_truncation_and_errors(pycfg, db, clock):
    out = await run_pyeval("print('a'*5000)", pycfg, db, clock, "x", 1)
    assert len(out) < 1600 and "截斷" in out
    out = await run_pyeval("raise ValueError('boom')", pycfg, db, clock, "x", 1)
    assert "ValueError" in out and "boom" in out
    out = await run_pyeval("pass", pycfg, db, clock, "x", 1)
    assert "沒有輸出" in out


# ---------- config / characters ----------
def test_load_config_owner(monkeypatch):
    monkeypatch.setenv("OWNER_ID", "12345")
    assert load_config(str(ROOT / "config.yaml")).raw()["owner_id"] == 12345
    monkeypatch.setenv("OWNER_ID", "abc")
    with pytest.raises(ConfigError):
        load_config(str(ROOT / "config.yaml"))
    monkeypatch.delenv("OWNER_ID")
    assert load_config(str(ROOT / "config.yaml")).raw()["owner_id"] == 0


def test_load_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text('# c\nFOO_A=1\nFOO_B="two words"\nFOO_C=3 # note\nEXISTING=new\n', encoding="utf-8")
    monkeypatch.setenv("EXISTING", "old")
    monkeypatch.delenv("FOO_A", raising=False)
    monkeypatch.delenv("FOO_B", raising=False)
    monkeypatch.delenv("FOO_C", raising=False)
    load_dotenv(str(tmp_path))
    assert os.environ["FOO_A"] == "1" and os.environ["FOO_B"] == "two words"
    assert os.environ["FOO_C"] == "3" and os.environ["EXISTING"] == "old"
    for k in ("FOO_A", "FOO_B", "FOO_C"):
        os.environ.pop(k, None)


def test_load_characters_real(cfg):
    cfg.raw()["paths"]["characters"] = str(ROOT / "characters")
    chars = load_characters(cfg)
    assert {"xiaoyu", "ahqing", "yiheng", "yunjie", "boyu"} <= set(chars)
    assert not any(k.startswith("_") or k == "mychar" for k in chars)  # _template / _events 被跳過
    x, a = chars["xiaoyu"], chars["ahqing"]
    assert x.token_env == "TOKEN_XIAOYU" and a.token_env == "TOKEN_AHQING"
    assert x.temperament.chronotype == "night" and x.temperament.attachment == "anxious"
    assert a.temperament.chronotype == "morning" and a.temperament.attachment == "secure"
    for c in (x, a):
        for k in ("period_drop", "exclaim_collapse", "tilde", "bubble_split", "haha_len", "typo", "description"):
            assert k in c.texting_habits
        assert c.schedule.weekday and c.schedule.weekend and c.schedule.timezone
        for seg in list(c.schedule.weekday) + list(c.schedule.weekend):
            assert {"from", "to", "activity", "jitter_min", "availability", "label"} <= set(seg)
        assert c.example_dialogues and c.interests and c.presence and c.stance.default and c.stance.owner
        for d in c.example_dialogues:
            for line in d["char"]:
                assert not line.endswith("。")


def test_template_is_valid_yaml():
    import yaml
    d = yaml.safe_load((ROOT / "characters" / "_template.yaml").read_text(encoding="utf-8"))
    from companion.config import REQUIRED_CHAR_KEYS
    assert all(k in d for k in REQUIRED_CHAR_KEYS)


def test_load_characters_validation(cfg, tmp_path):
    (tmp_path / "bad.yaml").write_text("id: bad\nname: x\n", encoding="utf-8")
    cfg.raw()["paths"]["characters"] = str(tmp_path)
    with pytest.raises(ConfigError) as e:
        load_characters(cfg)
    assert "bad.yaml" in str(e.value) and "token_env" in str(e.value)


async def test_clock_speed():
    from companion.clock import Clock
    c = Clock(speed=100)
    t0 = c.now()
    await c.sleep(1.0)  # 實際約 0.01 秒
    assert 0.8 < c.now() - t0 < 3.0
    assert c.local("Asia/Taipei").tzinfo is not None


# ---------- 供應商忽略「關閉思考」：截斷 / 空白 JSON（VPS 實際日誌）----------
def _len_body(text, rt, provider="SomeProv"):
    return {"model": "deepseek/x", "provider": provider,
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 300, "cost": 0.0001,
                      "completion_tokens_details": {"reasoning_tokens": rt}}}


FULL_APPRAISAL = ('{"reply_need":"short","react_emoji":"","valence_impact":0.3,"intensity":0.2,"user_emotion":"調皮",'
                  '"distress_level":0,"affection_delta":0.5,"retrieval_query":"x","needs_tool":false,"tool_kinds":[],'
                  '"topics":["玩"],"memory_correction":false,"correction_hint":"","directed_hostility":0,"apology":false}')


async def test_llm_retries_when_hidden_reasoning_eats_budget(cfg, db, clock, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body["max_tokens"])
        if len(seen) == 1:
            return httpx.Response(200, json=_len_body("", 290))          # 空白：全被思考吃掉
        return httpx.Response(200, json=ok_body(FULL_APPRAISAL))

    llm = make_llm(cfg, db, clock, handler)
    out = await llm.chat_json([{"role": "user", "content": "x"}], {"type": "object"}, purpose="appraisal",
                              params={"max_tokens": 300})
    assert out["reply_need"] == "short"
    assert len(seen) == 2 and seen[1] > 300 + 290


async def test_llm_no_retry_without_max_tokens_or_reasoning(cfg, db, clock, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json=_len_body("好長的回覆", 0))   # 正常的長度截斷，不重試

    llm = make_llm(cfg, db, clock, handler)
    res = await llm.chat([{"role": "user", "content": "x"}], purpose="chat", params={"max_tokens": 40})
    assert res.finish_reason == "length" and len(calls) == 1


def test_salvage_truncated_json():
    from companion.llm import _salvage_json
    t = ('{"reply_need":"short","react_emoji":"","valence_impact":0.3,"intensity":0.2,'
         '"user_emotion":"調皮、疑惑","distress_level":0,"affection_delta":0.5')
    assert _salvage_json(t) == {"reply_need": "short", "react_emoji": "", "valence_impact": 0.3,
                                "intensity": 0.2, "user_emotion": "調皮、疑惑", "distress_level": 0}   # 0.5 可能沒寫完 → 丟
    assert _salvage_json('{"a":1,"b":"完整"') == {"a": 1, "b": "完整"}       # 最後是完整字串 → 保留
    assert _salvage_json('{"a":1,"b":"沒寫') == {"a": 1}
    assert _salvage_json('{\n  "affection_delta": 0,\n') == {"affection_delta": 0}
    assert _salvage_json('{"topics":["a,b","c"],"x":"有,逗號') == {"topics": ["a,b", "c"]}
    assert _salvage_json("") is None and _salvage_json('{"a":') is None


async def test_appraisal_uses_salvaged_fields(cfg, db, clock, monkeypatch):
    """重試後仍截斷：保留完整欄位，不再整個退回預設。"""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    from companion.state.appraisal import appraise
    from companion.types import Activity
    cut = FULL_APPRAISAL.split(',"distress_level"')[0]

    def handler(req):
        return httpx.Response(200, json=_len_body(cut, 0))

    llm = make_llm(cfg, db, clock, handler)
    a = await appraise(llm, Obj({"id": "xiaoyu", "name": "小雨"}), state=None, rel=None,
                       activity=Activity(name="free", availability=1.0, until=0, presence="online", label="在家"),
                       recent=[], batch_text="嘿嘿")
    assert a.reply_need == "short" and a.valence_impact == 0.3 and a.user_emotion == "調皮"
