import json

import httpx
import pytest

from companion import runtime
from companion.types import Obj
from types import SimpleNamespace as NS


def test_partition_due_actions_expiry():
    now = 100000.0
    H = 3600
    acts = [
        {"id": 1, "due_at": now - 1 * H, "status": "pending"},
        {"id": 2, "due_at": now - 7 * H, "status": "pending"},
        {"id": 3, "due_at": now + 10, "status": "pending"},
        {"id": 4, "due_at": now - 1, "status": "done"},
        {"id": 5, "due_at": now - 6 * H, "status": "pending"},   # 剛好 6 小時 → 仍補發
    ]
    run, expired = runtime.partition_due_actions(acts, now, 6)
    assert [a["id"] for a in run] == [5, 1]
    assert [a["id"] for a in expired] == [2]


def test_nightly_transition_and_backoff():
    assert runtime.should_run_nightly("free", "sleep")
    assert not runtime.should_run_nightly(None, "sleep")
    assert not runtime.should_run_nightly("sleep", "sleep")
    assert runtime.next_backoff(0) == 1 and runtime.next_backoff(3) == 8 and runtime.next_backoff(50) == 300


def test_model_parsing():
    ids = runtime.parse_model_ids({"data": [{"id": "DeepSeek/DeepSeek-V4.1-Flash"}, {"id": "baai/bge-m3"}]})
    assert runtime.model_exists("deepseek/deepseek-v4.1-flash:floor", ids)
    assert runtime.model_exists("deepseek/deepseek-v4.1-flash:nitro", ids)
    assert not runtime.model_exists("deepseek/other", ids)


class FakeAccess:
    def list_users(self): return [1]
    def list_guilds(self): return [9]


def _ctx():
    cfg = Obj({"openrouter": {"base_url": "https://or.test/api/v1"},
               "models": {"chat": "deepseek/deepseek-v4.1-flash:floor", "embed": "baai/bge-m3"},
               "owner_id": 1})
    return NS(cfg=cfg, access=FakeAccess(), characters={"a": Obj({"id": "a", "token_env": "TOK_A_TEST"})})


@pytest.mark.asyncio
async def test_run_check_ok_and_missing_model(monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.delenv("TOK_A_TEST", raising=False)

    def handler_ok(req: httpx.Request):
        assert req.headers["authorization"] == "Bearer k"
        if req.url.path.endswith("/embeddings/models"):
            return httpx.Response(200, json={"data": [{"id": "baai/bge-m3"}]})
        return httpx.Response(200, json={"data": [{"id": "deepseek/deepseek-v4.1-flash"}]})

    rc = await runtime.run_check(_ctx(), transport=httpx.MockTransport(handler_ok))
    out = capsys.readouterr().out
    assert rc in (0, 1)   # 套件是否齊全取決於環境；模型列不得失敗
    assert "deepseek/deepseek-v4.1-flash:floor" in out
    assert not any("FAIL" in l for l in out.splitlines() if "模型" in l)

    def handler_bad(req):
        return httpx.Response(200, json={"data": [{"id": "x/y"}]})

    rc = await runtime.run_check(_ctx(), transport=httpx.MockTransport(handler_bad))
    out = capsys.readouterr().out
    assert rc == 1 and any("FAIL" in l for l in out.splitlines() if "對話模型" in l)


@pytest.mark.asyncio
async def test_run_check_no_key(monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    rc = await runtime.run_check(_ctx(), transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    assert rc == 1


class FakeDB:
    def __init__(self, rows): self.rows, self.updates = rows, []
    async def fetchall(self, sql, params=()): return list(self.rows)
    async def execute(self, sql, params=()): self.updates.append(params)


@pytest.mark.asyncio
async def test_process_due_actions():
    now = 100000.0
    rows = [{"id": 1, "character_id": "a", "user_id": 5, "channel_id": 7, "kind": "wake_reply", "due_at": now - 60, "status": "pending"},
            {"id": 2, "character_id": "a", "user_id": 5, "channel_id": 7, "kind": "wake_reply", "due_at": now - 10 * 3600, "status": "pending"}]
    ran = []

    class P:
        async def run_scheduled(self, char, a, sender): ran.append((a["id"], sender))

    ctx = NS(clock=NS(now=lambda: now), db=FakeDB(rows), cfg=Obj({"behavior": {"catchup_max_hours": 6}}),
             characters={"a": Obj({"id": "a"})}, pipeline=P())
    n = await runtime.process_due_actions(ctx, lambda c, a: "S")
    assert n == 1 and ran == [(1, "S")]
    assert (2,) in ctx.db.updates and (1,) in ctx.db.updates


@pytest.mark.asyncio
async def test_run_check_vision_model(monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    ctx = _ctx()
    ctx.cfg.raw()["models"]["vision"] = "vis/missing"
    ctx.cfg.raw()["vision"] = {"enabled": True}

    def handler(req):
        if req.url.path.endswith("/embeddings/models"):
            return httpx.Response(200, json={"data": [{"id": "baai/bge-m3"}]})
        return httpx.Response(200, json={"data": [{"id": "deepseek/deepseek-v4.1-flash"}]})

    assert await runtime.run_check(ctx, transport=httpx.MockTransport(handler)) == 1
    out = capsys.readouterr().out
    assert any("FAIL" in l for l in out.splitlines() if "視覺模型" in l)
    assert any("Pillow" in l and "OK" in l for l in out.splitlines())
