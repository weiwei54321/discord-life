"""OpenRouter 客戶端：chat / chat_json / embed，重試、預算、usage_log。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import numpy as np

from .types import ChatResult, Obj

log = logging.getLogger("companion.llm")


class LLMError(Exception):
    pass


class BudgetExceeded(LLMError):
    pass


def _extract_json(text: str):
    """從文字中盡量取出 JSON 物件（處理 ```json 圍欄與前後贅字）。"""
    text = (text or "").strip()
    if not text:
        raise ValueError("empty")
    try:
        return json.loads(text)
    except ValueError:
        pass
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(text[i:])
                return obj
            except ValueError:
                continue
    raise ValueError("no json found")


def _salvage_json(text: str) -> dict | None:
    """被截斷的 JSON 物件：裁到最後一個「頂層、完整」的欄位再補上 }。救不回來回 None。"""
    text = text or ""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc, cut = 0, False, False, -1
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
        elif c == "," and depth == 1:
            cut = i
    tail = text[start:].rstrip()
    if depth == 1 and not in_str and tail.endswith(('"', "]", "}", "true", "false", "null")):
        try:      # 最後一個欄位本身已完整（數字不算：可能截在一半）
            out = json.loads(tail + "}")
            if isinstance(out, dict) and out:
                return out
        except ValueError:
            pass
    if cut < 0:
        return None
    try:
        out = json.loads(text[start:cut] + "}")
    except ValueError:
        return None
    return out if isinstance(out, dict) and out else None


class LLM:
    def __init__(self, cfg: Obj, db, clock, *, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self.db = db
        self.clock = clock
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        o = cfg.openrouter
        self.base_url = str(o.base_url).rstrip("/")
        self.max_retries = int(o.get("max_retries", 3))
        self.backoff_base = 1.0
        self._client = httpx.AsyncClient(timeout=float(o.get("timeout_s", 60)), transport=transport)

    # ---- helpers ----
    def _headers(self) -> dict:
        o = self.cfg.openrouter
        h = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
             "X-OpenRouter-Title": str(o.get("title", "discord-life") or "discord-life")}
        ref = o.get("referer", "")
        if ref:
            h["HTTP-Referer"] = str(ref)
        return h

    def _tz(self) -> ZoneInfo:
        try:
            return ZoneInfo(self.cfg.behavior.get("timezone", "Asia/Taipei"))
        except Exception:
            return ZoneInfo("UTC")

    async def today_cost(self) -> float:
        tz = self._tz()
        now = datetime.fromtimestamp(self.clock.now(), tz)
        start = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        row = await self.db.fetchone("SELECT COALESCE(SUM(cost),0) AS c FROM usage_log WHERE ts>=?", (start,))
        return float(row["c"]) if row else 0.0

    async def _check_budget(self, purpose: str) -> None:
        b = self.cfg.budget
        daily = float(b.daily_budget_usd)
        soft = float(b.get("soft_ratio", 0.8))
        if purpose.startswith("reply") or purpose.startswith("embed"):
            return
        cost = await self.today_cost()
        if purpose.startswith(("proactive", "chime")) and cost >= soft * daily:
            raise BudgetExceeded(f"{purpose}: 今日花費 {cost:.4f} 已達軟上限 {soft * daily:.4f}")
        if cost >= daily:
            raise BudgetExceeded(f"{purpose}: 今日花費 {cost:.4f} 已達每日預算 {daily:.4f}")

    async def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = await self._client.post(url, json=payload, headers=self._headers())
            except httpx.TransportError as e:
                last = e
            else:
                if r.status_code == 429 or r.status_code >= 500:
                    last = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                    ra = r.headers.get("retry-after")
                    if attempt < self.max_retries:
                        delay = self.backoff_base * (2 ** attempt)
                        if ra:
                            try:
                                delay = max(delay, min(float(ra), 30.0))
                            except ValueError:
                                pass
                        await asyncio.sleep(delay)
                    continue
                if r.status_code >= 400:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                try:
                    data = r.json()
                except ValueError as e:
                    raise LLMError(f"回應不是 JSON：{r.text[:200]}") from e
                if isinstance(data, dict) and data.get("error") and not data.get("choices") and not data.get("data"):
                    err = data["error"]
                    code = err.get("code") if isinstance(err, dict) else None
                    last = LLMError(f"API error: {err}")
                    if isinstance(code, int) and (code == 429 or code >= 500) and attempt < self.max_retries:
                        await asyncio.sleep(self.backoff_base * (2 ** attempt))
                        continue
                    raise last
                return data
            if attempt < self.max_retries:
                await asyncio.sleep(self.backoff_base * (2 ** attempt))
        raise LLMError(f"重試 {self.max_retries} 次後仍失敗：{last}")

    async def _log_usage(self, character_id, purpose, model, usage: dict | None) -> tuple[int, int, float]:
        u = usage or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        cost = float(u.get("cost") or 0.0)
        await self.db.execute(
            "INSERT INTO usage_log(ts,character_id,purpose,model,prompt_tokens,completion_tokens,cost) "
            "VALUES(?,?,?,?,?,?,?)", (self.clock.now(), character_id, purpose, model, pt, ct, cost))
        return pt, ct, cost

    # ---- public ----
    async def _chat(self, messages, *, purpose, character_id=None, params=None, tools=None,
                    reasoning=None, session_id=None, response_format=None, model=None,
                    _retried: bool = False) -> ChatResult:
        await self._check_budget(purpose)
        model = str(model or self.cfg.models.chat)
        payload: dict = {"model": model, "messages": messages}
        if params:
            payload.update(params)
        if tools:
            payload["tools"] = tools
        if reasoning is not None:
            payload["reasoning"] = reasoning
        if response_format is not None:
            payload["response_format"] = response_format
        if session_id:
            payload["session_id"] = session_id
        prov = self.cfg.raw().get("openrouter", {}).get("provider") or {}
        if prov:
            payload["provider"] = prov
        payload["usage"] = {"include": True}
        data = await self._post("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"回應沒有 choices：{str(data)[:200]}")
        ch = choices[0]
        msg = ch.get("message") or {}
        pt, ct, cost = await self._log_usage(character_id, purpose, data.get("model", model), data.get("usage"))
        details = (data.get("usage") or {}).get("completion_tokens_details") or {}
        try:
            rt = int(details.get("reasoning_tokens") or 0)
        except (TypeError, ValueError):
            rt = 0
        res = ChatResult(text=msg.get("content") or "", finish_reason=ch.get("finish_reason") or "stop",
                         tool_calls=list(msg.get("tool_calls") or []), cost=cost,
                         prompt_tokens=pt, completion_tokens=ct, reasoning_tokens=rt)
        # 有些供應商（:floor 隨機選到的）忽略「關閉思考」：隱藏思考 token 會吃掉 max_tokens，
        # 結果正文被截斷甚至是空的。這時補回被吃掉的額度重試一次（只多付那次實際用到的 token）。
        mt = (params or {}).get("max_tokens")
        if (not _retried and mt and res.finish_reason == "length" and not res.tool_calls
                and (rt > 0 or not res.text.strip())):
            self._warn_hidden_reasoning(data, model, purpose, rt)
            p2 = dict(params)
            p2["max_tokens"] = min(int(mt) * 2 + max(rt, 300), 4000)
            return await self._chat(messages, purpose=purpose, character_id=character_id, params=p2,
                                    tools=tools, reasoning=reasoning, session_id=session_id,
                                    response_format=response_format, model=model, _retried=True)
        return res

    def _warn_hidden_reasoning(self, data: dict, model: str, purpose: str, rt: int) -> None:
        prov = str(data.get("provider") or "?")
        now = self.clock.now()
        warned = getattr(self, "_reasoning_warned", None)
        if warned is None:
            warned = self._reasoning_warned = {}
        if now - warned.get(prov, -1e18) < 3600:
            return
        warned[prov] = now
        log.warning("供應商 %s（%s）在關閉思考時仍用了 %d 個思考 token，正文被截斷（%s）；已自動放寬 max_tokens 重試。"
                    "常發生的話可在 config.yaml 的 openrouter.provider 排除這個供應商。", prov, model, rt, purpose)

    async def chat(self, messages, *, purpose, character_id=None, params=None, tools=None,
                   reasoning=None, session_id=None, model=None) -> ChatResult:
        return await self._chat(messages, purpose=purpose, character_id=character_id, params=params,
                                tools=tools, reasoning=reasoning, session_id=session_id, model=model)

    async def chat_json(self, messages, schema: dict, *, purpose, character_id=None,
                        params=None, reasoning=None, salvage: bool = False) -> dict:
        """salvage=True：回應被截斷時，保留已完整的欄位（缺的欄位由呼叫端補預設）。"""
        rf = {"type": "json_schema", "json_schema": {"name": "result", "strict": True, "schema": schema}}
        res = await self._chat(messages, purpose=purpose, character_id=character_id, params=params,
                               reasoning=reasoning, response_format=rf)
        try:
            out = _extract_json(res.text)
        except ValueError as e:
            out = _salvage_json(res.text) if salvage else None
            if out is None:
                raise LLMError(f"無法從回應解析 JSON（finish={res.finish_reason}, tokens={res.completion_tokens}, "
                               f"reasoning={res.reasoning_tokens}）：{res.text[:200]!r}") from e
            log.info("%s：JSON 不完整（finish=%s），保留 %d 個完整欄位", purpose, res.finish_reason, len(out))
        if not isinstance(out, dict):
            raise LLMError(f"JSON 不是物件：{res.text[:200]!r}")
        return out

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, int(self.cfg.models.get("embed_dim", 1024))), dtype=np.float32)
        await self._check_budget("embed")
        model = str(self.cfg.models.embed)
        data = await self._post("/embeddings", {"model": model, "input": list(texts)})
        items = sorted(data.get("data") or [], key=lambda d: d.get("index", 0))
        if len(items) != len(texts):
            raise LLMError(f"embedding 數量不符：要 {len(texts)} 得 {len(items)}")
        arr = np.asarray([d["embedding"] for d in items], dtype=np.float32)
        norm = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.where(norm == 0, 1.0, norm)
        await self._log_usage(None, "embed", model, data.get("usage"))
        return arr.astype(np.float32)

    async def aclose(self) -> None:
        await self._client.aclose()
