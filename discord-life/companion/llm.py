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


class LLMHTTPError(LLMError):
    """非重試類的 HTTP 錯誤（4xx）；帶狀態碼，讓呼叫端判斷要不要換備援模型。"""

    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


# 主回覆用途：預算用完時不擋，改成省錢模式（短回覆／便宜模型），避免所有角色一起沉默。
# pipeline 的主回覆用 "chat"，看圖用 "reply_vision"。
_DM_SESSION = re.compile(r"(?:^|:)dm:(\d+)$")


def _is_reply(purpose: str) -> bool:
    return purpose == "chat" or purpose.startswith("reply")


def _model_missing(e: Exception) -> bool:
    """4xx 且看起來是「模型不存在／不可用」（404，或 400 的錯誤訊息提到 model）。"""
    st = getattr(e, "status", None)
    if st == 404:
        return True
    return st == 400 and "model" in str(e).lower()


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

    def _bget(self, key: str, default):
        try:
            v = self.cfg.budget.get(key, default)
        except Exception:
            return default
        return default if v is None else v

    def _today_str(self) -> str:
        return datetime.fromtimestamp(self.clock.now(), self._tz()).strftime("%Y-%m-%d")

    @staticmethod
    def _user_of(session_id, user_id=None) -> int | None:
        """這次呼叫算在誰頭上：明確給的 user_id 優先（群組裡由 pipeline 傳觸發這輪的人），
        否則從私訊的 session_id（<角色>:dm:<uid>）推。群組又沒給 user_id 時才無法歸給單一人。"""
        if user_id is not None:
            try:
                return int(user_id)
            except (TypeError, ValueError):
                return None
        m = _DM_SESSION.search(str(session_id or ""))
        return int(m.group(1)) if m else None

    async def user_today_cost(self, user_id: int) -> float:
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?",
                                         (f"spend_user:{int(user_id)}:{self._today_str()}",))
            return float(row["value"]) if row else 0.0
        except Exception:
            return 0.0

    async def _add_user_cost(self, user_id: int | None, cost: float) -> None:
        if user_id is None or cost <= 0:
            return
        day = self._today_str()
        key = f"spend_user:{int(user_id)}:{day}"
        try:
            await self.db.execute(
                "INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET "
                "value=CAST(CAST(value AS REAL)+CAST(excluded.value AS REAL) AS TEXT)", (key, repr(float(cost))))
            prefix = f"spend_user:{int(user_id)}:"     # 只留今天那筆
            await self.db.execute("DELETE FROM kv WHERE substr(key,1,?)=? AND key<>?", (len(prefix), prefix, key))
        except Exception:
            log.debug("per-user spend write failed", exc_info=True)

    async def budget_mode(self, purpose: str, *, session_id=None, user_id=None, critical: bool = False) -> str:
        """回 "ok" 或 "degrade"（主回覆的省錢模式）；不能呼叫就丟 BudgetExceeded。

        - critical（危機輪的主回覆：distress ≥ 0.7 或危機關鍵字命中）：一律 "ok"，不降級、不受硬上限，
          照樣計入花費。危機中的人不能因為預算收到 60 token 的半句話，或完全收不到回覆
        - embed：一律放行（檢索記憶要用，很便宜），但照樣計入花費
        - 每日花費 ≥ daily × hard_ratio：全部擋（保護錢包的最後一道）
        - 主回覆（chat / reply*）：超過每日預算或該使用者的每日上限 → degrade，不沉默
        - proactive / chime：超過軟上限就擋
        - 其他背景呼叫：超過每日預算（或該使用者的上限）就擋
        """
        if critical or purpose.startswith("embed"):
            return "ok"
        daily = float(self._bget("daily_budget_usd", 0.5))
        soft = float(self._bget("soft_ratio", 0.8))
        hard = max(1.0, float(self._bget("hard_ratio", 2.0)))
        cost = await self.today_cost()
        if cost >= daily * hard:
            raise BudgetExceeded(f"{purpose}: 今日花費 {cost:.4f} 已達硬上限 {daily * hard:.4f}")
        over = cost >= daily
        uid = self._user_of(session_id, user_id)
        per_user = float(self._bget("per_user_daily_usd", 0) or 0)
        user_over = False
        if uid is not None and per_user > 0:
            ucost = await self.user_today_cost(uid)
            user_over = ucost >= per_user
        if _is_reply(purpose):
            return "degrade" if (over or user_over) else "ok"
        if purpose.startswith(("proactive", "chime")) and cost >= soft * daily:
            raise BudgetExceeded(f"{purpose}: 今日花費 {cost:.4f} 已達軟上限 {soft * daily:.4f}")
        if over:
            raise BudgetExceeded(f"{purpose}: 今日花費 {cost:.4f} 已達每日預算 {daily:.4f}")
        if user_over:
            raise BudgetExceeded(f"{purpose}: 使用者 {uid} 今日花費已達個人上限 {per_user:.4f}")
        return "ok"

    async def _check_budget(self, purpose: str, *, session_id=None, user_id=None, critical: bool = False) -> str:
        return await self.budget_mode(purpose, session_id=session_id, user_id=user_id, critical=critical)

    def _estimate_cost(self, tokens: int, *, embed: bool = False) -> float:
        key = "est_embed_cost_per_1k_tokens" if embed else "est_cost_per_1k_tokens"
        price = float(self._bget(key, 0.00002 if embed else 0.0005) or 0)
        return max(0, tokens) / 1000.0 * price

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
                    raise LLMHTTPError(r.status_code, f"HTTP {r.status_code}: {r.text[:300]}")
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

    async def _log_usage(self, character_id, purpose, model, usage: dict | None, *, est_chars: int = 0,
                         user_id: int | None = None) -> tuple[int, int, float]:
        """寫 usage_log。OpenRouter 沒回 cost 時用 token 數 × 估計單價；連 token 數都沒有就用字數粗估
        （中文約 1 字 1 token，保守抓 est_chars // 2）。明確回 cost=0（免費模型）就照 0 算。"""
        u = usage if isinstance(usage, dict) else {}
        try:
            pt = int(u.get("prompt_tokens") or 0)
            ct = int(u.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            pt = ct = 0
        raw = u.get("cost")
        try:
            cost = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            cost = None
        if cost is None:
            tokens = (pt + ct) or (u.get("total_tokens") or 0) or (est_chars // 2)
            try:
                tokens = int(tokens)
            except (TypeError, ValueError):
                tokens = est_chars // 2
            cost = self._estimate_cost(tokens, embed=purpose.startswith("embed"))
        await self._add_user_cost(user_id, cost)
        await self.db.execute(
            "INSERT INTO usage_log(ts,character_id,purpose,model,prompt_tokens,completion_tokens,cost) "
            "VALUES(?,?,?,?,?,?,?)", (self.clock.now(), character_id, purpose, model, pt, ct, cost))
        return pt, ct, cost

    # ---- public ----
    async def _chat(self, messages, *, purpose, character_id=None, params=None, tools=None,
                    reasoning=None, session_id=None, response_format=None, model=None,
                    user_id=None, critical: bool = False, _retried: bool = False,
                    _fallback: bool = False) -> ChatResult:
        mode = await self._check_budget(purpose, session_id=session_id, user_id=user_id, critical=critical)
        chat_model = str(self.cfg.models.chat)
        model = str(model or chat_model)
        if mode == "degrade":
            # 省錢模式：短回覆、不用工具、不思考；有設便宜模型就換（只換主聊天模型，看圖等專用模型不動）
            cheap = str(self._bget("over_budget_model", "") or "")
            if cheap and model == chat_model:
                model = cheap
            cap = int(self._bget("over_budget_max_tokens", 60) or 60)
            params = dict(params or {})
            params["max_tokens"] = min(int(params.get("max_tokens") or cap), cap)
            tools = None
            if reasoning is not None:
                reasoning = {"enabled": False}
            log.info("%s：預算已用完（或對方達個人上限），改用省錢模式（%s，max_tokens=%d）", purpose, model, cap)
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
        try:
            data = await self._post("/chat/completions", payload)
        except LLMHTTPError as e:
            fb = str(self.cfg.models.get("chat_fallback", "") or "")
            if fb and not _fallback and model != fb and _model_missing(e):
                log.warning("模型 %s 回 %s，改用備援模型 %s：%s", model, e.status, fb, str(e)[:200])
                return await self._chat(messages, purpose=purpose, character_id=character_id, params=params,
                                        tools=tools, reasoning=reasoning, session_id=session_id,
                                        response_format=response_format, model=fb, user_id=user_id,
                                        critical=critical, _retried=_retried, _fallback=True)
            raise
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"回應沒有 choices：{str(data)[:200]}")
        ch = choices[0]
        msg = ch.get("message") or {}
        try:
            est_chars = len(json.dumps(messages, ensure_ascii=False)) + len(str(msg.get("content") or ""))
        except (TypeError, ValueError):
            est_chars = 0
        pt, ct, cost = await self._log_usage(character_id, purpose, data.get("model", model), data.get("usage"),
                                             est_chars=est_chars, user_id=self._user_of(session_id, user_id))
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
                                    response_format=response_format, model=model, user_id=user_id,
                                    critical=critical, _retried=True, _fallback=_fallback)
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
                   reasoning=None, session_id=None, model=None, user_id=None,
                   critical: bool = False) -> ChatResult:
        """user_id：這次呼叫算在誰的個人額度（群組裡是觸發這輪的人；私訊可從 session_id 推）。
        critical=True：危機輪的主回覆，略過省錢降級與硬上限（見 budget_mode）。"""
        return await self._chat(messages, purpose=purpose, character_id=character_id, params=params,
                                tools=tools, reasoning=reasoning, session_id=session_id, model=model,
                                user_id=user_id, critical=critical)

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
        await self._log_usage(None, "embed", model, data.get("usage"),
                              est_chars=sum(len(str(t)) for t in texts) * 2)
        return arr.astype(np.float32)

    async def aclose(self) -> None:
        await self._client.aclose()
