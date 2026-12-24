from __future__ import annotations

import sys
from pathlib import Path

import pytest
import pytest_asyncio

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from companion.config import load_config  # noqa: E402
from companion.db import DB  # noqa: E402


class FakeClock:
    """可手動撥動的時鐘（不依賴真實時間）。"""

    def __init__(self, t: float = 1_750_000_000.0):
        self.t = t
        self.speed = 1.0

    def now(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s

    async def sleep(self, seconds: float) -> None:
        self.t += seconds

    def local(self, tz: str):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(self.t, ZoneInfo(tz))


@pytest.fixture(autouse=True)
def _reset_comfort_memory():
    """後處理的安慰詞紀錄是模組層級的；每個測試前清掉，避免測試之間互相影響。"""
    from companion.behavior.postprocess import reset_comfort_memory
    reset_comfort_memory()
    yield


@pytest.fixture
def cfg():
    return load_config(str(ROOT / "config.yaml"))


@pytest.fixture
def clock():
    return FakeClock()


@pytest_asyncio.fixture
async def db(tmp_path):
    d = await DB.open(str(tmp_path / "t.db"))
    yield d
    await d.close()


class FakeLLM:
    """假 LLM：依序吐出預先設定的文字；記錄呼叫。"""

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    async def chat(self, messages, **kw):
        from companion.types import ChatResult
        self.calls.append((messages, kw))
        return ChatResult(text=self.replies.pop(0) if self.replies else "嗯")

    async def chat_json(self, messages, schema, **kw):
        self.calls.append((messages, kw))
        return self.replies.pop(0) if self.replies else {}

    async def embed(self, texts):
        import numpy as np
        return np.ones((len(texts), 4), dtype="float32") / 2

    async def today_cost(self):
        return 0.0

    async def aclose(self):
        pass


@pytest.fixture
def fake_llm():
    return FakeLLM()
