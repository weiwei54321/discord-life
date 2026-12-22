"""連發訊息合併。"""
from __future__ import annotations

import asyncio
import inspect


class Debouncer:
    def __init__(self, clock, window_s: float):
        self.clock = clock
        self.window_s = window_s
        self._buf: dict[str, list] = {}
        self._cb: dict[str, object] = {}
        self._timers: dict[str, asyncio.Task] = {}
        self._tasks: set[asyncio.Task] = set()

    async def submit(self, key: str, msg, on_batch) -> None:
        self._buf.setdefault(key, []).append(msg)
        self._cb[key] = on_batch
        self._restart(key)

    def extend(self, key: str) -> None:
        """使用者正在輸入：重置計時（沒有待處理批次時不做事）。"""
        if key in self._buf:
            self._restart(key)

    def pending(self, key: str) -> bool:
        return key in self._buf

    def cancel(self, key: str) -> None:
        t = self._timers.pop(key, None)
        if t:
            t.cancel()
        self._buf.pop(key, None)
        self._cb.pop(key, None)

    def _restart(self, key: str) -> None:
        old = self._timers.get(key)
        if old and not old.done():
            old.cancel()
        self._timers[key] = asyncio.get_running_loop().create_task(self._wait(key))

    async def _wait(self, key: str) -> None:
        await self.clock.sleep(self.window_s)
        batch = self._buf.pop(key, [])
        cb = self._cb.pop(key, None)
        self._timers.pop(key, None)
        if not batch or cb is None:
            return
        task = asyncio.get_running_loop().create_task(self._run(cb, batch))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @staticmethod
    async def _run(cb, batch) -> None:
        res = cb(batch)
        if inspect.isawaitable(res):
            await res
