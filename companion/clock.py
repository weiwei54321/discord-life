from __future__ import annotations

import asyncio
import time
from datetime import datetime
from zoneinfo import ZoneInfo


class Clock:
    """可加速的時鐘。speed>1 時，虛擬時間流逝較快。"""

    def __init__(self, speed: float = 1.0):
        self.speed = float(speed) if speed else 1.0
        self._real0 = time.time()
        self._virt0 = self._real0

    def now(self) -> float:
        return self._virt0 + (time.time() - self._real0) * self.speed

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds) / self.speed)

    def local(self, tz: str) -> datetime:
        return datetime.fromtimestamp(self.now(), ZoneInfo(tz))
