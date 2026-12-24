"""連發訊息合併。

- 對方停止連發 window_s 秒後，把這段時間的訊息當成一批處理。
- 對方還顯示「正在輸入」（extend）：至少再等 typing_s 秒。Discord 約每 8～10 秒才送一次輸入提示，
  只等 window_s（3 秒）會在對方還在打字時就搶著回。
- 上限：一批最多 max_batch 則、從第一則算起最多等 max_wait_s 秒，到了就先送出這一批（後面的訊息另成一批）。
- 危機例外：新訊息命中危機關鍵字（state.crisis.crisis_keyword）就馬上送出這一批，不等對方打完。
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import random
import weakref

from companion.behavior.rhythm import bounded_lognormal

log = logging.getLogger(__name__)

# 預設值；runtime 啟動時依 config（behavior.debounce_typing_s / debounce_max_batch / debounce_max_wait_s）覆蓋
DEFAULTS = {"typing_s": 10.0, "max_batch": 20, "max_wait_s": 30.0}


# 跟著 config 走的 Debouncer（bot 啟動時建的那個）：/admin reload 重新套設定時一起更新
_LIVE: "weakref.WeakSet[Debouncer]" = weakref.WeakSet()


def configure_defaults(cfg) -> None:
    """從 config 的 behavior 區塊讀上限設定：之後新建的 Debouncer 會用，
    標了 follow_config 的現有 Debouncer 也立刻更新（含 debounce_s）。讀不到就維持預設。"""
    b = cfg.get("behavior") if cfg is not None else None
    if b is None:
        return
    for key, ck, typ in (("typing_s", "debounce_typing_s", float), ("max_batch", "debounce_max_batch", int),
                         ("max_wait_s", "debounce_max_wait_s", float), ("jitter", "debounce_jitter", float)):
        v = b.get(ck, None)
        if v is None:
            continue
        try:
            v = typ(v)
        except (TypeError, ValueError):
            continue
        if v > 0:
            DEFAULTS[key] = v
    window = None
    try:
        raw = b.get("debounce_s", None)
        window = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        window = None
    for d in list(_LIVE):
        d.reconfigure(window_s=window if window is not None and window > 0 else None)


def _is_crisis(msg) -> bool:
    try:
        from companion.state.crisis import crisis_keyword
        return crisis_keyword(getattr(msg, "content", "") or "")
    except Exception:
        log.debug("crisis keyword check failed", exc_info=True)
        return False


class Debouncer:
    def __init__(self, clock, window_s: float, *, typing_s: float | None = None, max_batch: int | None = None,
                 max_wait_s: float | None = None, follow_config: bool = False, rng=None):
        self.clock = clock
        self.window_s = window_s
        self.typing_s = float(DEFAULTS["typing_s"] if typing_s is None else typing_s)
        self.max_batch = int(DEFAULTS["max_batch"] if max_batch is None else max_batch)
        self.max_wait_s = float(DEFAULTS["max_wait_s"] if max_wait_s is None else max_wait_s)
        self._buf: dict[str, list] = {}
        self._cb: dict[str, object] = {}
        self._first: dict[str, float] = {}       # 這一批第一則進來的時間
        self._timers: dict[str, asyncio.Task] = {}
        self._tasks: set[asyncio.Task] = set()
        # 只有跟著 config 的（正式 bot 用的）才加抖動：固定 3 秒的等待會在延遲分佈留下硬下限
        self.jitter = float(DEFAULTS.get("jitter", 0.0)) if follow_config else 0.0
        self.rng = rng if rng is not None else random.Random()   # 測試可傳固定種子的 rng（同種子同結果）
        if follow_config:
            _LIVE.add(self)

    def reconfigure(self, *, window_s: float | None = None) -> None:
        """套用目前的 DEFAULTS（和新的 window_s）；已經在等的批次下次重設計時器時生效。"""
        if window_s is not None:
            self.window_s = float(window_s)
        self.typing_s = float(DEFAULTS["typing_s"])
        self.max_batch = int(DEFAULTS["max_batch"])
        self.max_wait_s = float(DEFAULTS["max_wait_s"])
        self.jitter = float(DEFAULTS.get("jitter", 0.0))

    def _now(self) -> float:
        now = getattr(self.clock, "now", None)
        return float(now()) if callable(now) else asyncio.get_running_loop().time()

    async def submit(self, key: str, msg, on_batch) -> None:
        if key not in self._buf:
            self._first[key] = self._now()
        self._buf.setdefault(key, []).append(msg)
        self._cb[key] = on_batch
        if self.max_batch > 0 and len(self._buf[key]) >= self.max_batch:
            self._flush(key)                     # 一批滿了：馬上送出
            return
        if _is_crisis(msg):
            self._flush(key)                     # 危機訊息：不等對方打完，馬上處理
            return
        self._restart(key, self.jittered_window())

    def jittered_window(self) -> float:
        """這一次要等幾秒：沒有抖動就是 window_s。

        有抖動時用對數常態（中位數 window_s、σ = jitter/2），超出範圍就重抽、不截斷：
        以前截在 window_s×[1-jitter, 1+jitter]，約 4.7% 精確落在上限（例如 4.200 秒），統計上是明顯的尖峰。
        重抽範圍放得很寬（下限 0.75×(1-jitter)、上限 2×(1+jitter) 倍），幾乎不會碰到，也就沒有硬牆。"""
        w = float(self.window_s)
        if self.jitter <= 0 or w <= 0:
            return w
        j = min(0.9, self.jitter)
        return bounded_lognormal(self.rng, w, j / 2, w * (1.0 - j) * 0.75, w * (1.0 + j) * 2.0, tries=50)

    def extend(self, key: str) -> None:
        """使用者正在輸入：至少再等 typing_s 秒（沒有待處理批次時不做事）。"""
        if key in self._buf:
            self._restart(key, max(self.window_s, self.typing_s))

    def pending(self, key: str) -> bool:
        return key in self._buf

    def cancel(self, key: str) -> None:
        t = self._timers.pop(key, None)
        if t:
            t.cancel()
        self._buf.pop(key, None)
        self._cb.pop(key, None)
        self._first.pop(key, None)

    def _restart(self, key: str, seconds: float) -> None:
        old = self._timers.get(key)
        if old and not old.done():
            old.cancel()
        if self.max_wait_s > 0:                  # 最長等待：從第一則算起不超過 max_wait_s
            left = self._first.get(key, self._now()) + self.max_wait_s - self._now()
            seconds = max(0.0, min(seconds, left))
        self._timers[key] = asyncio.get_running_loop().create_task(self._wait(key, seconds))

    async def _wait(self, key: str, seconds: float) -> None:
        await self.clock.sleep(seconds)
        self._timers.pop(key, None)
        self._flush(key)

    def _flush(self, key: str) -> None:
        t = self._timers.pop(key, None)
        if t and not t.done() and t is not asyncio.current_task():
            t.cancel()
        batch = self._buf.pop(key, [])
        cb = self._cb.pop(key, None)
        self._first.pop(key, None)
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
