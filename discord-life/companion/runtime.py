"""Runtime：建立 AppContext、跑 Discord、--check、--reembed。"""
from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import random
from pathlib import Path
import signal
from typing import Any, Callable, Optional

from companion.types import AppContext, Obj

log = logging.getLogger("companion.runtime")

STATE_TICK_S = 300
SCHEDULED_POLL_S = 30
REMINDER_POLL_S = 5


# ---------- 純函式 ----------

def _deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def partition_due_actions(actions: list[dict], now: float, max_age_hours: float) -> tuple[list[dict], list[dict]]:
    """把到期的 pending 動作分成（要執行, 已過期）。過期 = 逾時超過 max_age_hours。"""
    run, expired = [], []
    for a in sorted(actions, key=lambda x: x["due_at"]):
        if a.get("status", "pending") != "pending" or a["due_at"] > now:
            continue
        if now - a["due_at"] > max_age_hours * 3600:
            expired.append(a)
        else:
            run.append(a)
    return run, expired


def strip_model_variant(model_id: str) -> str:
    for suf in (":floor", ":nitro"):
        if model_id.endswith(suf):
            return model_id[: -len(suf)]
    return model_id


def parse_model_ids(payload: Any) -> set[str]:
    items = payload.get("data", []) if isinstance(payload, dict) else payload
    ids = set()
    for it in items or []:
        if isinstance(it, dict):
            for k in ("id", "canonical_slug"):
                if it.get(k):
                    ids.add(str(it[k]).lower())
    return ids


def model_exists(model_id: str, ids: set[str]) -> bool:
    return strip_model_variant(model_id).lower() in ids


def should_run_nightly(prev_activity: Optional[str], cur_activity: str) -> bool:
    return prev_activity is not None and prev_activity != "sleep" and cur_activity == "sleep"


def nightly_date(now: float, tz: str) -> str:
    """「這一晚」的日期：以當地時間往前推 12 小時的日期為準（23:00 入睡與隔天 02:00 入睡算同一晚，睡到早上也還是同一晚）。"""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = ZoneInfo("Asia/Taipei")
    return (datetime.fromtimestamp(now, zone) - timedelta(hours=12)).date().isoformat()


def should_catch_up_nightly(prev_activity: Optional[str], cur_activity: str,
                            last_done: Optional[str], tonight: str) -> bool:
    """重啟時（prev 是 None）角色已經在睡：當晚還沒做過夜間整理就補做。"""
    return prev_activity is None and cur_activity == "sleep" and last_done != tonight


# 背景 task 要保留參考，不然可能被 GC 收掉；例外也要記下來，不能默默吞掉
_BG_TASKS: set[asyncio.Task] = set()


def spawn_bg(coro, *, name: str | None = None) -> asyncio.Task:
    t = asyncio.create_task(coro, name=name)
    _BG_TASKS.add(t)

    def _done(task: asyncio.Task) -> None:
        _BG_TASKS.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.error("背景工作 %s 失敗", task.get_name(), exc_info=exc)
    t.add_done_callback(_done)
    return t


def next_backoff(attempt: int, cap: float = 300.0) -> float:
    return min(cap, 2.0 ** min(attempt, 10))


# ---------- build ----------

async def build_context(overrides: dict | None = None, *, seed: int | None = None,
                        clock_speed: float = 1.0) -> AppContext:
    from companion import config as config_mod
    from companion.access import Access
    from companion.clock import Clock
    from companion.db import DB
    from companion.llm import LLM
    from companion.memory import MemorySystem
    from companion.pipeline import Pipeline
    from companion.state.engine import StateEngine
    from companion.state.relationship import RelationshipStore
    from companion.state.schedule import Scheduler

    config_mod.load_dotenv(".")
    cfg = config_mod.load_config()
    if overrides:
        _deep_merge(cfg.raw(), overrides)
    chars = config_mod.load_characters(cfg)
    for key in ("db", "sandbox", "logs"):
        p = cfg.paths.get(key)
        if p:
            d = os.path.dirname(p) if key == "db" else p
            if d:
                os.makedirs(d, exist_ok=True)
    db = await DB.open(cfg.paths.db)
    clock = Clock(clock_speed)
    rng = random.Random(seed)
    llm = LLM(cfg, db, clock)
    owner_id = int(cfg.raw().get("owner_id", 0) or 0)
    access = Access(cfg, db, owner_id, clock=clock)
    await access.load()
    life = cfg.raw().get("life") or {}
    sched = Scheduler(db, clock, rng_factory=lambda s: random.Random(s),
                      events_path=str(Path(cfg.paths.characters) / "_events.yaml"),
                      max_events_per_day=int(life.get("max_events_per_day", 4)),
                      event_rate=float(life.get("event_rate", 1.0)),
                      crossover_rate=float(life.get("crossover_rate", 1.0)))
    _ = sched.library, sched.crossover_library     # 先讀進來，/dev event 的選單才不會第一次就太慢
    state = StateEngine(db, clock, rng, sched)
    rel = RelationshipStore(db, clock)
    mem = MemorySystem(db, llm, clock, rng, cfg)
    await mem.start()
    ctx = AppContext(cfg=cfg, db=db, llm=llm, clock=clock, rng=rng, access=access, state=state,
                     rel=rel, sched=sched, mem=mem, characters=chars)
    ctx.paused = False
    ctx.seed = seed       # --seed：給需要獨立 rng（不動 ctx.rng 序列）的地方衍生種子用
    from companion.state.weather import Weather
    ctx.weather = sched.weather = Weather.from_config(cfg, clock)   # weather.enabled: false → None（照月份估）
    if ctx.weather is not None:
        from companion.state.weather import WeatherPool
        ctx.weather_pool = WeatherPool(clock, refresh_min=ctx.weather.refresh_s / 60)
    from companion.state.news import News
    ctx.news = News.from_config(cfg, clock)
    vcfg = cfg.get("vision")
    if vcfg is not None and vcfg.get("enabled", True):
        from companion.vision import Vision
        ctx.vision = Vision(cfg, llm, db, clock)
    mcfg = cfg.get("media")
    if mcfg is not None and mcfg.get("enabled", True):
        from companion.media import MediaService
        ctx.media = MediaService(cfg, db, llm, clock, rng, vision=ctx.vision, access=access)
    bcfg = cfg.get("behavior")

    def _flag(key: str) -> bool:
        return bool(bcfg.get(key, True)) if bcfg is not None else True

    if _flag("arcs_enabled"):          # 多日生活劇情弧（behavior.arcs_enabled: false 可關）
        from companion.state.arcs import ArcManager
        ctx.arcs = sched.arcs = ArcManager(db, clock, lambda s: random.Random(s))
    if _flag("special_days_enabled"):  # 生日/紀念日/節日問候
        from companion.state.calendar import SpecialDays
        ctx.special_days = SpecialDays(db, clock, cfg)
    if _flag("quarrel_enabled"):       # 吵架張力與和好
        from companion.state.quarrel import TensionEngine
        ctx.tension = TensionEngine(db, clock, cfg)
    configure_behavior(cfg)
    ctx.pipeline = Pipeline(ctx)
    return ctx


def configure_behavior(cfg) -> None:
    """把 config 裡跟節奏/擬人特效有關、但呼叫端拿不到 cfg 的設定套到模組：
    behavior.typo_enabled（刻意打錯字，預設關）、debounce 的打字延長與上限。"""
    from companion.behavior import debounce as debounce_mod
    from companion.behavior.typing import set_typo_enabled
    bcfg = cfg.get("behavior") if cfg is not None else None
    set_typo_enabled(bool(bcfg.get("typo_enabled", False)) if bcfg is not None else False)
    debounce_mod.configure_defaults(cfg)


async def shutdown_context(ctx: AppContext) -> None:
    if getattr(ctx, "media", None) is not None:
        try:
            await ctx.media.aclose()
        except Exception:
            log.exception("media.aclose failed")
    if getattr(ctx, "vision", None) is not None:
        try:
            await ctx.vision.aclose()
        except Exception:
            log.exception("vision.aclose failed")
    for name, fn in (("mem.stop", ctx.mem.stop), ("llm.aclose", ctx.llm.aclose), ("db.close", ctx.db.close)):
        try:
            await fn()
        except Exception:
            log.exception("%s failed", name)


async def reembed(ctx: AppContext) -> None:
    n = await ctx.mem.reembed_all()
    print(f"重新計算了 {n} 筆向量。")


# ---------- 共用的背景工作 ----------

async def state_tick_loop(ctx: AppContext, interval_s: float = STATE_TICK_S) -> None:
    while True:
        await ctx.clock.sleep(interval_s)
        for char in list(ctx.characters.values()):
            try:
                await ctx.state.tick(char)
            except Exception:
                log.exception("state tick failed (%s)", char.id)
            from companion.state import lifepath     # 人生進程：讀進度給提示詞、到期（約 2–4 週）推一小步；內部吞錯
            await lifepath.tick(ctx, char)


async def process_due_actions(ctx: AppContext,
                              sender_for: Callable[[Obj, dict], Optional[Any]],
                              inflight: set | None = None) -> int:
    """處理一輪 scheduled_actions。sender_for(char, action) 回 None 代表該角色目前無法送（保留 pending）。"""
    if getattr(ctx, "paused", False):   # /admin pause：到期的動作（含 late_reply）維持 pending，解除暫停後再處理
        return 0
    now = ctx.clock.now()
    rows = await ctx.db.fetchall(
        "SELECT * FROM scheduled_actions WHERE status='pending' AND due_at<=? AND kind<>'reminder' ORDER BY due_at",
        (now,))      # 提醒走自己的 reminder_loop：晚回要花上幾十秒慢慢打字，不能讓提醒排在後面等
    inflight = inflight if inflight is not None else set()
    run, expired = partition_due_actions(rows, now, float(ctx.cfg.behavior.catchup_max_hours))
    for a in expired:
        await ctx.db.execute("UPDATE scheduled_actions SET status='expired' WHERE id=?", (a["id"],))
    done = 0
    for a in run:
        if a["id"] in inflight:
            continue
        char = ctx.characters.get(a["character_id"])
        if char is None:
            await ctx.db.execute("UPDATE scheduled_actions SET status='expired' WHERE id=?", (a["id"],))
            continue
        sender = sender_for(char, a)
        if sender is None:
            continue
        inflight.add(a["id"])
        try:
            res = await ctx.pipeline.run_scheduled(char, a, sender)
            if res is None:
                # 舊介面（不回報結果）：照舊標 done；run_scheduled 可能已標成 expired/failed，不要覆蓋
                await ctx.db.execute(
                    "UPDATE scheduled_actions SET status='done' WHERE id=? AND status IN ('pending','running')",
                    (a["id"],))
            # 有回報結果的 run_scheduled 自己管狀態：busy（個人鎖被占著）/requeued（被打斷）留 pending 下一輪再來，
            # taken（別人先搶走）不能動別人的列
            if res in (None, "done", "failed"):
                done += 1
        except Exception:
            log.exception("scheduled action %s failed", a["id"])
            await ctx.db.execute("UPDATE scheduled_actions SET status='failed' WHERE id=?", (a["id"],))
        finally:
            inflight.discard(a["id"])
    return done


async def scheduled_poll_loop(ctx: AppContext, sender_for, interval_s: float = SCHEDULED_POLL_S) -> None:
    inflight: set = set()
    while True:
        try:
            await process_due_actions(ctx, sender_for, inflight)
        except Exception:
            log.exception("scheduled poll failed")
        await ctx.clock.sleep(interval_s)


async def launch_due_reminders(ctx: AppContext, sender_for, inflight: dict[int, asyncio.Task],
                               limit: asyncio.Semaphore) -> int:
    """把快到時間的提醒各自開一個工作送出（彼此不互等）。回傳這輪新開了幾個。"""
    if getattr(ctx, "paused", False):       # 暫停期間不送；恢復後補送，會說抱歉晚了
        return 0
    from companion.behavior.reminding import LEAD_S
    from companion.reminders import ReminderBook
    started = 0
    for r in await ReminderBook(ctx.db, ctx.clock).due(ctx.clock.now() + LEAD_S):
        if r["id"] in inflight:
            continue
        char = ctx.characters.get(r["character_id"])
        if char is None:                    # 角色檔被拿掉了：留著，放回來時再處理
            continue
        # 頻道送不出去（被刪、沒權限）試過兩次後，改用私訊叫他
        to_dm = (r["guild_id"] is not None and int(r["p"].get("attempts") or 0) >= 2
                 and ctx.access.user_allowed(int(r["user_id"])))
        sender = sender_for(char, {**r, "channel_id": None} if to_dm else r)
        if sender is None:                  # 這個角色還沒連上 Discord：等它
            continue

        async def run(char=char, r=r, sender=sender, to_dm=to_dm):
            try:
                async with limit:
                    await ctx.pipeline.deliver_reminder(char, r, sender, to_dm=to_dm)
            except Exception:
                log.exception("reminder %s failed", r["id"])
                try:
                    await ctx.pipeline._reminder_retry(char, r, "error")
                except Exception:             # 連資料庫都寫不進去：隔一分鐘再試，不要每 5 秒重來一次
                    log.exception("reminder %s could not be rescheduled", r["id"])
                    await ctx.clock.sleep(60)
            finally:
                inflight.pop(r["id"], None)
        inflight[r["id"]] = asyncio.create_task(run(), name=f"reminder:{r['id']}")
        started += 1
    return started


async def reminder_loop(ctx: AppContext, sender_for, interval_s: float = REMINDER_POLL_S) -> None:
    inflight: dict[int, asyncio.Task] = {}
    limit = asyncio.Semaphore(10)
    try:
        while True:
            try:
                await launch_due_reminders(ctx, sender_for, inflight, limit)
            except Exception:
                log.exception("reminder poll failed")
            await ctx.clock.sleep(interval_s)
    finally:                                # 關機：還沒送出的留在資料庫裡，下次啟動再送
        for t in list(inflight.values()):
            t.cancel()
        await asyncio.gather(*list(inflight.values()), return_exceptions=True)


def _char_tz(ctx: AppContext, char: Obj) -> str:
    try:
        return ctx.pipeline._tz(char)
    except Exception:
        return "Asia/Taipei"


async def _nightly_last_done(ctx: AppContext, char: Obj) -> Optional[str]:
    try:
        row = await ctx.db.fetchone("SELECT value FROM kv WHERE key=?", (f"nightly_done:{char.id}",))
    except Exception:
        log.exception("read nightly_done failed (%s)", char.id)
        return None
    return row["value"] if row else None


async def run_nightly_for(ctx: AppContext, char: Obj) -> None:
    for rel in await ctx.rel.users_with_dm(char.id):
        try:
            await ctx.mem.run_nightly(char, rel.user_id)
        except Exception:
            log.exception("nightly failed (%s,%s)", char.id, rel.user_id)
    # 記下這一晚做完了（重啟補做時用）
    try:
        await ctx.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                             (f"nightly_done:{char.id}", nightly_date(ctx.clock.now(), _char_tz(ctx, char))))
    except Exception:
        log.exception("write nightly_done failed (%s)", char.id)


# ---------- Discord ----------

class BotSlot:
    def __init__(self, char: Obj, token: str):
        self.char = char
        self.token = token
        self.bot = None   # 目前存活的 CharacterBot

    def ready(self) -> bool:
        b = self.bot
        return b is not None and b.is_ready() and not b.is_closed()


async def _supervise(ctx: AppContext, slot: BotSlot) -> None:
    from companion.bot import CharacterBot
    attempt = 0
    while True:
        bot = CharacterBot(ctx, ctx.characters.get(slot.char.id, slot.char))
        slot.bot = bot
        started = ctx.clock.now()
        try:
            await bot.start(slot.token)
            log.warning("bot %s stopped without error", slot.char.id)
        except asyncio.CancelledError:
            await bot.close()
            raise
        except Exception:
            log.exception("bot %s crashed", slot.char.id)
        finally:
            slot.bot = None
            try:
                await bot.close()
            except Exception:
                pass
        if ctx.clock.now() - started > 120:
            attempt = 0
        delay = next_backoff(attempt)
        attempt += 1
        log.info("restart %s in %.0fs", slot.char.id, delay)
        await asyncio.sleep(delay)


def jittered_tick_sleeps(interval: float, rng, margin: float = 10.0):
    """主動訊息檢查的間隔：每個 interval 長的時段裡各檢查一次，但時刻在時段內隨機（0～interval-margin 秒）。
    平均仍是每 interval 一次（hazard 機率照舊用 proactive_tick_min 算），送出時刻卻不會對齊固定的 5 分鐘格點。"""
    span = max(0.0, interval - margin)
    prev = 0.0
    while True:
        off = rng.uniform(0.0, span)
        yield max(1.0, interval - prev + off)
        prev = off


def tick_rng(seed, cid) -> random.Random:
    """主動檢查時刻用的獨立 rng（不動 ctx.rng 的亂數序列）：有 --seed 時由 seed 與角色 id 衍生，可重現；
    沒給 seed 才用系統亂數。"""
    if seed is None:
        return random.Random()
    return random.Random(f"tick:{seed}:{cid}")


async def _proactive_loop(ctx: AppContext, slot: BotSlot) -> None:
    interval = float(ctx.cfg.behavior.proactive_tick_min) * 60
    sleeps = jittered_tick_sleeps(interval, tick_rng(getattr(ctx, "seed", None), slot.char.id))
    while True:
        await ctx.clock.sleep(next(sleeps))
        if not slot.ready() or getattr(ctx, "paused", False):
            continue
        bot = slot.bot
        try:
            await ctx.pipeline.tick_proactive(ctx.characters.get(slot.char.id, slot.char), bot.make_dm_sender)
        except Exception:
            log.exception("proactive tick failed (%s)", slot.char.id)


PRESENCE_TICK = (45.0, 80.0)   # 狀態刷新間隔（秒）：每次隨機，狀態變化不會總落在同一個「秒」


def presence_tick_sleeps(rng, lo: float = PRESENCE_TICK[0], hi: float = PRESENCE_TICK[1]):
    """無限產生刷新間隔：固定 60 秒會讓上線/離線的變化每次都落在同一秒，間隔帶隨機就分散開。"""
    while True:
        yield rng.uniform(lo, hi)


async def _activity_loop(ctx: AppContext, slot: BotSlot, interval_s: float | None = None) -> None:
    prev: Optional[str] = None
    seed = getattr(ctx, "seed", None)
    sleeps = presence_tick_sleeps(random.Random(f"presence:{seed}:{slot.char.id}") if seed is not None
                                  else random.Random())
    while True:
        try:
            char = ctx.characters.get(slot.char.id, slot.char)
            act = await ctx.sched.current_activity(char)
            if slot.ready():
                await slot.bot.apply_presence_now()
            if should_run_nightly(prev, act.name):
                spawn_bg(run_nightly_for(ctx, char), name=f"nightly:{char.id}")
            elif prev is None and act.name == "sleep":
                tonight = nightly_date(ctx.clock.now(), _char_tz(ctx, char))
                if should_catch_up_nightly(prev, act.name, await _nightly_last_done(ctx, char), tonight):
                    log.info("重啟時 %s 正在睡、當晚還沒做夜間整理：補做", char.id)
                    spawn_bg(run_nightly_for(ctx, char), name=f"nightly:{char.id}")
            prev = act.name
        except Exception:
            log.exception("activity loop failed (%s)", slot.char.id)
        await ctx.clock.sleep(interval_s if interval_s is not None else next(sleeps))


def _action_in_guild(action: dict) -> bool:
    import json
    try:
        return json.loads(action.get("payload_json") or "{}").get("guild_id") is not None
    except Exception:
        return False


def _make_sender_for(slots: dict[str, BotSlot], ctx: AppContext):
    from companion.bot import DiscordSender

    def sender_for(char: Obj, action: dict):
        slot = slots.get(char.id)
        if slot is None or not slot.ready():
            return None
        make = getattr(slot.bot, "make_scheduled_sender", None)
        if action.get("kind") in ("late_reply", "wake_reply") and make is not None and action.get("channel_id"):
            # 晚回、睡醒再回跟即時回覆一樣：帶打斷 key 與頻道發言權，執行時拿這個人的個人鎖
            return make(action.get("channel_id"), action.get("user_id"), in_guild=_action_in_guild(action))
        return DiscordSender(slot.bot, channel_id=action.get("channel_id") or None,
                             user_id=action.get("user_id"), clock=ctx.clock)
    return sender_for


# ---------- 單實例鎖 ----------

class InstanceLockError(RuntimeError):
    """同一個資料庫已經有另一個程序在跑。"""


def acquire_instance_lock(db_path: str):
    """在資料庫所在目錄鎖一個檔案（<db 檔名>.lock），確保同一份資料庫只有一個程序在跑
    （兩個程序同時跑會各回一次，使用者收到重複回覆）。回傳要一直留著的檔案物件；
    已經被別的程序鎖住就丟 InstanceLockError。POSIX 用 fcntl.flock，Windows 用 msvcrt.locking；
    兩者都沒有就只記警告、不鎖（優雅降級）。程序結束時作業系統會自動解鎖。"""
    d = os.path.dirname(os.path.abspath(db_path)) or "."
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, os.path.basename(db_path) + ".lock")
    f = open(path, "a+")
    try:
        try:
            import fcntl
        except ImportError:
            fcntl = None
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                raise InstanceLockError(f"另一個程序正在使用 {db_path}（鎖檔 {path}）") from e
        else:
            try:
                import msvcrt
            except ImportError:
                log.warning("這個平台不支援檔案鎖：無法防止同時啟動兩個程序（%s）", path)
                return f
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                raise InstanceLockError(f"另一個程序正在使用 {db_path}（鎖檔 {path}）") from e
        try:            # 記下 pid 方便查是誰在跑（內容不影響鎖）
            f.seek(0)
            f.truncate()
            f.write(str(os.getpid()))
            f.flush()
        except OSError:
            pass
        return f
    except BaseException:
        f.close()
        raise


def config_db_path(overrides: dict | None = None) -> str:
    """只讀 config（不開資料庫、不跑 migration）拿資料庫路徑：Discord 模式要在 build_context 之前先拿單實例鎖。"""
    from companion import config as config_mod
    config_mod.load_dotenv(".")
    cfg = config_mod.load_config()
    if overrides:
        _deep_merge(cfg.raw(), overrides)
    return str(cfg.paths.db)


def acquire_discord_lock(overrides: dict | None = None):
    """Discord 模式啟動時第一件事：拿單實例鎖。第二個程序在這裡就退出，不會先開資料庫、跑 migration。
    --check、--chat 等模式不用鎖。"""
    return acquire_instance_lock(config_db_path(overrides))


def release_instance_lock(f) -> None:
    if f is None:
        return
    try:
        f.close()       # 關檔就解鎖（flock／msvcrt 都是）
    except Exception:
        log.debug("release instance lock failed", exc_info=True)


async def run_discord(ctx: AppContext, *, instance_lock=None) -> None:
    """instance_lock：app.py 在 build_context 之前就拿到的單實例鎖；沒給才在這裡拿（舊的呼叫方式）。"""
    slots: dict[str, BotSlot] = {}
    for cid, char in ctx.characters.items():
        env = char.get("token_env")
        token = os.environ.get(env, "") if env else ""
        if not token:
            log.warning("角色 %s 缺少 token 環境變數 %s，略過", cid, env)
            continue
        slots[cid] = BotSlot(char, token)
    if not slots:
        log.error("沒有任何可啟動的角色（檢查 .env 的 token）")
        await shutdown_context(ctx)
        return

    # 單實例：同一份資料庫只能有一個程序在跑，不然每則訊息都會被回兩次
    if instance_lock is None:
        try:
            instance_lock = acquire_instance_lock(str(ctx.cfg.paths.db))
        except InstanceLockError as e:
            log.error("%s；請先關掉另一個程序再啟動", e)
            await shutdown_context(ctx)
            raise SystemExit(1)

    # 啟動復原：卡在 running/absorbing 的排程改回 pending、讀回待補發的專線
    try:
        await ctx.pipeline.recover_on_start()
    except Exception:
        log.exception("startup recovery failed")

    tasks: list[asyncio.Task] = []
    for slot in slots.values():
        tasks.append(asyncio.create_task(_supervise(ctx, slot), name=f"bot:{slot.char.id}"))
        tasks.append(asyncio.create_task(_proactive_loop(ctx, slot)))
        tasks.append(asyncio.create_task(_activity_loop(ctx, slot)))
    tasks.append(asyncio.create_task(state_tick_loop(ctx)))
    tasks.append(asyncio.create_task(scheduled_poll_loop(ctx, _make_sender_for(slots, ctx))))
    tasks.append(asyncio.create_task(reminder_loop(ctx, _make_sender_for(slots, ctx)), name="reminders"))
    if getattr(ctx, "weather", None) is not None:
        tasks.append(asyncio.create_task(ctx.weather.loop(), name="weather"))
    if getattr(ctx, "news", None) is not None:
        tasks.append(asyncio.create_task(ctx.news.loop(), name="news"))
    try:
        from companion import backup as _backup
        tasks.append(asyncio.create_task(_backup.backup_loop(ctx.cfg), name="db-backup"))
    except Exception:
        log.exception("無法啟動自動備份")

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError, ValueError):
            try:   # Windows：退而用 signal.signal 轉到 loop
                signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))
            except (ValueError, OSError):
                pass
    try:
        await stop.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        log.info("shutting down…")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await shutdown_context(ctx)
        release_instance_lock(instance_lock)


# ---------- --check ----------

REQUIRED_MODULES = [("discord", "discord.py"), ("httpx", "httpx"), ("aiosqlite", "aiosqlite"),
                    ("numpy", "numpy"), ("yaml", "PyYAML"), ("opencc", "opencc-python-reimplemented"),
                    ("PIL", "Pillow")]


def _row(name: str, ok: bool | None, detail: str = "") -> tuple[str, str, str]:
    return (name, {True: "OK", False: "FAIL", None: "WARN"}[ok], detail)


async def run_check(ctx: AppContext, *, transport: Any = None) -> int:
    import httpx
    rows: list[tuple[str, str, str]] = []
    fatal = False

    def add(name, ok, detail=""):
        nonlocal fatal
        rows.append(_row(name, ok, detail))
        if ok is False:
            fatal = True

    for mod, pip_name in REQUIRED_MODULES:
        add(f"套件 {pip_name}", importlib.util.find_spec(mod) is not None)

    key = os.environ.get("OPENROUTER_API_KEY", "")
    add("OPENROUTER_API_KEY", bool(key), "已設定" if key else "缺少")

    base = str(ctx.cfg.openrouter.base_url).rstrip("/")
    if key:
        headers = {"Authorization": f"Bearer {key}"}
        try:
            async with httpx.AsyncClient(timeout=20, transport=transport, headers=headers) as c:
                checks = [("對話模型", "/models", ctx.cfg.models.chat),
                          ("embedding 模型", "/embeddings/models", ctx.cfg.models.embed)]
                vcfg = ctx.cfg.get("vision")
                vmodel = ctx.cfg.models.get("vision")
                if vmodel and vcfg is not None and vcfg.get("enabled", True):
                    checks.insert(1, ("視覺模型", "/models", vmodel))
                for label, path, want in checks:
                    try:
                        r = await c.get(base + path)
                        r.raise_for_status()
                        ids = parse_model_ids(r.json())
                        add(f"{label} {want}", model_exists(want, ids), f"GET {path}（{len(ids)} 個模型）")
                    except Exception as e:
                        add(f"{label} {want}", False, f"GET {path} 失敗：{e}")
        except Exception as e:
            add("OpenRouter 連線", False, str(e))
    else:
        add("模型 ID 驗證", None, "沒有 API key，略過")

    for cid, char in ctx.characters.items():
        env = char.get("token_env")
        tok = os.environ.get(env, "") if env else ""
        if not tok:
            add(f"token {cid}", None, f"{env} 未設定（此角色不會啟動）")
        else:
            ok = len(tok) > 50 and tok.count(".") == 2
            add(f"token {cid}", True if ok else None, "格式正常" if ok else f"{env} 格式看起來不像 Discord token")

    owner = int(ctx.cfg.raw().get("owner_id", 0) or 0)
    add("OWNER_ID", owner > 0, str(owner) if owner else "未設定（管理指令無人可用）")
    users, guilds = ctx.access.list_users(), ctx.access.list_guilds()
    add("白名單", None if (not guilds) else True, f"使用者 {len(users)} 位 / 伺服器 {len(guilds)} 個（owner 另計）")

    media_svc = getattr(ctx, "media", None)
    if media_svc is not None:
        try:
            for name, ok, detail in await media_svc.check_rows(list(ctx.characters)):
                add(name, ok, detail)
        except Exception as e:  # noqa: BLE001
            add("媒體檢查", None, str(e))

    try:   # 網路工具（離線安全：只看設定與套件，不連網）
        wcfg = ctx.cfg.get("web")
        wraw = (wcfg.raw() if wcfg is not None else {})
        if wraw.get("enabled", True):
            engines = wraw.get("search_engines") or ["bing", "duckduckgo"]
            add("網路工具", True, f"已開啟；搜尋引擎順序 {' → '.join(map(str, engines))}（查詢與網址會從本機 IP 送出；被擋時自動換引擎）")
        else:
            add("網路工具", True, "web.enabled=false（已關閉）")
        for mod, pip_name, what in [("bs4", "beautifulsoup4", "搜尋/網頁解析"), ("pypdf", "pypdf", "PDF"),
                                    ("docx", "python-docx", "DOCX"), ("openpyxl", "openpyxl", "xlsx")]:
            ok = importlib.util.find_spec(mod) is not None
            add(f"套件 {pip_name}", True if ok else None, "" if ok else f"未安裝，{what}功能停用")
    except Exception as e:  # noqa: BLE001
        add("網路工具檢查", None, str(e))

    w = max(len(r[0]) for r in rows)
    print()
    for name, status, detail in rows:
        print(f"  {name.ljust(w)}  [{status:^4}]  {detail}")
    print()
    print("檢查失敗" if fatal else "檢查通過")
    return 1 if fatal else 0
