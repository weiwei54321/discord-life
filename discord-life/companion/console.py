"""終端機對話模式（不連 Discord）。"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Any

from companion.types import AppContext, Msg

log = logging.getLogger("companion.console")

DIM = "\x1b[2m"
RESET = "\x1b[0m"


class ConsoleSender:
    def __init__(self, char_name: str, clock: Any = None, out=None):
        self.name = char_name
        self.clock = clock
        self.out = out or sys.stdout
        self._n = 0
        self.sent: list[str] = []

    def _print(self, s: str) -> None:
        print(s, file=self.out, flush=True)

    async def show_typing(self, seconds: float) -> None:
        if seconds <= 0:
            return
        self._print(f"{DIM}（{self.name} 打字中 {seconds:.1f}s）{RESET}")
        speed = float(getattr(self.clock, "speed", 1.0) or 1.0)
        if speed <= 1.0:
            await asyncio.sleep(min(seconds, 1.0))

    async def send(self, text: str, *, reply_to: int | None = None) -> int:
        self._n += 1
        self.sent.append(text)
        self._print(f"[{self.name}] {text}")
        return 1_000_000 + self._n

    async def send_media(self, item: dict, *, reply_to: int | None = None) -> int:
        k = item.get("kind")
        label = {"emoji": f"<表情:{item.get('name')}>", "sticker": f"<貼圖:{item.get('name')}>",
                 "gif": f"<GIF:{item.get('name')}> {item.get('url', '')}".strip()}.get(
                     k, f"<圖庫:{item.get('description') or item.get('name')}>")
        self._n += 1
        self.sent.append(label)
        self._print(f"[{self.name}] {label}")
        return 1_000_000 + self._n

    async def edit(self, msg_id: int, text: str) -> None:
        self._print(f"{DIM}（編輯）{RESET}[{self.name}] {text}")

    async def react(self, msg_id: int, emoji: str) -> None:
        self._print(f"{DIM}（{self.name} 回應了 {emoji}）{RESET}")

    def interrupted(self) -> bool:
        return False


async def run_chat(ctx: AppContext, char_id: str) -> None:
    from companion import runtime

    char = ctx.characters.get(char_id)
    if char is None:
        print(f"找不到角色 {char_id}，可用：{', '.join(ctx.characters)}")
        await runtime.shutdown_context(ctx)
        return
    owner = int(ctx.cfg.raw().get("owner_id", 0) or 0)
    uid = owner or 1
    if not ctx.access.user_allowed(uid):
        await ctx.access.add_user(uid)
    channel_id = uid          # 假的 DM 頻道 id
    await ctx.rel.set_dm_channel(char.id, uid, channel_id)

    name = char.get("name", char.id)
    sender = ConsoleSender(name, ctx.clock)
    tasks = [
        asyncio.create_task(runtime.state_tick_loop(ctx)),
        asyncio.create_task(runtime.scheduled_poll_loop(
            ctx, lambda c, a: ConsoleSender(c.get("name", c.id), ctx.clock), interval_s=5)),
        asyncio.create_task(runtime.reminder_loop(
            ctx, lambda c, a: ConsoleSender(c.get("name", c.id), ctx.clock))),
    ]
    if getattr(ctx, "weather", None) is not None:
        tasks.append(asyncio.create_task(ctx.weather.loop()))
    if getattr(ctx, "news", None) is not None:
        tasks.append(asyncio.create_task(ctx.news.loop()))
    if hasattr(ctx.pipeline, "tick_proactive"):
        async def proactive():
            interval = float(ctx.cfg.behavior.proactive_tick_min) * 60
            while True:
                await ctx.clock.sleep(interval)
                try:
                    await ctx.pipeline.tick_proactive(char, lambda u: ConsoleSender(name, ctx.clock))
                except Exception:
                    log.exception("proactive tick failed")
        tasks.append(asyncio.create_task(proactive()))

    print(f"{DIM}與 {name} 對話中。指令：/state /mem /remind /quit{RESET}")
    loop = asyncio.get_running_loop()
    counter = 0
    try:
        while True:
            try:
                line = await loop.run_in_executor(None, input, "你> ")
            except (EOFError, KeyboardInterrupt):
                break
            line = line.strip()
            if not line:
                continue
            if line == "/quit":
                break
            if line == "/state":
                st = await ctx.state.get(char)
                rel = await ctx.rel.get(char.id, uid)
                act = await ctx.sched.current_activity(char)
                print(f"{DIM}活動={act.name} mood={st.mood:.2f} energy={st.energy:.2f} social={st.social:.2f} | "
                      f"affection={rel.affection:.1f} trust={rel.trust:.1f} fam={rel.familiarity:.1f} "
                      f"longing={rel.longing:.2f} stage={rel.stage}{RESET}")
                continue
            if line == "/mem":
                rows = await ctx.mem.list_memories(char.id, uid, 30)
                for r in rows:
                    print(f"{DIM}#{r['id']} {r['content']}{RESET}")
                if not rows:
                    print(f"{DIM}（沒有記憶）{RESET}")
                continue
            if line == "/remind":
                from companion.reminders import ReminderBook, when_label
                now = ctx.clock.local(char.schedule.get("timezone") or ctx.cfg.behavior.timezone)
                rows = await ReminderBook(ctx.db, ctx.clock).active(char.id, uid)
                for r in rows:
                    t = now.fromtimestamp(r["due_at"], now.tzinfo)
                    print(f"{DIM}#{r['id']} {when_label(t, now, r['repeat'])} {r['text'] or '（叫你一聲）'}{RESET}")
                if not rows:
                    print(f"{DIM}（沒有提醒）{RESET}")
                continue
            counter += 1
            msg = Msg(discord_id=-counter, channel_id=channel_id, guild_id=None, author_id=uid,
                      author_name="你", content=line, created_at=ctx.clock.now(),
                      is_dm=True, mentioned=True)
            try:
                await ctx.pipeline.respond(char, [msg], sender)
                pend = await ctx.db.fetchone(
                    "SELECT due_at FROM scheduled_actions WHERE character_id=? AND user_id=? AND kind='late_reply' "
                    "AND status='pending' ORDER BY id DESC LIMIT 1", (char.id, uid))
                if pend:
                    mins = max(0.0, pend["due_at"] - ctx.clock.now()) / 60.0
                    print(f"{DIM}（{name} 看到了，大約 {mins:.0f} 分鐘後回）{RESET}")
            except Exception as e:
                log.exception("respond failed")
                print(f"{DIM}（出錯：{e}）{RESET}")
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await runtime.shutdown_context(ctx)
