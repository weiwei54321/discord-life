"""Discord 層：CharacterBot（每角色一個 bot 帳號）與 DiscordSender。"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional

import discord

from companion.types import Msg, Obj
from companion.vision import CUSTOM_EMOJI_RE

log = logging.getLogger("companion.bot")


class _DropExpiredAutocomplete(logging.Filter):
    """自動完成超過 3 秒沒回，Discord 就作廢那一次（錯誤碼 10062）。使用者多打一個字就會再來一次，不用印整串錯誤。"""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not (str(record.msg).startswith("Ignoring exception in autocomplete")
                    and getattr(exc, "code", None) == 10062)


logging.getLogger("discord.app_commands.tree").addFilter(_DropExpiredAutocomplete())

PRESENCE_STATUS = {
    "online": discord.Status.online,
    "idle": discord.Status.idle,
    "dnd": discord.Status.dnd,
}


# ---------- 純函式（方便測試） ----------

def strip_bot_mention(content: str, bot_id: int | None) -> str:
    if not bot_id:
        return content
    return re.sub(rf"<@!?{bot_id}>", "", content).strip()


def alias_hit(content: str, names: list[str], ignore=()) -> bool:
    """內文有沒有叫到名字。ignore 是剛好含有名字、但不是在叫人的詞（「下小雨」「持之以恆」）。"""
    low = content.lower()
    for w in ignore or ():
        if w:
            low = low.replace(str(w).lower(), "\x00")
    return any(n and n.lower() in low for n in names)


def name_hit(content: str, char: Obj) -> bool:
    return alias_hit(content, character_names(char), char.get("name_false_hits") or [])


def character_names(char: Obj) -> list[str]:
    names = []
    n = char.get("name")
    if n:
        names.append(str(n))
    for a in char.get("aliases", []) or []:
        names.append(str(a))
    return names


def detect_mentioned(*, is_dm: bool, content: str, bot_id: int | None, mention_ids: list[int],
                     reply_author_id: int | None, names: list[str], ignore=()) -> bool:
    """被 @、回覆 bot 的訊息、內文叫到名字/別名，或是 DM。"""
    if is_dm:
        return True
    if bot_id is not None and bot_id in mention_ids:
        return True
    if bot_id is not None and reply_author_id == bot_id:
        return True
    return alias_hit(content, names, ignore)


MAX_MEDIA = 8
_GIF_HOST_HINT = ("tenor.com", "giphy.com")


def _fmt_value(f) -> int | None:
    v = getattr(f, "value", f)
    return v if isinstance(v, int) else None


def _collect_media(source, out: list[dict]) -> None:
    for a in getattr(source, "attachments", None) or []:
        ct = (getattr(a, "content_type", None) or "").split(";")[0].strip().lower()
        url = getattr(a, "url", None)
        if not url or not ct.startswith("image/"):
            continue
        out.append({"kind": "gif" if ct == "image/gif" else "image", "url": url,
                    "name": getattr(a, "filename", "") or "", "content_type": ct,
                    "size": getattr(a, "size", 0) or 0})
    for s in getattr(source, "stickers", None) or []:
        fmt = _fmt_value(getattr(s, "format", None))
        item = {"kind": "sticker", "url": getattr(s, "url", "") or "", "name": getattr(s, "name", "") or "",
                "content_type": "", "size": 0, "id": getattr(s, "id", None)}
        if fmt == 3:        # Lottie：無法解碼，只用名稱
            item["lottie"] = True
            tags = getattr(s, "emoji", None) or getattr(s, "tags", None)
            if tags:
                item["tags"] = str(tags)
        out.append(item)
    for e in getattr(source, "embeds", None) or []:
        et = str(getattr(e, "type", "") or "")
        if et not in ("gifv", "image"):
            continue
        url = None
        for holder in (getattr(e, "image", None), getattr(e, "thumbnail", None)):
            u = getattr(holder, "url", None)
            if u:
                url = u
                break
        if not url and et == "image":
            url = getattr(e, "url", None)
        if not url:
            continue
        path = url.split("?")[0].lower()
        out.append({"kind": "gif" if (et == "gifv" or path.endswith(".gif")) else "image", "url": url,
                    "name": "", "content_type": "", "size": 0})


FILE_EXTS = {"txt", "md", "csv", "json", "log", "py", "js", "html", "xml", "yaml", "yml", "pdf", "docx", "xlsx"}


def extract_files(message, cfg, start: int = 1) -> list[dict]:
    """非圖片、副檔名在白名單、大小合格的附件 → [{ref:'f1',url,name,size,author_id}]（不下載，只記錄）。"""
    try:
        w = cfg.get("web")
        w = (w.raw() if hasattr(w, "raw") else dict(w)) if w is not None else {}
    except Exception:
        w = {}
    if not w.get("enabled", True) or not w.get("document_enabled", True) or not w.get("read_attachments", True):
        return []
    limit = int(w.get("max_attachment_bytes", 5 * 1024 * 1024))
    out: list[dict] = []
    for a in getattr(message, "attachments", None) or []:
        name = getattr(a, "filename", "") or ""
        ct = (getattr(a, "content_type", None) or "").split(";")[0].strip().lower()
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        size = getattr(a, "size", 0) or 0
        url = getattr(a, "url", None)
        if not url or ct.startswith("image/") or ext not in FILE_EXTS or size > limit:
            continue
        out.append({"ref": f"f{start + len(out)}", "url": url, "name": name, "size": size,
                    "author_id": message.author.id})
        if len(out) >= 3:
            break
    return out


def extract_media(message) -> list[dict]:
    """從 discord 訊息物件取出可看的媒體（圖片附件、貼圖、自訂表情、gif/圖片 embed、轉發快照）。"""
    out: list[dict] = []
    try:
        _collect_media(message, out)
        for snap in getattr(message, "message_snapshots", None) or []:
            _collect_media(snap, out)
        seen = set()
        for m in CUSTOM_EMOJI_RE.finditer(getattr(message, "content", "") or ""):
            anim, name, eid = m.group(1), m.group(2), m.group(3)
            if eid in seen:
                continue
            seen.add(eid)
            ext = "gif" if anim else "png"
            out.append({"kind": "emoji", "url": f"https://cdn.discordapp.com/emojis/{eid}.{ext}?size=96",
                        "name": name, "content_type": f"image/{ext}", "size": 0, "id": eid,
                        "animated": bool(anim)})
    except Exception:
        log.debug("extract_media failed", exc_info=True)
    return out[:MAX_MEDIA]


def media_placeholders(media: list[dict]) -> str:
    return " ".join("[圖片]" for _ in media)


class DiscordSender:
    """types.Sender 的 Discord 實作。channel 可延遲解析（主動訊息時只知道 user_id）。"""

    def __init__(self, bot: Any, *, channel: Any = None, channel_id: int | None = None,
                 user_id: int | None = None, interrupt_key: tuple | None = None, clock: Any = None):
        self.bot = bot
        self._channel = channel
        self.channel_id = channel_id if channel_id is not None else getattr(channel, "id", None)
        self.user_id = user_id
        self.clock = clock
        self.interrupt_key = interrupt_key
        self._seq0 = bot.current_seq(interrupt_key) if (interrupt_key and hasattr(bot, "current_seq")) else 0
        self._interrupted = False
        self.ping_user_id: int | None = None      # 設了就在下一則訊息開頭標註這個人（只用在群組提醒）

    async def refresh_member(self, guild_id: int) -> None:
        """重新查這個人現在的身分組（重開機後、他還沒說話之前，名單裡不會有他）。"""
        guild = self.bot.get_guild(int(guild_id)) or await self.bot.fetch_guild(int(guild_id))
        try:
            member = await guild.fetch_member(int(self.user_id))
        except discord.NotFound:                  # 已經離開伺服器
            self.bot.ctx.access.note_member(guild_id, self.user_id, [])
            return
        self.bot.ctx.access.note_member(guild_id, self.user_id, [r.id for r in member.roles])

    async def _get_channel(self):
        if self._channel is not None:
            return self._channel
        ch = None
        if self.channel_id:
            ch = self.bot.get_channel(self.channel_id)
            if ch is None:
                try:
                    ch = await self.bot.fetch_channel(self.channel_id)
                except Exception:
                    ch = None
        if ch is None and self.user_id:
            user = self.bot.get_user(self.user_id) or await self.bot.fetch_user(self.user_id)
            ch = await user.create_dm()
        if ch is None:
            raise RuntimeError("cannot resolve channel for sender")
        self._channel = ch
        self.channel_id = getattr(ch, "id", self.channel_id)
        return ch

    async def _sleep(self, s: float) -> None:
        if self.clock is not None:
            await self.clock.sleep(s)
        else:
            await asyncio.sleep(s)

    async def show_typing(self, seconds: float) -> None:
        if seconds <= 0:
            return
        ch = await self._get_channel()
        try:
            async with ch.typing():
                await self._sleep(seconds)
        except discord.HTTPException:
            await self._sleep(seconds)

    async def send(self, text: str, *, reply_to: int | None = None) -> int:
        ch = await self._get_channel()
        kwargs: dict[str, Any] = {"allowed_mentions": discord.AllowedMentions.none()}
        ping = self.ping_user_id
        if ping and getattr(ch, "guild", None) is not None:      # 頻道不見了會退回私訊，那裡不用標註
            text = f"<@{ping}> {text}"
            kwargs["allowed_mentions"] = discord.AllowedMentions(
                everyone=False, roles=False, replied_user=False, users=[discord.Object(id=int(ping))])
        if reply_to:
            kwargs["reference"] = discord.MessageReference(
                message_id=reply_to, channel_id=ch.id, fail_if_not_exists=False)
        try:
            m = await ch.send(text, **kwargs)
        except discord.HTTPException:
            if "reference" not in kwargs:
                raise
            kwargs.pop("reference")
            m = await ch.send(text, **kwargs)
        self.ping_user_id = None                  # 送成功才算標註過
        return m.id

    async def send_media(self, item: dict, *, reply_to: int | None = None) -> int:
        """送出表情（文字）/貼圖/圖庫檔案/GIF 網址；失敗只記 log，回 0。"""
        try:
            ch = await self._get_channel()
            kwargs: dict[str, Any] = {"allowed_mentions": discord.AllowedMentions.none()}
            if reply_to:
                kwargs["reference"] = discord.MessageReference(
                    message_id=reply_to, channel_id=ch.id, fail_if_not_exists=False)
            kind = item.get("kind")
            if kind == "emoji":
                args, text = (), item.get("text") or f":{item.get('name')}:"
            elif kind == "sticker":
                args, text = (), None
                kwargs["stickers"] = [discord.Object(id=int(item["sticker_id"]))]
            elif kind in ("library", "user"):
                args, text = (), None
                kwargs["file"] = discord.File(item["path"])
            elif kind == "gif":
                args, text = (), item["url"]
            else:
                return 0
            if text is not None:
                args = (text,)
            try:
                m = await ch.send(*args, **kwargs)
            except discord.HTTPException:
                if "reference" not in kwargs:
                    raise
                kwargs.pop("reference")
                if "file" in kwargs:
                    kwargs["file"] = discord.File(item["path"])
                m = await ch.send(*args, **kwargs)
            return int(m.id)
        except Exception:
            log.warning("send_media failed (%s)", item.get("kind"), exc_info=True)
            return 0

    async def edit(self, msg_id: int, text: str) -> None:
        ch = await self._get_channel()
        await ch.get_partial_message(msg_id).edit(content=text)

    async def delete(self, msg_id: int) -> None:
        """收回自己剛送出的訊息（害羞收回、錯字收回重傳）。失敗會丟例外，pipeline 會退回改字或不收回。"""
        ch = await self._get_channel()
        await ch.get_partial_message(int(msg_id)).delete()

    async def react(self, msg_id: int, emoji: str) -> None:
        ch = await self._get_channel()
        try:
            await ch.get_partial_message(msg_id).add_reaction(emoji)
        except discord.HTTPException as e:
            log.warning("react failed: %s", e)

    def interrupted(self) -> bool:
        if self._interrupted:
            return True
        if self.interrupt_key is not None and hasattr(self.bot, "current_seq"):
            if self.bot.current_seq(self.interrupt_key) > self._seq0:
                self._interrupted = True
        return self._interrupted

    def mark_interrupted(self) -> None:
        self._interrupted = True


class CharacterBot(discord.Client):
    def __init__(self, ctx: Any, char: Obj, *, debouncer: Any = None, register_commands: bool = True):
        intents = discord.Intents.none()
        intents.message_content = True
        intents.dm_messages = True
        intents.guilds = True
        intents.messages = True
        intents.reactions = True
        intents.typing = True
        intents.dm_typing = True
        super().__init__(intents=intents)
        self.ctx = ctx
        self.char = char
        self.char_id: str = char.id
        self.tree = discord.app_commands.CommandTree(self)
        self._seq: dict[tuple, int] = {}
        self._locks: dict[tuple, asyncio.Lock] = {}
        self._senders: dict[tuple, DiscordSender] = {}
        self.last_presence: tuple | None = None
        if debouncer is None:
            from companion.behavior.debounce import Debouncer
            debouncer = Debouncer(ctx.clock, float(ctx.cfg.behavior.debounce_s))
        self.debouncer = debouncer
        self._tasks: set = set()
        media = getattr(ctx, "media", None)
        if media is not None:
            media.register_client(self.char_id, self)
        if register_commands:
            from companion.commands import register
            register(self, ctx, char)

    # ----- 辨識 -----
    def me_id(self) -> int | None:
        u = self.user
        return getattr(u, "id", None)

    def current_seq(self, key: tuple) -> int:
        return self._seq.get(key, 0)

    def is_paused(self) -> bool:
        return bool(getattr(self.ctx, "paused", False))

    def _key(self, channel_id: int, user_id: int) -> tuple:
        return (self.char_id, channel_id, user_id)

    # ----- 事件 -----
    async def on_ready(self):
        log.info("%s logged in as %s", self.char_id, self.user)
        ids = getattr(self.ctx, "bot_ids", None)
        if ids is not None and self.me_id() is not None:
            ids[self.me_id()] = self.char_id          # 讓其他角色知道「這個帳號是誰」
        try:
            await self.sync_commands()
        except Exception:
            log.exception("command sync failed")
        await self.apply_presence_now()
        media = getattr(self.ctx, "media", None)
        if media is not None:
            self._spawn(media.describe_catalog(self.char_id))

    def _spawn(self, coro) -> None:
        """背景工作（例如收進使用者圖庫）；例外只記 log。"""
        async def run():
            try:
                await coro
            except Exception:
                log.warning("background task failed", exc_info=True)
        t = asyncio.ensure_future(run())
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def sync_commands(self) -> None:
        for gid in list(self.ctx.access.list_guilds()):
            g = discord.Object(id=int(gid))
            self.tree.copy_global_to(guild=g)
            try:
                await self.tree.sync(guild=g)
            except discord.HTTPException as e:
                log.warning("guild sync %s failed: %s", gid, e)
        await self.tree.sync()

    async def apply_presence_now(self) -> None:
        try:
            act = await self.ctx.sched.current_activity(self.char)
            await self.set_presence(act, await self.state_status(act))
        except Exception:
            log.exception("presence update failed")

    async def state_status(self, activity: Any) -> str:
        """沒有事件狀態、又醒著時，很明顯的身體狀態（餓、睏、冷…）可以顯示在狀態列。"""
        if getattr(activity, "status", "") or getattr(activity, "name", "") == "sleep":
            self._state_label = ""
            return ""
        try:
            life = self.ctx.cfg.get("life")
            if life is not None and not life.get("state_status", True):
                return ""
            from companion.state.engine import presence_status
            self._state_label = presence_status(await self.ctx.state.get(self.char),
                                                getattr(self, "_state_label", ""))
            return self._state_label
        except Exception:
            log.debug("state status unavailable", exc_info=True)
            return ""

    async def set_presence(self, activity: Any, state_label: str = "") -> None:
        status = PRESENCE_STATUS.get(getattr(activity, "presence", "online"), discord.Status.online)
        label = getattr(activity, "status", "") or state_label or getattr(activity, "label", "") or ""
        label = label[:128]
        sig = (status, label)
        if sig == self.last_presence:
            return
        self.last_presence = sig
        act = discord.CustomActivity(name=label) if label else None
        await self.change_presence(status=status, activity=act)

    async def on_typing(self, channel, user, when):
        if getattr(user, "bot", False):
            return
        touch = getattr(self.debouncer, "touch", None) or getattr(self.debouncer, "extend", None)
        if touch is None:
            return
        try:
            r = touch(f"{self.char_id}:{channel.id}:{user.id}")
            if asyncio.iscoroutine(r):
                await r
        except Exception:
            log.debug("debounce touch failed", exc_info=True)

    async def on_message(self, message):
        if getattr(message.author, "bot", False):
            return
        try:
            await self.handle_message(message)
        except Exception:
            log.exception("on_message failed")

    # ----- 使用者刪除/改字（只處理已被記錄的白名單訊息；cached 與 raw 事件共用同一條路徑）-----
    def _human_dedupe(self, key: tuple) -> bool:
        """同一事件 cached/raw 都會來：第一次回 True，之後 False（同步檢查，沒有競態）。"""
        seen = self.__dict__.setdefault("_human_seen", [])
        if key in seen:
            return False
        seen.append(key)
        if len(seen) > 200:
            del seen[:100]
        return True

    def _make_notice_sender(self, channel_id: int, user_id: int) -> DiscordSender:
        key = self._key(channel_id, user_id)
        return DiscordSender(self, channel=self.get_channel(channel_id), channel_id=channel_id, user_id=user_id,
                             interrupt_key=key, clock=self.ctx.clock)

    async def handle_human_event(self, kind: str, channel_id: int, msg_id: int, new_content: str | None = None) -> str:
        """kind = delete | edit。回傳結果標籤（測試用）。"""
        ctx = self.ctx
        if self.is_paused():
            return "paused"
        pipe = ctx.pipeline
        row = await pipe._find_user_msg(self.char, channel_id, msg_id)
        sender = self._make_notice_sender(row["channel_id"], row["author_id"]) if row else None
        if kind == "delete":
            if row is None:
                return "unknown"
            return await pipe.handle_deleted(self.char, channel_id, msg_id, sender)
        return await pipe.handle_edited(self.char, channel_id, msg_id, new_content or "", sender)

    async def _safe_human_event(self, *args, **kw) -> str:
        try:
            return await self.handle_human_event(*args, **kw)
        except Exception:
            log.exception("human event failed")
            return "error"

    async def on_message_delete(self, message):
        if getattr(message.author, "bot", False):
            return
        if self._human_dedupe(("delete", message.id)):
            await self._safe_human_event("delete", message.channel.id, message.id)

    async def on_raw_message_delete(self, payload):
        if self._human_dedupe(("delete", payload.message_id)):
            await self._safe_human_event("delete", payload.channel_id, payload.message_id)

    async def on_message_edit(self, before, after):
        if getattr(after.author, "bot", False) or before.content == after.content:
            return
        if self._human_dedupe(("edit", after.id, after.content)):
            await self._safe_human_event("edit", after.channel.id, after.id, after.content)

    async def on_raw_message_edit(self, payload):
        data = getattr(payload, "data", None) or {}
        content = data.get("content")
        if content is None or (data.get("author") or {}).get("bot"):
            return                      # 只有嵌入預覽更新、或機器人自己的訊息
        if self._human_dedupe(("edit", payload.message_id, content)):
            await self._safe_human_event("edit", payload.channel_id, payload.message_id, content)

    async def _chime_allowed(self, guild_id: int, channel_id: int) -> bool:
        row = await self.ctx.db.fetchone(
            "SELECT chime_in_allowed FROM channel_config WHERE guild_id=? AND channel_id=?",
            (guild_id, channel_id))
        return bool(row and row["chime_in_allowed"])

    async def _log_other(self, message, guild_id: int | None, role: str = "other") -> None:
        from companion.memory.store import log_message
        await log_message(
            self.ctx.db, self.ctx.clock, character_id=self.char_id, guild_id=guild_id,
            channel_id=message.channel.id, author_id=message.author.id, role=role,
            content=((message.content or "") + " " + media_placeholders(extract_media(message))).strip(),
            discord_msg_id=message.id,
            scope_key=f"ch:{message.channel.id}")

    async def _quota_gate(self, message, msg: Msg) -> str | None:
        """每日對話額度（access.consume）。回 None = 放行；否則回結果標籤，訊息不進 pipeline（不呼叫 LLM）。
        - 叫到角色（DM/@/回覆/叫名字）的訊息才計數；超額時：今天這個角色第一次 → 加一個表情（預設 💤）提示，
          之後安靜略過。伺服器裡的訊息照樣記成上下文（role='other'），跟名單外的人一樣。
        - 沒叫到角色的伺服器訊息（插話候選）不計數，但已超額就不再給插話機會。"""
        access = self.ctx.access
        consume = getattr(access, "consume", None)
        if consume is None:
            return None
        if getattr(access, "clock", 0) is None:
            access.clock = self.ctx.clock
        uid = msg.author_id
        try:
            if msg.is_dm or msg.mentioned:
                verdict = await consume(uid, message.id, self.char_id)
            else:
                verdict = "over" if await access.over_quota(uid) else "ok"
        except Exception:
            log.exception("quota check failed")
            return None
        if verdict == "ok":
            return None
        if verdict == "over_notice":
            emoji = "💤"
            try:
                a = self.ctx.cfg.get("access")
                emoji = str((a.get("quota_notice_emoji", "💤") if a is not None else "💤") or "")
            except Exception:
                pass
            if emoji:
                try:
                    await message.add_reaction(emoji)
                except Exception:
                    log.debug("quota notice reaction failed", exc_info=True)
        if msg.guild_id is not None:
            await self._log_other(message, msg.guild_id)
        return "over_quota"

    def _talking_to(self, message, content: str, reply_author_id: int | None) -> str:
        """這則伺服器訊息是在叫哪個「別的角色」；沒有就空字串。"""
        ids = getattr(self.ctx, "bot_ids", None) or {}
        for i in [*(m.id for m in getattr(message, "mentions", [])), reply_author_id]:
            if ids.get(i) and ids[i] != self.char_id:
                return ids[i]
        online = set(ids.values())          # 只算真的有上線的角色：沒開的角色被提到，不會有人回，也不該讓人吃醋
        for cid, c in (getattr(self.ctx, "characters", None) or {}).items():
            if cid != self.char_id and cid in online and name_hit(content, c):
                return cid
        return ""

    def build_msg(self, message) -> Msg:
        guild = getattr(message, "guild", None)
        guild_id = guild.id if guild else None
        is_dm = guild_id is None
        ref = getattr(message, "reference", None)
        resolved = getattr(ref, "resolved", None) if ref else None
        reply_author = getattr(getattr(resolved, "author", None), "id", None)
        me = self.me_id()
        content = message.content or ""
        mentioned = detect_mentioned(
            is_dm=is_dm, content=content, bot_id=me,
            mention_ids=[m.id for m in getattr(message, "mentions", [])],
            reply_author_id=reply_author, names=character_names(self.char),
            ignore=self.char.get("name_false_hits") or [])
        return Msg(
            talking_to="" if is_dm or mentioned else self._talking_to(message, content, reply_author),
            discord_id=message.id, channel_id=message.channel.id, guild_id=guild_id,
            author_id=message.author.id,
            author_name=getattr(message.author, "display_name", None) or getattr(message.author, "name", str(message.author.id)),
            content=strip_bot_mention(content, me), created_at=self.ctx.clock.now(),
            is_dm=is_dm, mentioned=mentioned, attachments=len(getattr(message, "attachments", []) or []),
            media=extract_media(message))

    async def handle_message(self, message) -> str:
        """回傳處理結果標籤（測試用）：ignored/logged_other/paused/queued/context_only。"""
        ctx = self.ctx
        guild = getattr(message, "guild", None)
        guild_id = guild.id if guild else None
        uid = message.author.id
        if guild_id is not None:
            note = getattr(ctx.access, "note_member", None)
            if note is not None:
                note(guild_id, uid, [r.id for r in (getattr(message.author, "roles", None) or [])])
        if not ctx.access.may_trigger(uid, guild_id):
            if guild_id is not None and ctx.cfg.access.guild_context_include_others:
                await self._log_other(message, guild_id)
                return "logged_other"
            return "ignored"
        if self.is_paused():
            return "paused"
        msg = self.build_msg(message)
        over = await self._quota_gate(message, msg)
        if over:
            return over
        media_svc = getattr(ctx, "media", None)
        if media_svc is not None and guild_id is not None and msg.media:
            self._spawn(media_svc.ingest_media(guild_id=guild_id, uploader_id=uid, media=list(msg.media),
                                               channel_id=msg.channel_id))
        if msg.is_dm:
            await ctx.rel.set_dm_channel(self.char_id, uid, msg.channel_id)
        elif not msg.mentioned and not await self._chime_allowed(guild_id, msg.channel_id):
            await self._log_other(message, guild_id)
            return "context_only"
        vision = getattr(ctx, "vision", None)
        if msg.media and vision is not None and getattr(vision, "enabled", True) and not msg.annotated:
            try:   # 只對會進 pipeline 的白名單訊息做一次；失敗則維持原文
                msg.content = await vision.annotate(msg.content, msg.media)
                msg.annotated = True
            except Exception:
                log.exception("vision annotate failed")
        try:   # 白名單作者的文件附件：只加標籤與引用，不在這裡下載
            counter = self.__dict__.setdefault("_fcount", {})
            n0 = counter.get(uid, 0) % 90 + 1
            files = extract_files(message, ctx.cfg, n0)
            if files:
                counter[uid] = n0 + len(files) - 1
                msg.files = files
                tags = " ".join(f"[檔案：{f['name']}（引用 {f['ref']}）]" for f in files)
                msg.content = (msg.content + " " + tags).strip()
        except Exception:
            log.exception("file tagging failed")
        key = self._key(msg.channel_id, uid)
        self._seq[key] = self._seq.get(key, 0) + 1
        inflight = self._senders.get(key)
        if inflight is not None:
            inflight.mark_interrupted()
        await self.debouncer.submit(f"{self.char_id}:{msg.channel_id}:{uid}", msg, self._on_batch)
        return "queued"

    async def _on_batch(self, batch: list[Msg]) -> None:
        if not batch:
            return
        first = batch[-1]
        key = self._key(first.channel_id, first.author_id)
        lock = self._locks.setdefault(key, asyncio.Lock())
        take = getattr(self.ctx.pipeline, "take_reminders", None)
        if take is not None and (first.is_dm or any(m.mentioned for m in batch)):
            # 提醒先記，不排在上一則回覆後面等；另一把鎖讓同一個人的訊息照順序處理
            async with self._locks.setdefault((*key, "reminders"), asyncio.Lock()):
                if not self.is_paused():
                    await take(self.char, batch, DiscordSender(
                        self, channel=self.get_channel(first.channel_id), channel_id=first.channel_id,
                        user_id=first.author_id, clock=self.ctx.clock))
        async with lock:
            if self.is_paused():
                return
            channel = self.get_channel(first.channel_id)
            sender = DiscordSender(self, channel=channel, channel_id=first.channel_id,
                                   user_id=first.author_id, interrupt_key=key, clock=self.ctx.clock)
            self._senders[key] = sender
            try:
                if first.is_dm or any(m.mentioned for m in batch):
                    await self.ctx.pipeline.respond(self.char, batch, sender)
                else:
                    await self.ctx.pipeline.maybe_chime_in(self.char, batch, sender)
            except Exception:
                log.exception("pipeline failed (%s)", self.char_id)
            finally:
                if self._senders.get(key) is sender:
                    self._senders.pop(key, None)

    def make_dm_sender(self, user_id: int) -> DiscordSender:
        return DiscordSender(self, user_id=user_id, clock=self.ctx.clock)
