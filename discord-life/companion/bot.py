"""Discord 層：CharacterBot（每角色一個 bot 帳號）與 DiscordSender。"""
from __future__ import annotations

import asyncio
import logging
import random
import re
from typing import Any

import discord

from companion.sanitize import clean_name, escape_fake_tags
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

# 睡覺時大多顯示離線：bot 不能設 offline，設 invisible 在別人眼中就是離線（照樣收得到、回得了私訊）
PRESENCE_STATUS = {
    "online": discord.Status.online,
    "idle": discord.Status.idle,
    "dnd": discord.Status.dnd,
    "invisible": discord.Status.invisible,
    "offline": discord.Status.invisible,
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


class ChannelFloor:
    """伺服器頻道的發言權：同一個頻道同時只有一個回覆在「生成＋送出」（所有角色共用，見 CharacterBot._floor_lock）。

    bot 收到批次時先拿（相容不認得發言權的 pipeline：整段照舊排隊）；
    pipeline 進入回覆流程就先放掉，等回覆延遲（上班可能十幾二十分鐘）不佔著，
    等完要開始生成時再拿回來；危機批次不拿，直接回。持有狀態記在這個物件上，放兩次也安全。

    排隊等發言權可以被打斷（abort()：同一個人又傳了新訊息，這批作廢）：take() 回 False、不佔鎖，
    呼叫端就放棄這批並放掉個人鎖，同一個人的下一批（可能是危機）不用陪它排完整條佇列。"""

    def __init__(self, lock: asyncio.Lock):
        self.lock = lock
        self.held = False
        self._abort = asyncio.Event()

    def abort(self) -> None:
        self._abort.set()

    @property
    def aborted(self) -> bool:
        return self._abort.is_set()

    def _drop(self, acq: asyncio.Future) -> None:
        """放棄一個還在排隊的 acquire：取消它；萬一取消前剛好拿到了，就馬上還回去。"""
        def _undo(f: asyncio.Future) -> None:
            if not f.cancelled() and f.exception() is None:
                self.lock.release()
        if acq.done():
            _undo(acq)
        else:
            acq.cancel()
            acq.add_done_callback(_undo)

    async def take(self) -> bool:
        """拿發言權；排隊時被打斷就回 False（沒拿到）。"""
        if self.held:
            return True
        if self._abort.is_set():
            return False
        acq = asyncio.ensure_future(self.lock.acquire())
        ab = asyncio.ensure_future(self._abort.wait())
        try:
            await asyncio.wait({acq, ab}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            ab.cancel()
            self._drop(acq)
            raise
        ab.cancel()
        if acq.done() and not acq.cancelled() and acq.exception() is None:
            self.held = True        # 同時被打斷也先算拿到；呼叫端看 interrupted() 再放掉
            return True
        self._drop(acq)
        return False

    def release(self) -> None:
        if self.held:
            self.held = False
            self.lock.release()


def _batch_crisis(batch: list) -> bool:
    """批次文字命中危機關鍵字（state.crisis 的保底判斷，不呼叫模型）。"""
    try:
        from companion.state.crisis import crisis_keyword
        return any(crisis_keyword(getattr(m, "content", "") or "") for m in batch)
    except Exception:
        log.debug("crisis keyword check failed", exc_info=True)
        return False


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
        self.floor: ChannelFloor | None = None    # 伺服器頻道的發言權（私訊、提醒、主動訊息沒有）
        self.user_lock: asyncio.Lock | None = None   # 排程動作（晚回、睡醒再回）要拿的個人鎖

    def register(self) -> None:
        """登記成這個人在這裡正在進行的回覆（排程動作拿到個人鎖之後用）：對方再傳訊息就會打斷它。"""
        if self.interrupt_key is not None and hasattr(self.bot, "_senders"):
            self.bot._senders[self.interrupt_key] = self

    def unregister(self) -> None:
        senders = getattr(self.bot, "_senders", None)
        if self.interrupt_key is not None and senders is not None and senders.get(self.interrupt_key) is self:
            senders.pop(self.interrupt_key, None)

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
        if self.floor is not None:          # 正在排發言權的話：不排了
            self.floor.abort()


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
            # follow_config：/admin reload 之後 configure_defaults 會更新這個 Debouncer 的參數
            debouncer = Debouncer(ctx.clock, float(ctx.cfg.behavior.debounce_s), follow_config=True)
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
        try:
            if getattr(message.author, "bot", False):
                # 別的角色在群組說的話：記成上下文（標那個角色的名字）；其他機器人一律略過
                if self.peer_char_of(message) and getattr(message, "guild", None) is not None:
                    await self.handle_peer_message(message)
                return
            await self.handle_message(message)
        except Exception:
            log.exception("on_message failed")

    # ----- 別的角色（同一套程式、另一個 bot 帳號）的訊息 -----
    def peer_char_of(self, message) -> str:
        """這則訊息是不是別的角色傳的；是就回那個角色的 id（自己傳的不算）。"""
        aid = getattr(message.author, "id", None)
        if aid is None or aid == self.me_id():
            return ""
        cid = (getattr(self.ctx, "bot_ids", None) or {}).get(aid)
        return str(cid) if cid and cid != self.char_id else ""

    async def handle_peer_message(self, message) -> str:
        """別的角色在群組說的話：只當上下文（不觸發回覆、不進 debounce），角色才看得到彼此說了什麼。
        頻道開放插話時，才當作低機率的插話候選（幾秒後一次判斷，連發的氣泡合在一起）；
        要不要接、每小時上限、角色之間最多來回幾輪，都由 pipeline.maybe_chime_in 把關。"""
        guild = getattr(message, "guild", None)
        if guild is None:
            return "ignored"
        allowed = getattr(self.ctx.access, "guild_allowed", None)
        if allowed is not None and not allowed(guild.id):
            return "ignored"
        if self.is_paused():
            return "paused"
        cid = self.peer_char_of(message)
        peer = (getattr(self.ctx, "characters", None) or {}).get(cid)
        name = (peer.get("name") if peer is not None else None) or getattr(message.author, "display_name", None) or cid
        await self._log_other(message, guild.id, author_name=name)
        if not await self._chime_allowed(guild.id, message.channel.id):
            return "peer_logged"
        msg = Msg(discord_id=message.id, channel_id=message.channel.id, guild_id=guild.id,
                  author_id=message.author.id, author_name=str(name),
                  content=escape_fake_tags(message.content or ""), created_at=self.ctx.clock.now(),
                  is_dm=False, mentioned=False)
        pend = self.__dict__.setdefault("_peer_pending", {})
        ch = message.channel.id
        if ch in pend:              # 同一個角色連發的氣泡：併進已經排著的那次判斷
            pend[ch].append(msg)
            return "peer_logged"
        pend[ch] = [msg]
        self._spawn(self._peer_chime_later(ch))
        return "peer_candidate"

    async def _peer_chime_later(self, channel_id: int) -> None:
        """等對方把氣泡傳完再判斷要不要接（不持有任何鎖等待）。"""
        try:
            await self.ctx.clock.sleep(float(self.ctx.cfg.behavior.get("peer_chime_wait_s", 4.0)))
        finally:
            batch = self.__dict__.setdefault("_peer_pending", {}).pop(channel_id, [])
        if batch and not self.is_paused():
            await self._on_batch(batch)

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
        return await pipe.handle_edited(self.char, channel_id, msg_id, escape_fake_tags(new_content or ""), sender)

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

    async def _log_other(self, message, guild_id: int | None, role: str = "other",
                         author_name: str | None = None) -> None:
        from companion.memory.store import log_message
        a = message.author
        name = author_name or getattr(a, "display_name", None) or getattr(a, "name", None)
        await log_message(
            self.ctx.db, self.ctx.clock, character_id=self.char_id, guild_id=guild_id,
            channel_id=message.channel.id, author_id=a.id, role=role,
            content=(escape_fake_tags(message.content or "") + " " + media_placeholders(extract_media(message))).strip(),
            discord_msg_id=message.id,
            scope_key=f"ch:{message.channel.id}",
            author_name=clean_name(name) if name else None)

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
        # 危機的話（「我想死」「遺言寫好了」）不受每日額度限制：額度用完也照樣進 pipeline，專線才送得出去。
        # 不計入額度，也不加 💤
        try:
            from companion.state.crisis import crisis_keyword, crisis_plan
            if crisis_keyword(msg.content or "") or crisis_plan(msg.content or ""):
                log.info("quota bypassed for crisis message uid=%s", uid)
                return None
        except Exception:
            log.exception("crisis check in quota gate failed")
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
            # 使用者自己打的 [圖片：…] 之類假標籤轉成全形，真標籤之後才由 vision 加上
            content=escape_fake_tags(strip_bot_mention(content, me)), created_at=self.ctx.clock.now(),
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
            # 不開放插話的頻道只記上下文；例外：真人說了危機的話（「不想活」），由一個角色接住（見 _crisis_catch）
            if not await self._crisis_catch(msg):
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
        self._note_mention(msg)
        await self.debouncer.submit(f"{self.char_id}:{msg.channel_id}:{uid}", msg, self._on_batch)
        return "queued"

    # ----- 不開放插話的頻道裡的危機訊息 -----
    CRISIS_RECENT_S = 30 * 60.0     # 「最近跟這個人說過話」的範圍

    def _crisis_any_channel(self) -> bool:
        """config safety.crisis_reply_any_channel（預設 true）：開著時，危機訊息在不開放插話的頻道也會有一個角色接。"""
        try:
            sc = self.ctx.cfg.get("safety")
            return bool(sc.get("crisis_reply_any_channel", True)) if sc is not None else True
        except Exception:
            return True

    async def _crisis_catch(self, msg: Msg) -> bool:
        """沒叫任何角色、頻道又不開放插話，但真人說了危機的話：要不要由這個角色接。
        同一則訊息所有角色都會收到，只有選中的那一個回 True（其他角色照樣只記上下文）；選中的角色把它當插話候選，
        pipeline.maybe_chime_in 的危機佔位（_chime_crisis_claim）保證同一則只有一個角色接、會附專線。
        在跟別的角色講的（talking_to）不搶：那個角色走一般回覆。"""
        if msg.talking_to or not self._crisis_any_channel() or not _batch_crisis([msg]):
            return False
        try:
            picked = await self._crisis_pick(msg)
        except Exception:
            log.exception("crisis pick failed (%s)", self.char_id)
            return False
        if picked == self.char_id:
            log.info("%s catches crisis message %s in non-chime channel %s", self.char_id, msg.discord_id,
                     msg.channel_id)
            return True
        return False

    async def _crisis_pick(self, msg: Msg) -> str:
        """選一個角色接這則危機訊息。所有角色共用 ctx 上的同一份結果（第一個算的角色算，其他的等它），
        不會各算各的、結果不一致而沒人接或兩個都接。"""
        book = getattr(self.ctx, "_crisis_picks", None)
        if book is None:
            book = {}
            try:
                setattr(self.ctx, "_crisis_picks", book)
            except Exception:
                pass
        key = (msg.channel_id, msg.discord_id)
        entry = book.get(key)
        if entry is None:
            seen: set = set()
            entry = {"seen": seen, "fut": asyncio.ensure_future(self._crisis_choose(msg, seen))}
            book[key] = entry
            while len(book) > 200:
                book.pop(next(iter(book)))
        entry["seen"].add(self.char_id)       # 只在真的收到這則訊息（在這個伺服器、連線中）的角色裡挑
        return await asyncio.shield(entry["fut"])

    CRISIS_GATHER_S = 0.8     # 等其他角色的 on_message 也進來（同一則訊息各 client 幾乎同時收到）

    async def _crisis_choose(self, msg: Msg, seen: set | None = None) -> str:
        """優先順序：最近（CRISIS_RECENT_S 內）在這個頻道跟這個人說過話的角色（最近說話的優先）→ 醒著的角色 → 任一角色。
        只考慮有上線的角色（ctx.bot_ids）；同順位照角色 id 排，結果固定。"""
        ctx = self.ctx
        if seen is not None:
            seen.add(self.char_id)
            try:
                await asyncio.sleep(self.CRISIS_GATHER_S)
            except asyncio.CancelledError:
                raise
            online = sorted(str(c) for c in seen)       # 收到這則訊息的角色＝在這個伺服器、而且在線上
        else:
            online = sorted({str(c) for c in (getattr(ctx, "bot_ids", None) or {}).values()} | {self.char_id})
        try:
            since = float(ctx.clock.now()) - self.CRISIS_RECENT_S
            rows = await ctx.db.fetchall(
                "SELECT a.character_id AS cid, MAX(a.created_at) AS t FROM messages a "
                "WHERE a.scope_key=? AND a.role='assistant' AND a.created_at>=? AND EXISTS ("
                "SELECT 1 FROM messages u WHERE u.character_id=a.character_id AND u.scope_key=a.scope_key "
                "AND u.role='user' AND u.author_id=? AND u.created_at>=?) "
                "GROUP BY a.character_id ORDER BY t DESC, a.character_id",
                (f"ch:{msg.channel_id}", since, msg.author_id, since))
            for r in rows or []:
                if str(r["cid"]) in online:
                    return str(r["cid"])
        except Exception:
            log.debug("crisis pick: recent talker lookup failed", exc_info=True)
        sched = getattr(ctx, "sched", None)
        chars = getattr(ctx, "characters", None) or {}
        if sched is not None:
            for cid in online:
                c = self.char if cid == self.char_id else chars.get(cid)
                if c is None:
                    continue
                try:
                    if getattr(await sched.current_activity(c), "name", "") != "sleep":
                        return cid
                except Exception:
                    log.debug("crisis pick: activity lookup failed (%s)", cid, exc_info=True)
        return online[0]

    def _floor_lock(self, channel_id: int) -> asyncio.Lock:
        """伺服器頻道的發言權鎖。所有角色共用同一把（放在 ctx 上）：兩個角色同時被叫時排隊，
        後回的那個輪到自己生成時，看得到先回的剛說了什麼（pipeline 拿回發言權後會重新載入歷史）。
        同一把鎖也記在 self._locks 的 (角色, 頻道, "channel") 底下，方便檢查。"""
        key = (self.char_id, channel_id, "channel")
        lock = self._locks.get(key)
        if lock is None:
            shared = getattr(self.ctx, "_channel_floors", None)
            if shared is None:
                shared = {}
                try:
                    setattr(self.ctx, "_channel_floors", shared)
                except Exception:
                    pass
            lock = shared.setdefault(channel_id, asyncio.Lock())
            self._locks[key] = lock
        return lock

    def _merge_window(self) -> float:
        try:
            return float(self.ctx.cfg.behavior.get("group_merge_window_s", 10.0))
        except Exception:
            return 10.0

    # ----- 多人同時 @ 的合併 -----
    def _note_mention(self, msg: Msg) -> None:
        """記下「這個人在這個頻道 @ 了我，批次還在 debounce」。合併只在真的有第二個人也 @ 時才等。"""
        if msg.is_dm or not msg.mentioned:
            return
        self.__dict__.setdefault("_mention_pending", {}).setdefault(msg.channel_id, {})[msg.author_id] = \
            self.ctx.clock.now()

    def _mention_arrived(self, batch: list[Msg]) -> None:
        """批次 debounce 完、進到 _on_batch 了：不再算「還在路上」。"""
        pend = self.__dict__.get("_mention_pending", {}).get(batch[-1].channel_id)
        if pend:
            for m in batch:
                pend.pop(m.author_id, None)

    def _pending_mentioners(self, channel_id: int, exclude) -> set:
        """這個頻道裡還在 debounce、也 @ 了我的其他人（太久的紀錄當作已經放棄，順手清掉）。"""
        pend = self.__dict__.get("_mention_pending", {}).get(channel_id)
        if not pend:
            return set()
        now = self.ctx.clock.now()
        horizon = max(30.0, 3 * self._merge_window())
        for u in [u for u, t in pend.items() if now - t > horizon]:
            pend.pop(u, None)
        return {u for u in pend if u not in exclude}

    def _merge_wait(self) -> float:
        """等第二個人的批次要等多久：隨機（預設 3–8 秒、偏向前段的單峰分佈），不是固定秒數，
        回覆時間才不會有一條可以量出來的硬下限。"""
        lo, hi = 3.0, 8.0
        try:
            v = self.ctx.cfg.behavior.get("group_merge_wait_s", None)
            if v:
                lo, hi = float(v[0]), float(v[1])
        except Exception:
            pass
        rng = self.__dict__.get("_merge_rng")
        if rng is None:
            seed = getattr(self.ctx, "seed", None)
            rng = self._merge_rng = random.Random(f"merge:{seed}:{self.char_id}" if seed is not None else None)
        return lo + max(0.0, hi - lo) * rng.betavariate(2.0, 2.6)

    def _take_from_group(self, batch: list[Msg]) -> list[Msg]:
        """危機批次：同一個人還在合併等待裡的批次拿出來併進這批（照時間排在前面），
        帶頭的那批等完就不會再回一次舊訊息；別人的批次留在群組裡照常回。"""
        g = self.__dict__.get("_groups", {}).get(batch[-1].channel_id)
        if not g:
            return []
        authors = {m.author_id for m in batch}
        took = [b for b in g["batches"] if b and b[-1].author_id in authors]
        if not took:
            return []
        g["batches"] = [b for b in g["batches"] if not (b and b[-1].author_id in authors)]
        g["authors"] -= authors
        ids = {m.discord_id for m in batch}
        old = [m for b in took for m in b if m.discord_id not in ids]
        old.sort(key=lambda m: float(m.created_at or 0))
        log.info("%s crisis batch took %d waiting message(s) in channel %s", self.char_id, len(old),
                 batch[-1].channel_id)
        return old

    async def _merge_group(self, batch: list[Msg]) -> list[Msg] | None:
        """同頻道、同角色、短時間內被不同人叫的批次合成一批，用一則回覆分別回應每個人。
        只有 debounce 期間真的有第二個人也 @ 了（他的批次還在路上）才等，等的時間是隨機的（見 _merge_wait），
        他的批次一到就不再等；只有一個人在聊就完全不等。
        先到的批次當「帶頭」，等待期間到的批次（別人的、或同一個人又傳的）併進來、那些批次回 None 不另外回。
        訊息早就超過合併窗口（例如排隊很久才輪到）就不等也不收。危機批次不經過這裡（見 _take_from_group）。"""
        window = self._merge_window()
        if window <= 0:
            return batch
        clock = self.ctx.clock
        ch = batch[-1].channel_id
        groups = self.__dict__.setdefault("_groups", {})
        g = groups.get(ch)
        t_last = max(float(m.created_at or 0) for m in batch)
        mine = {m.author_id for m in batch}
        if g is not None and abs(t_last - g["t0"]) <= window:
            # 帶頭的還在等：併進去（同一個人又傳的也併進去，不然新的先回、舊的等完又回一次）
            g["batches"].append(batch)
            g["authors"].update(mine)
            return None
        if g is not None or clock.now() - t_last > window:
            return batch
        if not self._pending_mentioners(ch, mine):
            return batch
        wait = self._merge_wait()
        g = {"t0": t_last, "batches": [batch], "authors": set(mine), "lead": batch}
        groups[ch] = g
        try:
            end = clock.now() + wait
            for _ in range(int(wait) + 2):            # 上限：時鐘不前進（測試替身）也不會卡住
                left = end - clock.now()
                if left <= 0 or not self._pending_mentioners(ch, g["authors"]):
                    break                              # 時間到，或等的人都到了
                await clock.sleep(min(left, 1.0))
        finally:
            if groups.get(ch) is g:
                groups.pop(ch, None)
        batches = [b for b in g["batches"] if b]
        if not batches:
            return None              # 帶頭這批被同一個人的危機訊息接手了
        if len(batches) == 1:
            return batches[0]
        lead = g["lead"] if any(b is g["lead"] for b in batches) else batches[0]
        lead_author = lead[-1].author_id
        merged = sorted((m for b in batches for m in b), key=lambda m: float(m.created_at or 0))
        # 帶頭的人放最後：個人鎖、打斷判斷、回覆對象都跟著帶頭的人（其他人的訊息照時間排在前面）
        merged = [m for m in merged if m.author_id != lead_author] + [m for m in merged if m.author_id == lead_author]
        log.info("%s merged %d mention batches in channel %s", self.char_id, len(batches), ch)
        return merged

    async def _drop_batch(self, batch: list[Msg]) -> None:
        """這批被打斷、不回了：使用者的訊息照樣記進對話紀錄（別的角色的話收到時就記過了），下一批看得到。"""
        peers = getattr(self.ctx, "bot_ids", None) or {}
        mine = [m for m in batch if m.author_id not in peers]
        fn = getattr(self.ctx.pipeline, "log_user_batch", None)
        if fn is None or not mine:
            return
        try:
            await fn(self.char, mine)
        except Exception:
            log.exception("log dropped batch failed (%s)", self.char_id)

    def _requeue_others(self, batch: list[Msg], lead_uid: int) -> int:
        """合併批（好幾個人一起 @）被帶頭的人打斷、整批作廢時：其他人的訊息重新送回處理流程，
        不然他們的 @ 只記進紀錄、沒有人回。每個人各自一批丟回 _on_batch：帶頭的人新的那批還在 debounce 的話，
        會照常合併成一批（_merge_group），否則就自己回。訊息物件沿用原本的，提醒、對話紀錄不會重複記。
        這個人自己又 @ 了（還在 debounce）或正有自己的回覆在跑 → 不重送：那批看得到這些訊息（已記進紀錄），
        重送反而會回兩次。回傳重送了幾個人。"""
        if not batch or batch[-1].is_dm or not any(m.mentioned for m in batch):
            return 0
        peers = getattr(self.ctx, "bot_ids", None) or {}
        pend = self.__dict__.get("_mention_pending", {}).get(batch[-1].channel_id) or {}
        groups: dict[int, list[Msg]] = {}
        for m in batch:
            if m.author_id != lead_uid and m.author_id not in peers:
                groups.setdefault(m.author_id, []).append(m)
        n = 0
        for uid, msgs in groups.items():
            if not any(m.mentioned for m in msgs) or uid in pend:
                continue
            if self._senders.get(self._key(batch[-1].channel_id, uid)) is not None:
                continue
            log.info("%s requeue %d message(s) of user %s from an abandoned merged batch", self.char_id,
                     len(msgs), uid)
            self._spawn(self._on_batch(list(msgs)))
            n += 1
        return n

    async def _on_batch(self, batch: list[Msg]) -> None:
        if not batch:
            return
        if not batch[-1].is_dm:
            self._mention_arrived(batch)
        urgent = _batch_crisis(batch)
        if not batch[-1].is_dm and any(m.mentioned for m in batch):
            if urgent:
                batch = self._take_from_group(batch) + batch
            else:
                take0 = getattr(self.ctx.pipeline, "take_reminders", None)
                if take0 is not None:     # 合併前先把每個人自己的提醒記下來（合併後只會處理帶頭那個人的）
                    first0 = batch[-1]
                    key0 = self._key(first0.channel_id, first0.author_id)
                    async with self._locks.setdefault((*key0, "reminders"), asyncio.Lock()):
                        if not self.is_paused():
                            await take0(self.char, batch, DiscordSender(
                                self, channel=self.get_channel(first0.channel_id), channel_id=first0.channel_id,
                                user_id=first0.author_id, clock=self.ctx.clock))
                merged = await self._merge_group(batch)
                if merged is None:
                    return
                batch = merged
        first = batch[-1]
        key = self._key(first.channel_id, first.author_id)
        seq0 = self.current_seq(key)     # 打斷的基準：這之後才到的訊息（含排隊等鎖時）才算打斷這批
        lock = self._locks.setdefault(key, asyncio.Lock())
        take = getattr(self.ctx.pipeline, "take_reminders", None)
        if take is not None and (first.is_dm or any(m.mentioned for m in batch)):
            # 提醒先記，不排在上一則回覆後面等；另一把鎖讓同一個人的訊息照順序處理
            async with self._locks.setdefault((*key, "reminders"), asyncio.Lock()):
                if not self.is_paused():
                    await take(self.char, batch, DiscordSender(
                        self, channel=self.get_channel(first.channel_id), channel_id=first.channel_id,
                        user_id=first.author_id, clock=self.ctx.clock))
        # 伺服器頻道：同一個角色在同一個頻道同時只有一個回覆在「生成＋送出」（打字時段不重疊），
        # 其他人的批次排隊照順序來（不會丟掉）。等回覆延遲的那段 pipeline 會放掉發言權（見 ChannelFloor）。
        # 固定先拿個人鎖、再拿頻道發言權：pipeline 等完會在持有個人鎖時拿回發言權，順序一致才不會死鎖。
        # 排發言權時同一個人又傳了 → 放棄這批、放掉個人鎖（下一批、尤其是危機，不用陪它排隊）。
        # 私訊只有一個人，不用頻道鎖；危機批次（命中危機關鍵字）不排隊。
        floor = None
        if not first.is_dm:
            floor = ChannelFloor(self._floor_lock(first.channel_id))
        async with lock:
            channel = self.get_channel(first.channel_id)
            sender = DiscordSender(self, channel=channel, channel_id=first.channel_id,
                                   user_id=first.author_id, interrupt_key=key, clock=self.ctx.clock)
            sender._seq0 = min(sender._seq0, seq0)
            sender.floor = floor
            self._senders[key] = sender
            try:
                if not urgent and sender.interrupted():
                    log.info("%s batch superseded while queued (%s)", self.char_id, key)
                    await self._drop_batch(batch)
                    self._requeue_others(batch, first.author_id)
                    return
                if floor is not None and not urgent:
                    got = await floor.take()
                    if not got or sender.interrupted():
                        log.info("%s gave up waiting for channel floor (%s)", self.char_id, key)
                        await self._drop_batch(batch)
                        self._requeue_others(batch, first.author_id)
                        return
                if self.is_paused():
                    return
                try:
                    if first.is_dm or any(m.mentioned for m in batch):
                        res = await self.ctx.pipeline.respond(self.char, batch, sender)
                        # 被打斷、一個字都沒送就作廢（pipeline 標 abandoned；不回傳結果的替身看打斷狀態）：
                        # 合併批裡其他人的 @ 重新送回處理流程
                        if getattr(sender, "abandoned", False) or (res is None and sender.interrupted()):
                            self._requeue_others(batch, first.author_id)
                    else:
                        await self.ctx.pipeline.maybe_chime_in(self.char, batch, sender)
                except Exception:
                    log.exception("pipeline failed (%s)", self.char_id)
            finally:
                if self._senders.get(key) is sender:
                    self._senders.pop(key, None)
                if floor is not None:
                    floor.release()

    def make_scheduled_sender(self, channel_id: int | None, user_id: int | None, *,
                              in_guild: bool = False) -> DiscordSender:
        """排程動作（晚回、睡醒再回）用的 sender：跟即時回覆一樣帶打斷 key、伺服器頻道帶發言權，
        執行時要拿同一把個人鎖（見 Pipeline.run_scheduled）。"""
        key = self._key(channel_id, user_id) if channel_id is not None and user_id is not None else None
        sender = DiscordSender(self, channel_id=channel_id, user_id=user_id, interrupt_key=key, clock=self.ctx.clock)
        if key is not None:
            sender.user_lock = self._locks.setdefault(key, asyncio.Lock())
            if in_guild:
                sender.floor = ChannelFloor(self._floor_lock(channel_id))
        return sender

    def make_dm_sender(self, user_id: int) -> DiscordSender:
        return DiscordSender(self, user_id=user_id, clock=self.ctx.clock)
