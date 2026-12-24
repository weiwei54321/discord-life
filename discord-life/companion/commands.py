"""Slash commands。使用者指令只有自己看得到；owner 指令以 ctx.access.is_owner 檢查。

註：此檔刻意不用 `from __future__ import annotations`，讓 discord.py 能直接解析型別。
"""
import asyncio
import logging
import re
import zoneinfo
from typing import Optional

import discord
from discord import app_commands

log = logging.getLogger("companion.commands")

_HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


def parse_hhmm(s: str) -> Optional[str]:
    m = _HHMM.match(s.strip())
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


def valid_tz(name: str) -> bool:
    try:
        zoneinfo.ZoneInfo(name)
        return True
    except Exception:
        return False


async def _say(interaction: discord.Interaction, text: str, **kw) -> None:
    if len(text) > 1900:
        text = text[:1900] + "…"
    done = getattr(interaction.response, "is_done", None)
    if callable(done) and done():           # 先 defer 過（要查網路的指令）：改用 followup
        await interaction.followup.send(text, ephemeral=True, **kw)
        return
    await interaction.response.send_message(text, ephemeral=True, **kw)


class ConfirmView(discord.ui.View):
    def __init__(self, user_id: int, on_confirm, timeout: float = 60):
        super().__init__(timeout=timeout)
        self.user_id = user_id
        self.on_confirm = on_confirm
        self.done = False

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return interaction.user.id == self.user_id

    @discord.ui.button(label="確定全部忘掉", style=discord.ButtonStyle.danger)
    async def confirm(self, interaction: discord.Interaction, button: discord.ui.Button):
        if self.done:
            return
        self.done = True
        text = await self.on_confirm()
        self.stop()
        await interaction.response.edit_message(content=text, view=None)

    @discord.ui.button(label="取消", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.done = True
        self.stop()
        await interaction.response.edit_message(content="取消了。", view=None)


def _user_label(bot, uid: int) -> str:
    u = None
    try:
        u = bot.get_user(uid)
    except Exception:
        u = None
    name = getattr(u, "display_name", None) or getattr(u, "name", None)
    return f"<@{uid}>" + (f"（{name}）" if name else "")


async def format_user_list(ctx, bot, uids, limit: int = 1900) -> str:
    """/allow user list 的內容：每人一行（提及/名稱、額度、今天則數、各角色累計、最後活動），超過長度就截斷。"""
    access = ctx.access
    default_q = access.default_quota() if hasattr(access, "default_quota") else 0
    head = (f"使用者白名單（{len(uids)} 人；預設額度：{'不限' if not default_q else f'{default_q} 則/天'}；"
            "owner 不限）")
    if not uids:
        return head + "\n（空，只有 owner）"
    stats = await access.user_stats(uids)
    names = {}
    for cid_, c in (getattr(ctx, "characters", None) or {}).items():
        try:
            names[cid_] = str(c.get("name") or cid_)
        except Exception:
            names[cid_] = str(cid_)
    order = sorted(uids, key=lambda u: -(stats[u]["last_at"] or 0))
    lines = [head]
    used = len(head)
    for i, uid in enumerate(order):
        st = stats[uid]
        q = st["quota"]
        qtxt = "不限" if not q else f"{st['today']}/{q}"
        if st.get("setting") is None and q:
            qtxt += "(預設)"
        per = "、".join(f"{names.get(k, k)} {n}" for k, n in sorted(st["per_char"].items(), key=lambda x: -x[1]))
        last = f"<t:{int(st['last_at'])}:R>" if st["last_at"] else "從未"
        line = (f"• {_user_label(bot, uid)}｜額度 {qtxt}｜今天 {st['today']} 則｜累計 {per or '0'}｜最後 {last}")
        if used + len(line) + 1 > limit - 30:
            lines.append(f"…還有 {len(order) - i} 人沒列出")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def backup_retention_weeks(cfg) -> int:
    """備份最多會留幾週（每日備份 keep 份 × 間隔 ＋ 每週備份 keep_weekly 週），無條件進位；關閉備份回 0。"""
    import math
    from companion import backup as _backup
    b = _backup.settings(cfg)
    if not b["enabled"]:
        return 0
    days = b["keep"] * max(b["interval_h"], 1.0) / 24.0 + b["keep_weekly"] * 7
    return max(1, math.ceil(days / 7))


def forget_all_backup_note(cfg) -> str:
    try:
        w = backup_retention_weeks(cfg)
    except Exception:
        w = 5
    if not w:
        return "（目前沒有開自動備份，刪了就是刪了。）"
    return (f"注意：資料庫每天會自動備份，已經做好的備份裡還留著舊資料，"
            f"要等備份輪替掉才會真正消失，最多大約 {w} 週。")


def forget_all_scope_text() -> str:
    """/memory forget-all 的確認文字：誠實列出會刪與不會刪的範圍（與 MemoryStore.forget_all 一致）。"""
    return (
        "這會刪掉**我（這個角色）這邊**所有跟你有關的資料：\n"
        "• 記憶（含跟你說過哪些心事）、對你的整體印象、寫到你的日記\n"
        "• 我們的關係數值、暱稱與吵架紀錄\n"
        "• 你傳給我的訊息、私訊裡我回你的話（群組裡我的回覆沒辦法歸給單一人，會保留）\n"
        "• 排定要找你的事、提醒、工具與決策紀錄、我學到的你的作息、你貼過的圖\n"
        "不會刪：/settings 裡你自己設的時區、勿擾、生日、城市（要刪請到 /settings 清除），"
        "以及每日額度計數；其他角色的資料要到各自的 /memory forget-all 刪。")


def privacy_summary(cfg=None) -> str:
    """/privacy 顯示的摘要；完整版見 PRIVACY.md。"""
    try:
        w = backup_retention_weeks(cfg) if cfg is not None else 5
    except Exception:
        w = 5
    bk = f"備份最多保留約 {w} 週" if w else "目前沒有開自動備份"
    return (
        "**隱私與使用須知**（完整說明見專案的 PRIVACY.md）\n"
        "• 我是 AI 扮演的角色，不是真人。\n"
        "• 存了什麼：你的訊息、從對話整理的記憶、日記、關係數值、作息推估、你的設定，"
        f"存在架 bot 的人電腦上的 SQLite 檔（含明文）；{bk}。\n"
        "• 送去哪：回覆時會把相關對話與記憶送到 OpenRouter 和模型供應商處理。\n"
        "• 查看與刪除：`/memory list`、`/memory show`、`/memory forget`、`/memory forget-all`、"
        "`/memory rhythm`、`/settings`。\n"
        "• 未滿 18 歲不建議使用。\n"
        "• 我不能取代專業心理協助。緊急危險請撥 110（警察）或 119（消防救護）；"
        "想找人聊可以撥 1925 安心專線、1995 生命線、1980 張老師。")


def apply_reload(ctx, bot, new_cfg, chars: dict) -> None:
    """/admin reload：換上新的設定與人設，並把模組層級的行為設定（錯字開關、debounce 參數）重新套用。
    bot 啟動時建好的 Debouncer 有登記 follow_config，configure_behavior 會一併更新它的參數。"""
    from companion.runtime import configure_behavior
    ctx.cfg = new_cfg
    pipe = getattr(ctx, "pipeline", None)
    if pipe is not None and hasattr(pipe, "cfg"):
        pipe.cfg = new_cfg                       # pipeline 建立時存了一份 cfg 參考，要跟著換
    ctx.characters.clear()
    ctx.characters.update(chars)
    cid = getattr(bot, "char_id", None)
    if cid in chars:
        bot.char = chars[cid]
    configure_behavior(new_cfg)
    deb = getattr(bot, "debouncer", None)
    reconf = getattr(deb, "reconfigure", None)
    if callable(reconf):                         # 測試或外部傳進來、沒登記 follow_config 的也更新
        try:
            win = new_cfg.get("behavior").get("debounce_s", None)
            reconf(window_s=float(win) if win else None)
        except Exception:
            log.debug("debouncer reconfigure failed", exc_info=True)


def register(bot, ctx, char) -> None:
    tree = bot.tree
    cid = char.id

    def _book():
        from companion.reminders import ReminderBook
        return ReminderBook(ctx.db, ctx.clock)

    def is_owner(interaction) -> bool:
        return ctx.access.is_owner(interaction.user.id)

    async def owner_gate(interaction) -> bool:
        if is_owner(interaction):
            return True
        await _say(interaction, "這個指令只有管理員（bot owner）能用。")
        return False

    async def user_gate(interaction) -> bool:
        guild = getattr(interaction, "guild", None)
        gid = guild.id if guild else None
        if gid is not None and hasattr(ctx.access, "note_member"):
            ctx.access.note_member(gid, interaction.user.id,
                                   [r.id for r in (getattr(interaction.user, "roles", None) or [])])
        if ctx.access.user_allowed(interaction.user.id, gid):
            return True
        await _say(interaction, "你還不在名單裡，找管理員加你吧。")
        return False

    # ---------------- /settings ----------------
    @tree.command(name="settings", description="調整我主動找你的方式與你的稱呼")
    @app_commands.describe(proactive="是否允許我主動傳訊息", quiet_start="安靜時段開始 HH:MM",
                           quiet_end="安靜時段結束 HH:MM", timezone="你的時區，例如 Asia/Taipei",
                           call_me="希望我怎麼稱呼你",
                           birthday="你的生日 MM-DD（我會記得，當天祝福你；填「清除」可刪掉）",
                           media_reuse="是否允許我把你在伺服器貼的圖拿來傳給同伺服器的人（關閉會刪掉已存的）",
                           city="你住的城市，例如 台中、Tokyo（看那邊天氣、提醒你帶傘；填「清除」可刪掉）")
    async def settings(interaction: discord.Interaction, proactive: Optional[bool] = None,
                       quiet_start: Optional[str] = None, quiet_end: Optional[str] = None,
                       timezone: Optional[str] = None, call_me: Optional[str] = None,
                       media_reuse: Optional[bool] = None, birthday: Optional[str] = None,
                       city: Optional[str] = None):
        if not await user_gate(interaction):
            return
        uid = interaction.user.id
        city_note = ""
        if city is not None:
            key = f"city:{uid}"
            if city.strip() in ("", "清除", "clear", "none"):
                await ctx.db.execute("DELETE FROM kv WHERE key=?", (key,))
            else:
                try:
                    await interaction.response.defer(ephemeral=True)     # 查城市要連網，可能超過 3 秒
                except Exception:  # noqa: BLE001
                    pass
                from companion.state.weather import geocode
                g = await geocode(city)
                if g is None:
                    return await _say(interaction, "找不到這個城市（或暫時查不到），換個寫法試試，例如「台中」「Tokyo」。")
                import json as _json
                await ctx.db.execute("INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                                     (key, _json.dumps(g, ensure_ascii=False)))
                city_note = "（請確認是不是你那裡；不對的話換個寫法再設一次）"
        await ctx.db.execute("INSERT INTO user_settings(user_id) VALUES(?) ON CONFLICT(user_id) DO NOTHING", (uid,))
        updates: dict = {}
        if proactive is not None:
            updates["proactive_on"] = 1 if proactive else 0
        for col, val in (("quiet_start", quiet_start), ("quiet_end", quiet_end)):
            if val is not None:
                v = parse_hhmm(val)
                if v is None:
                    return await _say(interaction, f"{col} 格式要像 23:30")
                updates[col] = v
        if timezone is not None:
            if not valid_tz(timezone):
                return await _say(interaction, "時區不認得，請用像 Asia/Taipei 的格式")
            updates["timezone"] = timezone
        if call_me is not None:
            updates["call_me"] = call_me.strip()[:32]
        if birthday is not None:
            from companion.state.calendar import parse_birthday
            if birthday.strip() in ("", "清除", "clear", "none"):
                updates["birthday"] = None
            else:
                bd = parse_birthday(birthday)
                if bd is None:
                    return await _say(interaction, "生日格式要像 03-14（月-日）")
                updates["birthday"] = bd
        purged = 0
        if media_reuse is not None:
            updates["media_reuse"] = 1 if media_reuse else 0
            media_svc = getattr(ctx, "media", None)
            if not media_reuse and media_svc is not None:
                purged = await media_svc.purge_user(uid)
        if updates:
            sets = ", ".join(f"{k}=?" for k in updates)
            await ctx.db.execute(f"UPDATE user_settings SET {sets} WHERE user_id=?", (*updates.values(), uid))
        row = await ctx.db.fetchone("SELECT * FROM user_settings WHERE user_id=?", (uid,)) or {}
        qs, qe = ctx.cfg.behavior.quiet_hours_default
        await _say(interaction, (
            ("已更新。\n" if updates else "")
            + f"主動訊息：{'開' if row.get('proactive_on', 1) else '關'}\n"
            f"安靜時段：{row.get('quiet_start') or qs} ~ {row.get('quiet_end') or qe}\n"
            f"時區：{row.get('timezone') or ctx.cfg.behavior.timezone}\n"
            f"稱呼：{row.get('call_me') or '（未設定）'}\n"
            f"生日：{row.get('birthday') or '（未設定）'}\n"
            f"圖片再利用：{'開' if row.get('media_reuse', 1) != 0 else '關'}"
            + (f"（已刪除 {purged} 張）" if purged else "")
            + f"\n城市：{await _city_label(uid)}{city_note}"))

    async def _city_label(uid: int) -> str:
        raw = await ctx.db.fetchone("SELECT value FROM kv WHERE key=?", (f"city:{uid}",))
        if raw:
            import json as _json
            return _json.loads(raw["value"]).get("label") or "（已設定）"
        wcfg = ctx.cfg.get("weather")
        place = wcfg.get("place", "") if wcfg is not None else ""
        return f"（未設定{'，當作' + place if place else ''}）"

    # ---------------- /quota ----------------
    @tree.command(name="quota", description="查看你今天還能跟我們聊幾則")
    async def quota_cmd(interaction: discord.Interaction):
        if not await user_gate(interaction):
            return
        uid = interaction.user.id
        if not hasattr(ctx.access, "quota_for"):
            return await _say(interaction, "目前沒有額度限制。")
        q = ctx.access.quota_for(uid)
        used = await ctx.access.used_today(uid)
        if q <= 0:
            return await _say(interaction, f"你沒有每日額度限制。今天已經聊了 {used} 則。")
        left = max(0, q - used)
        await _say(interaction, f"今天的額度：{q} 則，已用 {used} 則，還剩 **{left}** 則（每天午夜重算，"
                                f"時區 {ctx.cfg.behavior.timezone}）。"
                                + ("\n今天用完了，明天再來找我們吧。" if left == 0 else ""))

    # ---------------- /memory ----------------
    memory = app_commands.Group(name="memory", description="查看或刪除我記得的事")

    @memory.command(name="list", description="列出我記得關於你的事")
    async def memory_list(interaction: discord.Interaction):
        if not await user_gate(interaction):
            return
        rows = await ctx.mem.list_memories(cid, interaction.user.id, 30)
        if not rows:
            return await _say(interaction, "目前沒有記下什麼。")
        await _say(interaction, "\n".join(f"`{r['id']}` {r['content']}" for r in rows))

    @memory.command(name="forget", description="忘掉某一條記憶")
    @app_commands.describe(memory_id="記憶編號（用 /memory list 看）")
    async def memory_forget(interaction: discord.Interaction, memory_id: int):
        if not await user_gate(interaction):
            return
        ok = await ctx.mem.forget(cid, interaction.user.id, memory_id)
        await _say(interaction, "忘掉了。" if ok else "找不到這個編號。")

    def _fmt_ts(ts) -> str:
        try:
            return f"<t:{int(ts)}:f>"
        except (TypeError, ValueError):
            return "?"

    @memory.command(name="show", description="查看某一條記憶的內容")
    @app_commands.describe(id="記憶編號（用 /memory list 看）")
    async def memory_show(interaction: discord.Interaction, id: int):
        if not await user_gate(interaction):
            return
        m = await ctx.mem.get_memory(cid, interaction.user.id, id, any_user=is_owner(interaction))
        if not m:
            return await _say(interaction, "找不到這個編號。")
        state = "（已被取代或移除）" if m.get("superseded_by") is not None else ""
        await _say(interaction, (
            f"`{m['id']}` {m['content']}{state}\n類別：{m.get('category')}　重要度：{m.get('importance')}　"
            f"敏感度：{m.get('sensitivity')}\n建立：{_fmt_ts(m.get('created_at'))}　來源：{m.get('source') or 'extract'}"))

    @memory.command(name="edit", description="改寫某一條記憶")
    @app_commands.describe(id="記憶編號", content="新的內容（200 字內）")
    async def memory_edit(interaction: discord.Interaction, id: int, content: str):
        if not await user_gate(interaction):
            return
        try:
            new_id = await ctx.mem.edit_memory(cid, interaction.user.id, id, content,
                                               any_user=is_owner(interaction))
        except ValueError as e:
            return await _say(interaction, str(e))
        if new_id is None:
            return await _say(interaction, "找不到這個編號（只能改自己的、還有效的記憶）。")
        await _say(interaction, f"改好了，新的編號是 `{new_id}`（舊版本保留在歷史裡）。")

    @memory.command(name="history", description="查看某一條記憶的修改歷史")
    @app_commands.describe(id="記憶編號")
    async def memory_history(interaction: discord.Interaction, id: int):
        if not await user_gate(interaction):
            return
        rows = await ctx.mem.memory_history(cid, interaction.user.id, id, any_user=is_owner(interaction))
        if not rows:
            return await _say(interaction, "沒有紀錄（編號不存在、不是你的，或沒被改過）。")
        await _say(interaction, "\n".join(
            f"{_fmt_ts(r['ts'])} **{r['action']}**（{r['source']}）"
            + (f" `{r['memory_id']}`：{str(r['old_content'] or '')[:60]} → {str(r['new_content'] or '')[:60]}"
               if r['new_content'] or r['old_content'] else f" `{r['memory_id']}`") for r in rows))

    @memory.command(name="forget-all", description="刪掉我這邊所有跟你有關的資料（記憶、對話、日記、關係）")
    async def memory_forget_all(interaction: discord.Interaction):
        if not await user_gate(interaction):
            return
        uid = interaction.user.id

        async def do():
            n = await ctx.mem.forget_all(cid, uid)
            rep = getattr(getattr(ctx.mem, "store", None), "last_forget_report", None) or {}
            p = getattr(ctx, "pipeline", None)
            if p is not None and hasattr(p, "_rhythm_drop_cache"):
                try:      # 作息推估在 pipeline 有記憶體快取，資料表刪了也要一起丟
                    p._rhythm_drop_cache(uid)
                except Exception:
                    log.debug("rhythm cache drop failed", exc_info=True)
            try:
                k = await _book().purge(cid, uid)
            except Exception:
                log.exception("reminder purge failed")
                k = 0
            reminders_txt = f"，取消了 {k} 個還沒到的提醒" if k else ""
            media_svc = getattr(ctx, "media", None)
            extra = ""
            if media_svc is not None:
                try:
                    k = await media_svc.purge_user(uid)
                    extra = f"，另刪除 {k} 張你貼過的圖" if k else ""
                except Exception:
                    log.exception("media purge failed")
            msgs = int(rep.get("messages") or 0)
            diaries = int(rep.get("diaries") or 0)
            more = (f"、{msgs} 則對話、{diaries} 篇日記" if (msgs or diaries) else "")
            return (f"已刪掉 {n} 條記憶{more}，以及對你的印象和關係{reminders_txt}{extra}。\n"
                    + forget_all_backup_note(ctx.cfg))
        await interaction.response.send_message(
            forget_all_scope_text() + "\n" + forget_all_backup_note(ctx.cfg) + "\n不能復原。確定嗎？",
            ephemeral=True, view=ConfirmView(uid, do))

    @tree.command(name="privacy", description="我存了你哪些資料、送去哪裡、怎麼刪（隱私與使用須知）")
    async def privacy_cmd(interaction: discord.Interaction):
        await _say(interaction, privacy_summary(ctx.cfg))

    @memory.command(name="rhythm", description="查看或清除我從訊息時間學到的你的作息")
    @app_commands.describe(action="查看（預設）、清除已學到的、不要再學、恢復學習")
    @app_commands.choices(action=[
        app_commands.Choice(name="查看", value="show"),
        app_commands.Choice(name="清除已學到的", value="clear"),
        app_commands.Choice(name="不要再學", value="off"),
        app_commands.Choice(name="恢復學習", value="on"),
    ])
    async def memory_rhythm(interaction: discord.Interaction, action: Optional[str] = None):
        """作息追蹤要透明：讓使用者自己看得到系統推估了什麼，也能清掉或關掉。"""
        if not await user_gate(interaction):
            return
        uid = interaction.user.id
        act = getattr(action, "value", action) or "show"
        p = getattr(ctx, "pipeline", None)
        if p is None or not hasattr(p, "rhythm_profile"):
            return await _say(interaction, "作息功能目前沒有開。")
        about = ("（只看你傳訊息的「時間」，不看內容；所有角色共用。用來決定主動找你的時段、"
                 "早安晚安的時間，私訊裡偶爾也會順口提到你今天特別晚睡或早起。伺服器裡不會提。）")
        if act == "clear":
            await p.rhythm_forget(uid)
            return await _say(interaction, "已清除學到的作息。之前的訊息時間不再拿來推估（訊息本身沒有刪），"
                                           "之後會從頭重新學。")
        if act == "off":
            await p.rhythm_set_off(uid, True)
            return await _say(interaction, "好，已清除學到的作息，之後也不會再學。想恢復可以用「恢復學習」。")
        if act == "on":
            await p.rhythm_set_off(uid, False)
            return await _say(interaction, "已恢復學習你的作息。" + about)
        prefs = await p.rhythm_prefs(uid)
        if prefs.get("off"):
            return await _say(interaction, "你已經關掉作息學習，目前沒有學到任何東西。" + about)
        from companion.state.user_rhythm import describe
        r = await p.rhythm_profile(uid, char=char, fresh=True)
        text = describe(r).replace("對方", "你")
        await _say(interaction, "我目前推估的你的作息：\n```\n" + text + "\n```\n" + about
                   + "\n不想被記的話，可以用 `/memory rhythm` 選「清除已學到的」或「不要再學」。")

    tree.add_command(memory)

    # ---------------- /remind ----------------
    remind = app_commands.Group(name="remind", description="查看或取消你請我記著的提醒")

    async def _my_reminders(uid: int):
        """(提醒, 這位使用者時區的現在)。時間一律用他自己的時區顯示。"""
        row = await ctx.db.fetchone("SELECT timezone FROM user_settings WHERE user_id=?", (uid,)) or {}
        sched = char.get("schedule")
        for name in (row.get("timezone"), sched.get("timezone") if sched is not None else None,
                     ctx.cfg.behavior.timezone):
            if name and valid_tz(name):
                return await _book().active(cid, uid), ctx.clock.local(name)
        return await _book().active(cid, uid), ctx.clock.local("Asia/Taipei")

    def _remind_line(r, now) -> str:
        from companion.reminders import when_label
        t = now.fromtimestamp(float(r["due_at"]), now.tzinfo)
        return f"{when_label(t, now, r['repeat'])} {r['text'] or '（叫你一聲）'}"

    @remind.command(name="list", description="列出我幫你記著的提醒")
    async def remind_list(interaction: discord.Interaction):
        if not await user_gate(interaction):
            return
        rows, now = await _my_reminders(interaction.user.id)
        if not rows:
            return await _say(interaction, "目前沒有。直接跟我說「明天三點提醒我繳費」就可以了。")
        in_guild = getattr(interaction, "guild", None) is not None
        await _say(interaction, "\n".join(
            f"`{r['id']}` {_remind_line(r, now)}"
            + ("" if (r["guild_id"] is not None) == in_guild else
               f"（在 <#{r['channel_id']}> 提醒）" if r["guild_id"] is not None else "（私訊提醒）") for r in rows)
            + "\n取消用 `/remind cancel`，或直接跟我說。")

    @remind.command(name="cancel", description="取消一個提醒")
    @app_commands.describe(reminder_id="提醒編號（用 /remind list 看）")
    async def remind_cancel(interaction: discord.Interaction, reminder_id: int):
        if not await user_gate(interaction):
            return
        r = await _book().cancel(cid, interaction.user.id, reminder_id)
        if r is None:
            return await _say(interaction, "找不到這個編號（只能取消自己的、還沒到的提醒）。")
        _rows, now = await _my_reminders(interaction.user.id)
        await _say(interaction, f"取消了：{_remind_line(r, now)}")

    @remind_cancel.autocomplete("reminder_id")
    async def remind_cancel_choices(interaction: discord.Interaction, current: str):
        gid = interaction.guild.id if getattr(interaction, "guild", None) else None
        if not ctx.access.user_allowed(interaction.user.id, gid):
            return []
        rows, now = await _my_reminders(interaction.user.id)
        return [app_commands.Choice(name=_remind_line(r, now)[:100], value=r["id"]) for r in rows
                if not current or str(current) in str(r["id"]) or str(current) in r["text"]][:25]

    tree.add_command(remind)

    # ---------------- /media（owner） ----------------
    media_grp = app_commands.Group(name="media", description="圖庫管理（owner 專用）")

    def _media_svc():
        return getattr(ctx, "media", None)

    @media_grp.command(name="list", description="列出使用者圖庫（最新 20 筆）")
    async def media_list(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        svc = _media_svc()
        if svc is None:
            return await _say(interaction, "媒體功能沒有啟用。")
        rows = await svc.list_items(20)
        await _say(interaction, "\n".join(
            f"`{r['id']}` [{r['category']}] {str(r['description'])[:40]} · 上傳者 {r['uploader_id']} · 用過 {r['use_count']} 次"
            for r in rows) or "（空）")

    @media_grp.command(name="remove", description="移除一張圖")
    @app_commands.describe(media_id="圖片編號（用 /media list 看）")
    async def media_remove(interaction: discord.Interaction, media_id: int):
        if not await owner_gate(interaction):
            return
        svc = _media_svc()
        ok = bool(svc) and await svc.remove(media_id)
        await _say(interaction, "已移除。" if ok else "找不到這個編號。")

    @media_grp.command(name="purge-user", description="刪除某位使用者貼的所有圖")
    async def media_purge_user(interaction: discord.Interaction, user: discord.User):
        if not await owner_gate(interaction):
            return
        svc = _media_svc()
        n = await svc.purge_user(user.id) if svc else 0
        await _say(interaction, f"已刪除 {n} 張。")

    tree.add_command(media_grp)

    # ---------------- /allow ----------------
    allow = app_commands.Group(name="allow", description="管理白名單（owner 專用）")
    allow_user = app_commands.Group(name="user", description="使用者白名單", parent=allow)
    allow_guild = app_commands.Group(name="guild", description="伺服器白名單", parent=allow)

    def _quota_label(q) -> str:
        return "不限" if not q else f"{q} 則/天"

    @allow_user.command(name="add", description="加入使用者（可順便設每日對話額度）")
    @app_commands.describe(quota="每天最多幾則（0 = 不限；不填 = 用預設 access.default_daily_quota）")
    async def allow_user_add(interaction: discord.Interaction, user: discord.User,
                             quota: Optional[app_commands.Range[int, 0, 100000]] = None):
        if not await owner_gate(interaction):
            return
        if quota is not None:
            await ctx.access.add_user(user.id, quota)
        else:
            await ctx.access.add_user(user.id)
        qf = getattr(ctx.access, "quota_for", None)
        extra = f"，每日額度：{_quota_label(qf(user.id))}" if qf else ""
        await _say(interaction, f"已加入 <@{user.id}>（{user.id}）{extra}")

    @allow_user.command(name="quota", description="設定使用者每日對話額度")
    @app_commands.describe(quota="每天最多幾則（0 = 不限；-1 = 改回預設）")
    async def allow_user_quota(interaction: discord.Interaction, user: discord.User,
                               quota: app_commands.Range[int, -1, 100000]):
        if not await owner_gate(interaction):
            return
        setq = getattr(ctx.access, "set_quota", None)
        if setq is None:
            return await _say(interaction, "這個版本不支援額度。")
        if ctx.access.is_owner(user.id):
            return await _say(interaction, "owner 永遠不限額度。")
        ok = await setq(user.id, None if quota < 0 else quota)
        if not ok:
            return await _say(interaction, f"<@{user.id}> 不在使用者白名單裡（身分組放行的人用預設額度），"
                                           "先用 /allow user add 加入。")
        used = await ctx.access.used_today(user.id)
        await _say(interaction, f"<@{user.id}> 每日額度：{_quota_label(ctx.access.quota_for(user.id))}"
                                f"{'（預設）' if quota < 0 else ''}，今天已用 {used} 則。")

    @allow_user.command(name="remove", description="移除使用者")
    async def allow_user_remove(interaction: discord.Interaction, user: discord.User):
        if not await owner_gate(interaction):
            return
        await ctx.access.remove_user(user.id)
        await _say(interaction, f"已移除 {user.id}")

    @allow_user.command(name="list", description="列出使用者白名單、額度與對話數量")
    async def allow_user_list(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        us = sorted(ctx.access.list_users())
        stats_fn = getattr(ctx.access, "user_stats", None)
        if stats_fn is None:
            return await _say(interaction, "使用者白名單：" + (", ".join(map(str, us)) or "（空，只有 owner）"))
        await _say(interaction, await format_user_list(ctx, bot, us))

    def _gid(interaction, guild_id: Optional[str]) -> Optional[int]:
        if guild_id and guild_id.strip().isdigit():
            return int(guild_id.strip())
        return interaction.guild.id if getattr(interaction, "guild", None) else None

    @allow_guild.command(name="add", description="加入伺服器（預設為目前這個）")
    async def allow_guild_add(interaction: discord.Interaction, guild_id: Optional[str] = None):
        if not await owner_gate(interaction):
            return
        g = _gid(interaction, guild_id)
        if g is None:
            return await _say(interaction, "請給 guild_id，或在伺服器內執行。")
        await ctx.access.add_guild(g)
        await _say(interaction, f"已加入伺服器 {g}")

    @allow_guild.command(name="remove", description="移除伺服器（預設為目前這個）")
    async def allow_guild_remove(interaction: discord.Interaction, guild_id: Optional[str] = None):
        if not await owner_gate(interaction):
            return
        g = _gid(interaction, guild_id)
        if g is None:
            return await _say(interaction, "請給 guild_id，或在伺服器內執行。")
        await ctx.access.remove_guild(g)
        await _say(interaction, f"已移除伺服器 {g}")

    @allow_guild.command(name="list", description="列出伺服器白名單")
    async def allow_guild_list(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        gs = sorted(ctx.access.list_guilds())
        await _say(interaction, "伺服器白名單：" + (", ".join(map(str, gs)) or "（空）"))

    allow_role = app_commands.Group(name="role", description="身分組白名單（只在白名單伺服器有效，DM 不適用）",
                                    parent=allow)

    @allow_role.command(name="add", description="加入身分組（有這個身分組的人在白名單伺服器裡可以跟我聊）")
    async def allow_role_add(interaction: discord.Interaction, role: discord.Role):
        if not await owner_gate(interaction):
            return
        await ctx.access.add_role(role.id)
        await _say(interaction, f"已加入身分組 {role.name}（{role.id}）。成員下一次說話起生效。")

    @allow_role.command(name="remove", description="移除身分組")
    async def allow_role_remove(interaction: discord.Interaction, role: discord.Role):
        if not await owner_gate(interaction):
            return
        await ctx.access.remove_role(role.id)
        await _say(interaction, f"已移除身分組 {role.name}（{role.id}）")

    @allow_role.command(name="list", description="列出身分組白名單")
    async def allow_role_list(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        rs = sorted(ctx.access.list_roles())
        await _say(interaction, "身分組白名單：" + (", ".join(map(str, rs)) or "（空）"))

    tree.add_command(allow)

    # ---------------- /admin ----------------
    admin = app_commands.Group(name="admin", description="管理（owner 專用）")
    admin_channel = app_commands.Group(name="channel", description="插話頻道", parent=admin)

    async def _set_chime(interaction, allowed: bool):
        if not await owner_gate(interaction):
            return
        if not getattr(interaction, "guild", None):
            return await _say(interaction, "要在伺服器頻道裡執行。")
        await ctx.db.execute(
            "INSERT INTO channel_config(guild_id, channel_id, chime_in_allowed) VALUES(?,?,?) "
            "ON CONFLICT(guild_id, channel_id) DO UPDATE SET chime_in_allowed=excluded.chime_in_allowed",
            (interaction.guild.id, interaction.channel.id, 1 if allowed else 0))
        await _say(interaction, "這個頻道我可以偶爾插話了。" if allowed else "這個頻道我不會主動插話。")

    @admin_channel.command(name="allow", description="允許在目前頻道插話")
    async def admin_channel_allow(interaction: discord.Interaction):
        await _set_chime(interaction, True)

    @admin_channel.command(name="deny", description="禁止在目前頻道插話")
    async def admin_channel_deny(interaction: discord.Interaction):
        await _set_chime(interaction, False)

    @admin.command(name="reload", description="重新載入人設與設定")
    async def admin_reload(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        try:
            from companion import config as config_mod
            new_cfg = config_mod.load_config()
            chars = config_mod.load_characters(new_cfg)
        except Exception as e:
            log.exception("reload failed")
            return await _say(interaction, f"重載失敗：{e}")
        apply_reload(ctx, bot, new_cfg, chars)
        await _say(interaction, f"已重載，角色：{', '.join(chars)}")

    @admin.command(name="pause", description="暫停/恢復回應（切換）")
    async def admin_pause(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        ctx.paused = not bool(getattr(ctx, "paused", False))
        await ctx.db.execute("INSERT INTO kv(key,value) VALUES('paused',?) "
                             "ON CONFLICT(key) DO UPDATE SET value=excluded.value", ("1" if ctx.paused else "0",))
        await _say(interaction, "已暫停，所有角色先不回應。" if ctx.paused else "恢復運作。")

    admin_backup = app_commands.Group(name="backup", description="資料庫備份", parent=admin)

    @admin_backup.command(name="now", description="立刻備份資料庫")
    async def admin_backup_now(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        from companion import backup as _backup
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            path = await _backup.backup_now(ctx.cfg)
            import os as _os
            await interaction.followup.send(
                f"備份完成：`{_os.path.basename(path)}`（{_os.path.getsize(path) / 1024:.0f} KB）", ephemeral=True)
        except Exception as e:
            log.exception("manual backup failed")
            await interaction.followup.send(f"備份失敗：{e}", ephemeral=True)

    @admin_backup.command(name="list", description="列出現有備份")
    async def admin_backup_list(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        from companion import backup as _backup
        items = _backup.list_backups(_backup.backup_dir(ctx.cfg))
        if not items:
            return await _say(interaction, "還沒有備份。")
        await _say(interaction, "\n".join(
            f"`{b['name']}` {b['size'] / 1024:.0f} KB" for b in items[:15]) + "\n備份含明文聊天紀錄，記得定期搬離主機。")

    @admin.command(name="tension", description="查看/設定我跟某人的緊繃度 0~1（測試吵架用，owner 專用）")
    @app_commands.describe(user="對象", value="0~1；不填 = 只查看，0 = 和好")
    async def admin_tension(interaction: discord.Interaction, user: discord.User, value: Optional[float] = None):
        if not await owner_gate(interaction):
            return
        eng = getattr(ctx, "tension", None)
        if eng is None:
            return await _say(interaction, "吵架功能沒有啟用（behavior.quarrel_enabled）。")
        if value is not None:
            await eng.set(char, user.id, value)
        t = await eng.current(char, user.id)
        await _say(interaction, f"{cid} 對 {user.id} 的 tension = {t:.2f}" + ("（已設定）" if value is not None else ""))

    tree.add_command(admin)

    # ---------------- /debug ----------------
    debug = app_commands.Group(name="debug", description="除錯（owner 專用）")

    @debug.command(name="state", description="查看角色數值")
    async def debug_state(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        st = await ctx.state.get(char)
        rel = await ctx.rel.get(cid, interaction.user.id)
        act = await ctx.sched.current_activity(char)
        await _say(interaction, (
            f"**{cid}** 活動={act.name}（{act.label}） presence={act.presence}\n"
            f"mood={st.mood:.2f} energy={st.energy:.2f} social={st.social:.2f}\n"
            f"你們：affection={rel.affection:.1f} trust={rel.trust:.1f} familiarity={rel.familiarity:.1f} "
            f"longing={rel.longing:.2f} stage={rel.stage} msgs={rel.msg_count}"))

    @debug.command(name="about", description="全部數值、預估與圖表（預設看你自己跟角色的關係）")
    @app_commands.describe(user="要看哪位使用者跟角色的關係（預設是你）")
    async def debug_about(interaction: discord.Interaction, user: Optional[discord.User] = None):
        if not await owner_gate(interaction):
            return
        import io as _io
        from companion import debug_report
        await interaction.response.defer(ephemeral=True, thinking=True)
        uid = (user or interaction.user).id
        try:
            data = await debug_report.collect(ctx, char, uid)
            text = debug_report.render_text(data)
            png = await asyncio.to_thread(debug_report.render_chart, data)
        except Exception as e:  # noqa: BLE001
            log.exception("debug about failed")
            return await interaction.followup.send(f"產生報告失敗：{e}", ephemeral=True)
        embed = discord.Embed(description=text[:4000], color=0x338CED)
        embed.set_image(url="attachment://about.png")
        await interaction.followup.send(embed=embed, file=discord.File(_io.BytesIO(png), filename="about.png"),
                                        ephemeral=True)

    @debug.command(name="tools", description="最近的 pyeval 紀錄")
    async def debug_tools(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        rows = await ctx.db.fetchall(
            "SELECT * FROM tool_log WHERE character_id=? ORDER BY id DESC LIMIT 5", (cid,))
        if not rows:
            return await _say(interaction, "沒有紀錄。")
        await _say(interaction, "\n\n".join(
            f"#{r['id']} {r['duration_ms']}ms\n```py\n{str(r['code'])[:200]}\n```→ {str(r['output'])[:150]}"
            for r in rows))

    @debug.command(name="timing", description="最近 10 次回覆時機決定")
    async def debug_timing(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        import json as _json
        rows = await ctx.db.fetchall(
            "SELECT ts, user_id, detail_json FROM decision_log WHERE character_id=? AND decision='timing' "
            "ORDER BY id DESC LIMIT 10", (cid,))
        if not rows:
            return await _say(interaction, "沒有紀錄。")
        lines = []
        for r in rows:
            try:
                d = _json.loads(r["detail_json"] or "{}")
            except Exception:
                d = {}
            dl = d.get("delay")
            lines.append(f"<t:{int(r['ts'])}:T> u{r['user_id']} {d.get('mode')} "
                         f"{'-' if dl is None else f'{float(dl):.0f}s'}"
                         f"{' forced=' + d['forced'] if d.get('forced') else ''}"
                         f"{' ack=' + d['ack'] if d.get('ack') else ''} {','.join(d.get('reasons') or [])}")
        await _say(interaction, "\n".join(lines))

    @debug.command(name="cost", description="今天的花費")
    async def debug_cost(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        tz = ctx.cfg.behavior.timezone
        midnight = ctx.clock.local(tz).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        rows = await ctx.db.fetchall(
            "SELECT purpose, COUNT(*) n, SUM(cost) c, SUM(prompt_tokens) p, SUM(completion_tokens) o "
            "FROM usage_log WHERE ts>=? GROUP BY purpose ORDER BY c DESC", (midnight,))
        total = sum((r["c"] or 0) for r in rows)
        lines = [f"{r['purpose']}: ${(r['c'] or 0):.4f}（{r['n']} 次，in {r['p'] or 0}/out {r['o'] or 0}）" for r in rows]
        budget = ctx.cfg.budget.daily_budget_usd
        await _say(interaction, f"今日合計 ${total:.4f} / 預算 ${budget}\n" + ("\n".join(lines) or "（無）"))

    @debug.command(name="tension", description="查看我跟你的緊繃度（吵架張力）")
    async def debug_tension(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        eng = getattr(ctx, "tension", None)
        if eng is None:
            return await _say(interaction, "吵架功能沒有啟用（behavior.quarrel_enabled）。")
        from companion.state import quarrel as _q
        t = await eng.current(char, interaction.user.id)
        await _say(interaction, (
            f"tension={t:.2f} grudge={_q.grudge_of(char):.2f} "
            f"半衰期≈{_q.half_life_hours(_q.grudge_of(char)):.0f}h\n{_q.describe_tension(t) or '（沒有在氣）'}"))

    @debug.command(name="arc", description="目前的生活劇情弧")
    async def debug_arc(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        arcs = getattr(ctx, "arcs", None)
        if arcs is None:
            return await _say(interaction, "劇情弧沒有啟用（behavior.arcs_enabled）。")
        a = await arcs.current_arc(char)
        if not a:
            return await _say(interaction, "目前沒有進行中的劇情弧。")
        await _say(interaction, f"{a['arc_id']}：{a['text']}\n階段 {a['phase_idx'] + 1}：{a['phase_text']}"
                                f"（第 {a['day_index'] + 1}/{a['total_days']} 天）")

    # ---------------- 開發者指令（實作在 dev_tools.py）----------------
    from companion import dev_tools as dt

    def _char():
        return (getattr(ctx, "characters", None) or {}).get(cid, char)      # /admin reload 之後用新的設定

    async def _run(interaction, make):
        """owner 檢查 + 出錯時把原因講出來。make() 回傳文字或 coroutine。"""
        if not await owner_gate(interaction):
            return
        try:
            out = make()
            out = await out if asyncio.iscoroutine(out) else out
        except Exception as e:  # noqa: BLE001
            log.exception("dev command failed")
            out = f"失敗：{type(e).__name__}: {e}"
        await _say(interaction, out)

    @debug.command(name="weather", description="目前抓到的真實天氣")
    async def debug_weather(interaction: discord.Interaction):
        await _run(interaction, lambda: dt.weather_full(ctx, interaction.user.id))

    @debug.command(name="news", description="角色最近看到的新聞標題")
    async def debug_news(interaction: discord.Interaction):
        await _run(interaction, lambda: dt.news_text(ctx, _char()))

    @debug.command(name="crossover", description="接下來幾天的角色交集（所有角色）")
    @app_commands.describe(days="看幾天（1~7，預設 3）")
    async def debug_crossover(interaction: discord.Interaction, days: Optional[int] = 3):
        await _run(interaction, lambda: dt.crossover_text(ctx, days or 3))

    @debug.command(name="secrets", description="心事說到哪了、下一段要多熟")
    @app_commands.describe(user="看角色對誰的進度（預設是你）")
    async def debug_secrets(interaction: discord.Interaction, user: Optional[discord.User] = None):
        await _run(interaction, lambda: dt.secrets_text(ctx, _char(), (user or interaction.user).id))

    @debug.command(name="care", description="最近兩週的聊天習慣，會不會觸發溫和關心")
    @app_commands.describe(user="看誰（預設是你）")
    async def debug_care(interaction: discord.Interaction, user: Optional[discord.User] = None):
        await _run(interaction, lambda: dt.care_text(ctx, _char(), (user or interaction.user).id))

    @debug.command(name="log", description="最近的決定：為什麼回、為什麼不回、觸發了什麼")
    @app_commands.describe(count="幾筆（1~30，預設 15）", user="只看某個人")
    async def debug_log(interaction: discord.Interaction, count: Optional[int] = 15, user: Optional[discord.User] = None):
        await _run(interaction, lambda: dt.log_text(ctx, _char(), count or 15, user.id if user else None))

    @debug.command(name="human", description="更像真人的那些行為：猶豫、漏看、學你說話、作息、記憶模糊、主見")
    @app_commands.describe(part="看哪一項", user="看角色對誰（預設是你）")
    @app_commands.choices(part=[app_commands.Choice(name=v, value=k) for k, v in dt.HUMAN_PARTS.items()])
    async def debug_human(interaction: discord.Interaction, part: str, user: Optional[discord.User] = None):
        await _run(interaction, lambda: dt.human_text(ctx, _char(), (user or interaction.user).id, part))

    @debug.command(name="prompt", description="上一次回你時，實際送給模型的完整內容")
    async def debug_prompt(interaction: discord.Interaction):
        if not await owner_gate(interaction):
            return
        import io as _io
        text = dt.prompt_text(ctx, _char(), interaction.user.id)
        if not text:
            return await _say(interaction, "這次開機後我還沒回過你，沒有東西可看。")
        await interaction.response.send_message(
            "只有你看得到。裡面有你們的對話和記憶，別轉傳。", ephemeral=True,
            file=discord.File(_io.BytesIO(text.encode("utf-8")), filename=f"prompt_{cid}.txt"))

    tree.add_command(debug)

    # ---------------- /dev ----------------
    dev = app_commands.Group(name="dev", description="測試用：改數值、觸發行為（owner 專用）")

    @dev.command(name="rel", description="改關係數值（好感/信任/熟悉 0~100，想念 0~1）")
    @app_commands.describe(key="哪個數值", value="新的值", user="改角色跟誰的關係（預設是你）")
    @app_commands.choices(key=[app_commands.Choice(name=v[0], value=k) for k, v in dt.REL_KEYS.items()])
    async def dev_rel(interaction: discord.Interaction, key: str, value: float, user: Optional[discord.User] = None):
        await _run(interaction, lambda: dt.set_rel(ctx, _char(), (user or interaction.user).id, key, value))

    @dev.command(name="human", description="下一次一定觸發：猶豫、收回、錯字改法或漏看")
    @app_commands.describe(kind="觸發哪一種", user="對誰（預設是你）")
    @app_commands.choices(kind=[app_commands.Choice(name=v, value=k) for k, v in dt.HUMAN_FORCE.items()])
    async def dev_human(interaction: discord.Interaction, kind: str, user: Optional[discord.User] = None):
        await _run(interaction, lambda: dt.force_human(ctx, _char(), (user or interaction.user).id, kind))

    @dev.command(name="state", description="改角色狀態（心情 -1~1，其他 0~1）")
    @app_commands.describe(key="哪個狀態", value="新的值")
    @app_commands.choices(key=[app_commands.Choice(name=v, value=k) for k, v in dt.STATE_ZH.items()])
    async def dev_state(interaction: discord.Interaction, key: str, value: float):
        await _run(interaction, lambda: dt.set_state(ctx, _char(), key, value))

    @dev.command(name="event", description="讓一件生活事件或角色交集現在就發生")
    @app_commands.describe(event="打字搜尋；選單沒跳出來的話，直接打關鍵字送出也行", hours="持續幾小時（預設 2）")
    async def dev_event(interaction: discord.Interaction, event: str, hours: Optional[float] = 2.0):
        await _run(interaction, lambda: dt.force_event(ctx, _char(), event, hours or 2.0))

    @dev_event.autocomplete("event")
    async def dev_event_ac(interaction: discord.Interaction, current: str):
        if not is_owner(interaction):
            return []
        return [app_commands.Choice(name=t[:100], value=i[:100]) for i, t in dt.search_events(ctx, _char(), current)]

    @dev.command(name="trigger", description="下一則訊息一定觸發某個行為（跳過機率和冷卻）")
    @app_commands.describe(what="哪個行為")
    @app_commands.choices(what=[app_commands.Choice(name=v, value=k) for k, v in dt.TRIGGERS.items()])
    async def dev_trigger(interaction: discord.Interaction, what: str):
        async def go():
            if what == "weather":
                wx, _city = await ctx.pipeline._rain_source(interaction.user.id)
                if wx is None or not wx.rain_soon(ctx.clock.now()):
                    return "你那邊現在沒下雨，也沒有快下雨（或還不知道天氣），這個觸發不了。"
            if what == "secret":
                rel = await ctx.rel.get(cid, interaction.user.id)
                if all(s["told_at"] for s in await ctx.pipeline.secret_progress(_char(), interaction.user.id, rel)):
                    return "心事都說完了（或這個角色沒寫心事）。要重來用 /dev secret-reset。"
            ctx.pipeline.force_life(cid, interaction.user.id, what)
            if what == "jealous":
                return "好。到我可以插話的頻道（/admin channel allow），叫別的角色說句話，我就會酸一下。"
            out = (f"好。下一次回你私訊時會觸發「{dt.TRIGGERS[what]}」。"
                   "你在講難過的事、我們在吵架、或要查資料時會先跳過，留到之後那則。")
            act = await ctx.sched.current_activity(_char())
            if act.name == "sleep":
                out += f"\n{_char().get('name', cid)}現在在睡覺，會在睡醒回你的那則觸發。"
            return out
        await _run(interaction, go)

    @dev.command(name="proactive", description="現在就主動私訊你一則")
    @app_commands.describe(kind="類型")
    @app_commands.choices(kind=[app_commands.Choice(name=n, value=v) for n, v in (
        ("分享生活", "share_life"), ("想你", "miss_you"), ("早安", "good_morning"), ("晚安", "good_night"),
        ("追問之前的事", "follow_up"))])
    async def dev_proactive(interaction: discord.Interaction, kind: str):
        def go():
            uid = interaction.user.id
            bot._spawn(ctx.pipeline.proactive(_char(), uid, kind, bot.make_dm_sender(uid)))
            return "好，等一下看私訊。沒收到就用 /debug log 看原因。"
        await _run(interaction, go)

    @dev.command(name="secret-reset", description="當作還沒說過任何心事")
    @app_commands.describe(user="對誰（預設是你）")
    async def dev_secret_reset(interaction: discord.Interaction, user: Optional[discord.User] = None):
        await _run(interaction, lambda: dt.reset_secrets(ctx, _char(), (user or interaction.user).id))

    tree.add_command(dev)
