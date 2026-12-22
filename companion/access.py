from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)


def parse_allow_users(raw) -> list[tuple[int, int | None]]:
    """config `access.allow_users` → [(user_id, quota)]，quota=None 表示「用預設額度」。

    接受三種寫法（可混用）：
      - 清單：`[123, 456]`                       → 用預設額度
      - 對照表：`{123: 50, 456: 0}`               → 每天 50 則；0 或 null = 不限
      - 清單項目為字典：`[{id: 123, quota: 50}]` 或 `[{123: 50}]`
    無法解析的項目略過。
    """
    out: list[tuple[int, int | None]] = []

    def q(v):
        if v is None:
            return 0                       # 對照表裡寫 null = 不限
        try:
            return max(0, int(v))
        except (TypeError, ValueError):
            return None

    def add(uid, quota):
        try:
            out.append((int(str(uid).strip()), quota))
        except (TypeError, ValueError):
            log.warning("access.allow_users: 無法解析的使用者 ID %r", uid)

    if raw is None:
        return out
    if hasattr(raw, "raw"):
        raw = raw.raw()
    if isinstance(raw, dict):
        for k, v in raw.items():
            add(k, q(v))
        return out
    if isinstance(raw, (str, int)):
        raw = [raw]
    for item in raw or []:
        if hasattr(item, "raw"):
            item = item.raw()
        if isinstance(item, dict):
            if "id" in item:
                add(item["id"], q(item["quota"]) if "quota" in item else None)
            else:
                for k, v in item.items():
                    add(k, q(v))
        else:
            add(item, None)
    return out


class Access:
    """白名單。

    - 使用者白名單（allow_users）：DM 與所有白名單伺服器都有效。
    - 伺服器白名單（allow_guilds）：伺服器裡要「伺服器在名單 + 人被允許」才會觸發。
    - 身分組白名單（allow_roles）：只在白名單伺服器裡有效（DM 不適用）。成員身上有任一身分組
      就視同白名單使用者。身分組資訊來自 Discord 訊息／互動事件，由 note_member() 記在記憶體裡，
      每次那個人說話就更新一次（被拔掉身分組，下一則訊息起就失效）。
    """

    def __init__(self, cfg, db, owner_id: int, clock=None):
        self.cfg = cfg
        self.db = db
        self.clock = clock                 # 選用；沒有就用系統時間（只用來決定「今天」是哪一天）
        self.owner_id = int(owner_id or 0)
        self._quota: dict[int, int | None] = {}        # allow_users.daily_quota（None = 用預設）
        self._usage: dict[int, dict] = {}              # user_id → {"day", "n", "ids": set, "noticed": set}
        self._ulock = asyncio.Lock()
        self._users: set[int] = set()
        self._guilds: set[int] = set()
        self._roles: set[int] = set()
        self._role_members: dict[int, set[int]] = {}   # guild_id → 目前持有允許身分組的 user_id

    async def _seed(self, key: str, table: str, col: str, ids: list[int], quotas: dict | None = None) -> None:
        """config 初始名單只在「第一次看到該 id」時寫入，之後 owner 移除的不會被復活。
        額度（quotas）也只在第一次寫入時套用；之後以 /allow user quota 改的為準。"""
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        seen = set(json.loads(row["value"])) if row else set()
        new = [int(i) for i in ids if int(i) not in seen]
        for i in new:
            await self.db.execute(f"INSERT OR IGNORE INTO {table}({col}) VALUES(?)", (i,))
            if quotas and i in quotas:
                try:
                    await self.db.execute(f"UPDATE {table} SET daily_quota=? WHERE {col}=?", (int(quotas[i]), i))
                except Exception:
                    log.warning("could not seed daily_quota for %s (DB not migrated?)", i)
        if new:
            await self.db.execute(
                "INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(sorted(seen | set(new)))))

    async def load(self) -> None:
        a = self.cfg.get("access")
        raw = a.raw() if a is not None else {}
        roles = list(raw.get("allow_roles") or []) + list(raw.get("allow_rule") or [])  # allow_rule：容錯別名
        users = parse_allow_users(raw.get("allow_users"))
        await self._seed("seeded_users", "allow_users", "user_id", [u for u, _ in users],
                         quotas={u: qv for u, qv in users if qv is not None})
        await self._seed("seeded_guilds", "allow_guilds", "guild_id", raw.get("allow_guilds") or [])
        await self._seed("seeded_roles", "allow_roles", "role_id", roles)
        self._users = {r["user_id"] for r in await self.db.fetchall("SELECT user_id FROM allow_users")}
        self._guilds = {r["guild_id"] for r in await self.db.fetchall("SELECT guild_id FROM allow_guilds")}
        self._roles = {r["role_id"] for r in await self.db.fetchall("SELECT role_id FROM allow_roles")}
        await self._load_quotas()

    async def _load_quotas(self) -> None:
        try:
            rows = await self.db.fetchall("SELECT user_id, daily_quota FROM allow_users")
        except Exception:      # 舊資料庫還沒有 daily_quota 欄位（v7 migration 前）
            log.debug("allow_users.daily_quota unavailable", exc_info=True)
            rows = []
        self._quota = {int(r["user_id"]): (None if r.get("daily_quota") is None else int(r["daily_quota"]))
                       for r in rows}

    # ---------- 判斷 ----------
    def is_owner(self, user_id: int) -> bool:
        return self.owner_id != 0 and int(user_id) == self.owner_id

    def note_member(self, guild_id: int | None, user_id: int, role_ids) -> None:
        """看到某伺服器成員（訊息/互動）時呼叫，記錄他現在是否持有允許的身分組。"""
        if guild_id is None:
            return
        gid, uid = int(guild_id), int(user_id)
        has = bool(self._roles) and any(int(r) in self._roles for r in (role_ids or []))
        members = self._role_members.setdefault(gid, set())
        if has:
            members.add(uid)
        else:
            members.discard(uid)

    def user_allowed(self, user_id: int, guild_id: int | None = None) -> bool:
        """guild_id 給了才會把身分組算進去（DM／不分伺服器的情境只看使用者白名單）。"""
        uid = int(user_id)
        if self.is_owner(uid) or uid in self._users:
            return True
        if guild_id is None:
            return False
        gid = int(guild_id)
        return gid in self._guilds and uid in self._role_members.get(gid, ())

    def guild_allowed(self, guild_id: int) -> bool:
        return int(guild_id) in self._guilds

    def may_trigger(self, user_id: int, guild_id: int | None) -> bool:
        if guild_id is None:
            return self.user_allowed(user_id)
        return self.guild_allowed(guild_id) and self.user_allowed(user_id, guild_id)

    # ---------- 管理 ----------
    async def add_user(self, uid, quota: int | None = None) -> None:
        """quota：None = 不變（新加入者用預設）；0 = 不限；>0 = 每天幾則。"""
        uid = int(uid)
        await self.db.execute("INSERT OR IGNORE INTO allow_users(user_id) VALUES(?)", (uid,))
        self._users.add(uid)
        self._quota.setdefault(uid, None)
        if quota is not None:
            await self.set_quota(uid, quota)

    async def remove_user(self, uid) -> None:
        uid = int(uid)
        await self.db.execute("DELETE FROM allow_users WHERE user_id=?", (uid,))
        self._users.discard(uid)
        self._quota.pop(uid, None)

    async def add_guild(self, gid) -> None:
        gid = int(gid)
        await self.db.execute("INSERT OR IGNORE INTO allow_guilds(guild_id) VALUES(?)", (gid,))
        self._guilds.add(gid)

    async def remove_guild(self, gid) -> None:
        gid = int(gid)
        await self.db.execute("DELETE FROM allow_guilds WHERE guild_id=?", (gid,))
        self._guilds.discard(gid)

    async def add_role(self, rid) -> None:
        rid = int(rid)
        await self.db.execute("INSERT OR IGNORE INTO allow_roles(role_id) VALUES(?)", (rid,))
        self._roles.add(rid)

    async def remove_role(self, rid) -> None:
        rid = int(rid)
        await self.db.execute("DELETE FROM allow_roles WHERE role_id=?", (rid,))
        self._roles.discard(rid)
        self._role_members.clear()       # 誰還有其他允許身分組不確定 → 全部等下一則訊息重新判斷

    def list_users(self) -> list[int]:
        return sorted(self._users)

    def list_guilds(self) -> list[int]:
        return sorted(self._guilds)

    def list_roles(self) -> list[int]:
        return sorted(self._roles)

    # ---------- 每日對話額度 ----------
    # 「對話數量」= 使用者今天（cfg.behavior.timezone 的本地日，午夜歸零）傳給任一角色、而且真的會讓角色處理的
    # 訊息數：私訊、或在伺服器裡 @/回覆/叫到角色名字的訊息（bot.handle_message 排進佇列那一刻計數）。
    # 同一則訊息同時叫到兩個角色只算一次（以 Discord 訊息 id 去重）。單純在插話頻道聊天、沒叫角色的不算。
    # 計數存在記憶體並同步寫進 kv（`quota:<user_id>` = {"day","n","noticed"}），重開機不會歸零；
    # 不從 messages 表數，因為那張表要等 debounce 後 pipeline 才寫、而且插話頻道的閒聊也會寫成 role='user'。

    def default_quota(self) -> int:
        a = self.cfg.get("access") if hasattr(self.cfg, "get") else None
        try:
            return max(0, int((a.get("default_daily_quota", 0) if a is not None else 0) or 0))
        except (TypeError, ValueError):
            return 0

    def quota_for(self, uid) -> int:
        """每日額度；0 = 不限。owner 永遠不限；身分組放行的人用預設額度。"""
        uid = int(uid)
        if self.is_owner(uid):
            return 0
        q = self._quota.get(uid)
        return self.default_quota() if q is None else max(0, int(q))

    def quota_setting(self, uid) -> int | None:
        """資料庫裡的設定值（None = 跟預設）。"""
        return self._quota.get(int(uid))

    async def set_quota(self, uid, n: int | None) -> bool:
        """n：None 或負數 = 跟預設；0 = 不限；>0 = 每天幾則。只能設在使用者白名單裡的人（回 False 表示不在名單）。"""
        uid = int(uid)
        if uid not in self._users:
            return False
        val = None if n is None or int(n) < 0 else int(n)
        await self.db.execute("UPDATE allow_users SET daily_quota=? WHERE user_id=?", (val, uid))
        self._quota[uid] = val
        return True

    def _today(self) -> str:
        b = self.cfg.get("behavior") if hasattr(self.cfg, "get") else None
        tzname = (b.get("timezone", "Asia/Taipei") if b is not None else "Asia/Taipei") or "Asia/Taipei"
        try:
            tz = ZoneInfo(str(tzname))
        except Exception:
            tz = ZoneInfo("UTC")
        now = self.clock.now() if self.clock is not None else time.time()
        return datetime.fromtimestamp(now, tz).date().isoformat()

    async def _usage_state(self, uid: int) -> dict:
        day = self._today()
        st = self._usage.get(uid)
        if st is not None and st["day"] == day:
            return st
        st = {"day": day, "n": 0, "ids": set(), "noticed": set()}
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (f"quota:{uid}",))
            if row:
                d = json.loads(row["value"])
                if d.get("day") == day:
                    st["n"] = int(d.get("n", 0))
                    st["noticed"] = set(d.get("noticed") or [])
        except Exception:
            log.debug("quota state load failed", exc_info=True)
        self._usage[uid] = st
        return st

    async def _save_usage(self, uid: int, st: dict) -> None:
        try:
            await self.db.execute(
                "INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (f"quota:{uid}", json.dumps({"day": st["day"], "n": st["n"], "noticed": sorted(st["noticed"])})))
        except Exception:
            log.debug("quota state save failed", exc_info=True)

    async def used_today(self, uid) -> int:
        async with self._ulock:
            return (await self._usage_state(int(uid)))["n"]

    async def over_quota(self, uid) -> bool:
        q = self.quota_for(uid)
        if q <= 0:
            return False
        return await self.used_today(uid) >= q

    async def remaining_today(self, uid) -> int | None:
        """剩幾則；None = 不限。"""
        q = self.quota_for(uid)
        if q <= 0:
            return None
        return max(0, q - await self.used_today(uid))

    async def consume(self, uid, msg_id, char_id: str = "") -> str:
        """一則「會讓角色處理」的訊息到了：回 'ok'（已計數，可以處理）、'over_notice'（超額，這是今天這個角色
        第一次遇到 → 呼叫端加一個表情提示）或 'over'（超額，安靜略過）。同一則訊息重複呼叫只算一次。"""
        uid = int(uid)
        async with self._ulock:
            st = await self._usage_state(uid)
            if msg_id is not None and msg_id in st["ids"]:
                return "ok"
            q = self.quota_for(uid)
            if q > 0 and st["n"] >= q:
                key = str(char_id or "*")
                if key in st["noticed"]:
                    return "over"
                st["noticed"].add(key)
                await self._save_usage(uid, st)
                return "over_notice"
            st["n"] += 1
            if msg_id is not None:
                st["ids"].add(msg_id)
                if len(st["ids"]) > 500:
                    st["ids"] = set(list(st["ids"])[-250:])
            await self._save_usage(uid, st)
            return "ok"

    async def user_stats(self, uids) -> dict[int, dict]:
        """/allow user list 用：{uid: {"today": n, "quota": q, "setting": 原始設定, "per_char": {char: 則數},
        "last_at": 最後一次說話的時間或 None}}。per_char/last_at 來自 messages（role='user'）。"""
        uids = [int(u) for u in uids]
        out: dict[int, dict] = {}
        for u in uids:
            out[u] = {"today": await self.used_today(u), "quota": self.quota_for(u),
                      "setting": self.quota_setting(u), "per_char": {}, "last_at": None}
        if not uids:
            return out
        marks = ",".join("?" * len(uids))
        try:
            rows = await self.db.fetchall(
                f"SELECT author_id, character_id, COUNT(*) AS n, MAX(created_at) AS last_at FROM messages "
                f"WHERE role='user' AND author_id IN ({marks}) GROUP BY author_id, character_id", tuple(uids))
        except Exception:
            rows = []
        for r in rows:
            d = out.get(int(r["author_id"]))
            if d is None:
                continue
            d["per_char"][str(r["character_id"])] = int(r["n"])
            if r.get("last_at") is not None:
                d["last_at"] = max(float(r["last_at"]), d["last_at"] or 0.0)
        return out
