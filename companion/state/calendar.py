"""特殊日子：生日、相識紀念日、台灣節日（含農曆節日）。

資料來源（內建表，無外部依賴）：
- 固定（國曆）節日：元旦、228、兒童節、清明（用 21 世紀節氣公式 `int(Y*0.2422+4.81)-Y//4`，Y=西元年後兩碼，
  2026–2035 驗證為 4/4 或 4/5）、勞動節、母親節（5 月第 2 個週日）、父親節（8/8）、教師節、國慶日、
  萬聖節、聖誕節、跨年（12/31）、情人節（2/14）、白色情人節（3/14）。
- 農曆節日（春節/除夕/元宵/端午/七夕/中秋）：2026–2035 的國曆日期內建查表 `LUNAR`。
  表中日期是用天文算法（Meeus 朔望月 + 太陽視黃經，台灣 UTC+8）獨立重算過，並與公開行事曆交叉比對：
  春節 2027=2/6、中秋 2026=9/25 等。2033 年有著名的「2033 年問題」（嚴格依氣朔規則會得到閏七月，
  但官方曆書採閏十一月），這裡採官方：春節 2034=2/19、中秋 2033=9/8。表以外的年份（<2026 或 >2035）
  農曆節日不會觸發（只剩國曆節日）；要延長只需在 `LUNAR` 補一列。

`SpecialDays.due(char, user_id, now)` 回傳今天尚未送過的項目 `{kind, text, key}`
（kind = birthday / anniversary / holiday；key 含日期，每個 key 每天只會被標記送出一次，存在 kv）。
"""
from __future__ import annotations

import re
from datetime import date as _date, datetime, timedelta
from typing import Optional

from companion.memory.milestones import DEFAULT_DAYS as ANNIV_DAYS, milestone_days

from .schedule import _raw, _tz

# year: (春節, 端午, 七夕, 中秋) 的國曆 (月, 日)
LUNAR: dict[int, dict[str, tuple[int, int]]] = {
    2026: {"春節": (2, 17), "端午": (6, 19), "七夕": (8, 19), "中秋": (9, 25)},
    2027: {"春節": (2, 6), "端午": (6, 9), "七夕": (8, 8), "中秋": (9, 15)},
    2028: {"春節": (1, 26), "端午": (5, 28), "七夕": (8, 26), "中秋": (10, 3)},
    2029: {"春節": (2, 13), "端午": (6, 16), "七夕": (8, 16), "中秋": (9, 22)},
    2030: {"春節": (2, 3), "端午": (6, 5), "七夕": (8, 5), "中秋": (9, 12)},
    2031: {"春節": (1, 23), "端午": (6, 24), "七夕": (8, 24), "中秋": (10, 1)},
    2032: {"春節": (2, 11), "端午": (6, 12), "七夕": (8, 12), "中秋": (9, 19)},
    2033: {"春節": (1, 31), "端午": (6, 1), "七夕": (8, 1), "中秋": (9, 8)},
    2034: {"春節": (2, 19), "端午": (6, 20), "七夕": (8, 20), "中秋": (9, 27)},
    2035: {"春節": (2, 8), "端午": (6, 10), "七夕": (8, 10), "中秋": (9, 16)},
}

# 國曆固定：(月, 日) -> [(名稱, 給 prompt 的描述)]
FIXED = {
    (1, 1): [("元旦", "元旦（新年第一天）")],
    (2, 14): [("情人節", "情人節")],
    (2, 28): [("和平紀念日", "二二八和平紀念日（放假）")],
    (3, 14): [("白色情人節", "白色情人節")],
    (4, 4): [("兒童節", "兒童節")],
    (5, 1): [("勞動節", "勞動節")],
    (8, 8): [("父親節", "父親節")],
    (9, 28): [("教師節", "教師節")],
    (10, 10): [("國慶日", "國慶日（放假）")],
    (10, 31): [("萬聖節", "萬聖節")],
    (12, 25): [("聖誕節", "聖誕節")],
    (12, 31): [("跨年", "跨年夜")],
}


def qingming(year: int) -> _date:
    y = year % 100
    return _date(year, 4, int(y * 0.2422 + 4.81) - y // 4)


def mothers_day(year: int) -> _date:
    d = _date(year, 5, 1)
    first_sun = d + timedelta(days=(6 - d.weekday()) % 7)
    return first_sun + timedelta(days=7)


def holidays_on(d: _date) -> list[tuple[str, str]]:
    """某個國曆日的節日 [(名稱, 描述)]。"""
    out = list(FIXED.get((d.month, d.day), []))
    if d == qingming(d.year):
        out.append(("清明節", "清明節（掃墓/連假）"))
    if d == mothers_day(d.year):
        out.append(("母親節", "母親節"))
    L = LUNAR.get(d.year)
    if L:
        cny = _date(d.year, *L["春節"])
        if d == cny:
            out.append(("春節", "春節（大年初一）"))
        elif d == cny - timedelta(days=1):
            out.append(("除夕", "除夕（過年前一天）"))
        elif d == cny + timedelta(days=14):
            out.append(("元宵節", "元宵節"))
        if d == _date(d.year, *L["端午"]):
            out.append(("端午節", "端午節"))
        if d == _date(d.year, *L["七夕"]):
            out.append(("七夕", "七夕（中國情人節）"))
        if d == _date(d.year, *L["中秋"]):
            out.append(("中秋節", "中秋節"))
    return out


_BD_RE = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})|(\d{1,2})\s*[/\-]\s*(\d{1,2})")


def parse_birthday(text: str) -> Optional[str]:
    """'3/14'、'03-14'、'3月14日' → '03-14'；不合法回 None。"""
    m = _BD_RE.search(text or "")
    if not m:
        return None
    mo, dd = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    mo, dd = int(mo), int(dd)
    try:
        _date(2024, mo, dd)
    except ValueError:
        return None
    return f"{mo:02d}-{dd:02d}"


def _anniv_text(days: int, milestones: tuple[int, ...] = ANNIV_DAYS) -> Optional[str]:
    if days <= 0:
        return None
    if days % 365 == 0:
        y = days // 365
        return f"你們認識滿 {y} 週年" if y > 1 else "你們認識滿一週年"
    if days in milestones:
        return f"你們認識滿 {days} 天"
    return None


class SpecialDays:
    def __init__(self, db, clock, cfg=None, enabled: bool = True):
        self.db = db
        self.clock = clock
        self.cfg = cfg
        self.enabled = enabled

    # ---------- helpers ----------
    def _default_tz(self, char) -> str:
        try:
            tz = _raw(_raw(char).get("schedule")).get("timezone")
            if tz:
                return tz
            return self.cfg.behavior.timezone
        except Exception:
            return "Asia/Taipei"

    async def _user_tz(self, char, user_id: int):
        from zoneinfo import ZoneInfo
        name = None
        try:
            row = await self.db.fetchone("SELECT timezone FROM user_settings WHERE user_id=?", (user_id,))
            name = (row or {}).get("timezone")
        except Exception:
            pass
        try:
            return ZoneInfo(name or self._default_tz(char))
        except Exception:
            return _tz(char)

    async def birthday_of(self, char_id: str, user_id: int) -> Optional[str]:
        """'MM-DD'：/settings birthday 優先；否則從記憶（含「生日」的條目）解析。"""
        try:
            row = await self.db.fetchone("SELECT birthday FROM user_settings WHERE user_id=?", (user_id,))
            if row and row.get("birthday"):
                return row["birthday"]
        except Exception:
            pass
        try:
            rows = await self.db.fetchall(
                "SELECT content, keywords FROM memories WHERE character_id=? AND subject_user_id=? "
                "AND superseded_by IS NULL AND (content LIKE '%生日%' OR keywords LIKE '%生日%') "
                "ORDER BY importance DESC, id DESC LIMIT 5", (char_id, user_id))
        except Exception:
            return None
        for r in rows:
            bd = parse_birthday(r.get("content") or "")
            if bd:
                return bd
        return None

    async def first_contact(self, char_id: str, user_id: int) -> Optional[float]:
        try:
            r = await self.db.fetchone(
                "SELECT MIN(created_at) AS t FROM messages WHERE character_id=? AND scope_key=? AND role='user'",
                (char_id, f"dm:{user_id}"))
        except Exception:
            return None
        return (r or {}).get("t")

    async def _sent(self, char_id: str, user_id: int, key: str) -> bool:
        r = await self.db.fetchone("SELECT 1 AS x FROM kv WHERE key=?", (f"sd:{char_id}:{user_id}:{key}",))
        return bool(r)

    async def mark_sent(self, char, user_id: int, key: str) -> None:
        cid = _raw(char)["id"]
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (f"sd:{cid}:{user_id}:{key}", repr(self.clock.now())))

    # ---------- 主 API ----------
    async def due(self, char, user_id: int, now: Optional[float] = None, *,
                  include_sent: bool = False) -> list[dict]:
        """今天（使用者所在時區）的特殊日子。預設排除已標記送出者。"""
        if not self.enabled:
            return []
        cid = _raw(char)["id"]
        now = self.clock.now() if now is None else now
        tz = await self._user_tz(char, user_id)
        today = datetime.fromtimestamp(now, tz).date()
        ds = today.isoformat()
        items: list[dict] = []

        bd = await self.birthday_of(cid, user_id)
        if bd:
            mo, dd = int(bd[:2]), int(bd[3:])
            hit = (mo, dd) == (today.month, today.day)
            if (mo, dd) == (2, 29) and not _is_leap(today.year) and (today.month, today.day) == (2, 28):
                hit = True
            if hit:
                items.append({"kind": "birthday", "text": "對方的生日", "key": f"birthday:{ds}"})

        t0 = await self.first_contact(cid, user_id)
        if t0:
            first = datetime.fromtimestamp(t0, tz).date()
            txt = _anniv_text((today - first).days, milestone_days(self.cfg))
            if txt:
                items.append({"kind": "anniversary", "text": txt, "key": f"anniversary:{ds}"})

        for name, desc in holidays_on(today):
            items.append({"kind": "holiday", "text": desc, "key": f"holiday:{name}:{today.year}", "name": name})

        if not include_sent:
            items = [i for i in items if not await self._sent(cid, user_id, i["key"])]
        return items

    async def today(self, char, user_id: int, now: Optional[float] = None) -> list[dict]:
        return await self.due(char, user_id, now, include_sent=True)


def _is_leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def should_greet_now(item: dict, *, local_hour: float, quiet_end_h: float, in_quiet: bool, activity_name: str,
                     availability: float, stage: str, rng) -> bool:
    """這個 tick 要不要送這則特殊日子問候。呼叫前已確認 proactive_on。只用傳入的 rng。"""
    if in_quiet or activity_name == "sleep":
        return False
    kind = item["kind"]
    if kind != "birthday" and stage == "stranger":
        return False
    if kind == "birthday":
        if stage == "close" and 0.0 <= local_hour < 0.5:
            return True      # 午夜生日祝福：只給很熟的人，而且角色醒著（上面已排除 sleep）
        return local_hour >= max(quiet_end_h, 7.0) and local_hour < 22.0 and availability >= 0.3
    if item.get("name") == "跨年":
        return 20.0 <= local_hour < 23.9 and rng.random() < 0.2
    if local_hour < max(quiet_end_h, 9.0) or local_hour >= 21.5 or availability < 0.3:
        return False
    return rng.random() < (0.3 if kind == "anniversary" else 0.15)
