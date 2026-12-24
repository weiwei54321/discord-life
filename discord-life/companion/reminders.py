"""提醒的底層：中文時間解析、重複規則、儲存。

這裡不碰 Discord、不呼叫 LLM；流程（聽懂、答應、準時叫人）在 companion/behavior/reminding.py。
時間解析刻意用規則而不是交給模型：「下週三」「三點半」「兩個半小時後」這類換算，便宜模型常算錯，
而提醒的時間錯了就等於沒提醒。
"""
from __future__ import annotations

import calendar
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

KIND = "reminder"

# ---------------------------------------------------------------- 正規化（一個字換一個字，位置不變）
_MAP = {
    "：": ":", "／": "/", "－": "-", "～": "~", "　": " ", "點": "點", "点": "點", "钟": "鐘", "鍾": "鐘",
    "周": "週", "礼": "禮", "拜": "拜", "号": "號", "后": "後", "时": "時", "两": "兩", "个": "個", "这": "這",
    "过": "過", "间": "間", "闹": "鬧", "让": "讓", "记": "記", "别": "別", "会": "會", "说": "說", "声": "聲",
    "课": "課", "迟": "遲", "调": "調", "换": "換", "儿": "兒", "头": "頭", "黄": "黃", "里": "裡", "裏": "裡",
}
_TABLE = str.maketrans({**_MAP, **{chr(0xFF10 + i): str(i) for i in range(10)},
                        **{chr(0x41 + i): chr(0x61 + i) for i in range(26)}})


def norm(s: str) -> str:
    return (s or "").translate(_TABLE)


# ---------------------------------------------------------------- 數字
_DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_C = "零〇一二兩三四五六七八九十廿卅"
_N = rf"(?:\d{{1,3}}(?:\.\d+)?|[{_C}]{{1,4}})"


def cn_num(s: str) -> float | None:
    """「十五」「二十」「廿五」「三」「15」「1.5」→ 數字；看不懂回 None。"""
    s = (s or "").strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    s = s.replace("廿", "二十").replace("卅", "三十")
    if "十" in s:
        a, _, b = s.partition("十")
        if "十" in b or len(a) > 1 or len(b) > 1 or (a and a not in _DIG) or (b and b not in _DIG):
            return None
        return float((_DIG[a] if a else 1) * 10 + (_DIG[b] if b else 0))
    if any(c not in _DIG for c in s) or len(s) > 2 or (len(s) == 2 and s[0] not in "零〇"):
        return None
    return float(_DIG[s[-1]])


def _int(s) -> int | None:
    v = cn_num(s) if s else None
    return int(v) if v is not None and v == int(v) else None


# ---------------------------------------------------------------- 時間長度
_HOUR = r"(?:個?小時|個?鐘頭|\s*(?:hours?|hrs?|hr))"
_MIN = r"(?:分鐘|分(?![之享別數手開類期班組])|\s*(?:minutes?|mins?))"
_DUR = (rf"(?:(?P<hh>半)個?(?:小時|鐘頭)|(?P<h>{_N})(?P<h1>個半|半)?{_HOUR}(?P<h2>半)?(?:[又零]?(?P<hm>{_N}){_MIN})?"
        rf"|(?P<q>[一二兩三123])?刻鐘|(?P<m>{_N}){_MIN}|(?P<s>{_N})(?:秒鐘?|\s*seconds?)"
        rf"|(?P<d>{_N})(?:天|日(?=[之以過]?後))|(?P<w>{_N})個?(?:週|星期|禮拜)|(?P<mo>{_N})個月|(?P<yr>{_N}|半)年)")


@dataclass
class _Dur:
    seconds: float = 0.0
    days: int = 0
    months: int = 0


def _dur(m: re.Match) -> _Dur | None:
    g = m.groupdict()
    if g["hh"]:
        return _Dur(seconds=1800)
    if g["h"]:
        h = cn_num(g["h"])
        if h is None:
            return None
        if g["h1"] or g["h2"]:
            h += 0.5
        mm = cn_num(g["hm"]) if g["hm"] else 0
        return _Dur(seconds=h * 3600 + (mm or 0) * 60)
    if g["m"]:
        v = cn_num(g["m"])
        return _Dur(seconds=v * 60) if v is not None else None
    if g["s"]:
        v = cn_num(g["s"])
        return _Dur(seconds=v) if v is not None else None
    for key, mul in (("d", 1), ("w", 7)):
        if g[key]:
            v = _int(g[key])
            return _Dur(days=v * mul) if v is not None else None
    if g["mo"]:
        v = _int(g["mo"])
        return _Dur(months=v) if v is not None else None
    if g["yr"]:
        v = 0.5 if g["yr"] == "半" else _int(g["yr"])
        return _Dur(months=int(v * 12)) if v is not None else None
    if "刻鐘" in m.group(0):
        return _Dur(seconds=900 * (_int(g["q"]) or 1))
    return None


# ---------------------------------------------------------------- 樣式
_PERIODS = ("大清早|一大早|清晨|凌晨|一早|早晨|早上|上午|中午|正午|午後|下午|傍晚|黃昏|晚上|晚間|夜晚|夜裡|"
            "半夜|深夜|午夜|睡前")
_DAWN, _MORNING = {"凌晨"}, {"大清早", "一大早", "清晨", "一早", "早晨", "早上", "上午", "早"}
_NOON, _AFTERNOON = {"中午", "正午"}, {"午後", "下午", "傍晚", "黃昏"}
_EVENING, _MIDNIGHT = {"晚上", "晚間", "夜晚", "夜裡", "晚", "睡前"}, {"半夜", "深夜", "午夜"}
_PERIOD_HM = {"大清早": (6, 30), "一大早": (7, 0), "清晨": (6, 30), "一早": (7, 0), "早晨": (8, 0), "早上": (9, 0),
              "早": (9, 0), "上午": (10, 0), "中午": (12, 0), "正午": (12, 0), "午後": (14, 0), "下午": (15, 0),
              "傍晚": (18, 0), "黃昏": (18, 0), "晚上": (20, 0), "晚間": (20, 0), "夜晚": (20, 0), "夜裡": (22, 0),
              "晚": (20, 0), "睡前": (23, 0)}

_WD = "一二三四五六日天1-7"
_WEEK = r"(?:週|星期|禮拜)"
_ACT = r"(?:叫|提醒|通知|喊|吵|催|敲|戳|call|cue|ping|tag|remind)"

_RE_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:\s*[t ]\s*(\d{1,2}):(\d{2})(?::\d{2})?)?(?!\d)")
_RE_INTERVAL = re.compile(rf"每(?:隔|過)?\s*(?:{_N})?\s*個?半?\s*個?(?:小時|鐘頭|分鐘|刻鐘|分(?![之])|秒鐘?)"
                          rf"|every\s+(?:\d+\s*)?(?:hours?|minutes?|mins?)")
_RE_EVERY_N = re.compile(rf"每(?:隔|過)?\s*(?:[2-9]\d?|[1-9]\d|兩|[二三四五六七八九十]+)\s*(?:天|個?{_WEEK}|個月)|隔天|每隔一?[天日週]")
_RE_DAILY = re.compile(r"每一?[天日]|天天|every\s*day|daily")
_RE_DAILY_P = re.compile(rf"每個?(?P<p>{_PERIODS}|早|晚)")
_RE_WORKDAY = re.compile(rf"每?個?平日|每個?(?:上班|工作|上課|上學)[日天]|(?:上班|工作)日"
                         rf"|每?個?{_WEEK}[一1](?:到|至|~|-){_WEEK}?[五5](?:每天)?")
_RE_WEEKEND = re.compile(rf"每個?{_WEEK}末|{_WEEK}末(?=都)|每個?假日")
_RE_WEEKLY = re.compile(rf"每個?{_WEEK}(?P<ds>[{_WD}](?!\s*[點:])(?:[、,，和跟及/ ]*(?:{_WEEK})?[{_WD}](?!\s*[點:\d]))*)")
_RE_WEEKLY_BARE = re.compile(rf"每個?{_WEEK}")
_RE_MONTHLY = re.compile(rf"每個?月(?:的)?\s*(?:(?P<end>底|最後一天)|(?P<d>\d{{1,2}}|[{_C}]{{1,3}})\s*[號日]?)")
_RE_YEARLY = re.compile(rf"每一?年(?:的)?\s*(?P<mo>\d{{1,2}}|[{_C}]{{1,3}})\s*[月/]\s*(?P<d>\d{{1,2}}|[{_C}]{{1,3}})\s*[號日]?")

_RE_EARLIER = re.compile(rf"(?:提前|提早|往前|(?<![以之])前|(?<![今明後每清一大])早)\s*{_DUR}")
_RE_AGO = re.compile(rf"{_DUR}\s*(?:之前|以前|前)")
_RE_DELAY = re.compile(rf"(?:延後|延遲|推遲|往後延?|(?<![今明後每昨])晚|延)\s*{_DUR}")
_RE_REL = re.compile(rf"(?P<pre>再過|再等|再睡|等我|再|過|等|\bin\s+)?\s*{_DUR}\s*(?P<suf>之後|以後|過後|後|\s*later)?"
                     rf"\s*(?P<post>(?:再|就)?{_ACT})?")

_RE_DAYWORD = re.compile(r"(?P<w>大後|今|明|(?<![以之過然最])後)(?P<u>[天日兒早晚])|(?P<en>today|tonight|tomorrow)")
_RE_WEEKDAY = re.compile(rf"(?P<p>下下|下|這|本)?個?{_WEEK}(?P<d>[{_WD}末])")
_RE_EN_WEEKDAY = re.compile(r"\b(?:(?P<p>next|this)\s+)?(?P<d>monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")
_EN_WD = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_RE_NEXTWEEK = re.compile(rf"(?:下下|下)個?{_WEEK}")
_RE_MD = re.compile(rf"(?:(?P<y>\d{{4}})\s*年\s*)?(?P<mo>\d{{1,2}}|[{_C}]{{1,3}})\s*月\s*(?P<d>\d{{1,2}}|[{_C}]{{1,3}})\s*[號日]?")
_RE_SLASH = re.compile(r"(?<![\d/.:])(?P<mo>\d{1,2})/(?P<d>\d{1,2})(?![\d/])")
_RE_MONTHEND = re.compile(r"(?P<rel>下個?|這個?|本)?月底")
_RE_DAY = re.compile(rf"(?:(?P<rel>下下個?月|下個?月|這個?月|本月)(?:的)?\s*)?(?P<d>\d{{1,2}}|[{_C}]{{1,3}})\s*[號日](?![線碼子期本])")

_RE_HOLIDAY = re.compile(r"(?P<eve>除夕|大年夜)|(?:大年)?初(?P<nth>[一二三四五])|(?P<n>白色情人節|情人節|元旦|兒童節|勞動節|父親節|教師節|"
                         r"國慶日?|雙十節?|萬聖節|平安夜|[聖耶]誕節?|跨年夜?|母親節|清明節?|端午節?|七夕|中秋節?|元宵節?|春節|過年)")

_MCN = r"(?:[二三四五]十[一二三四五六七八九]?|十[一二三四五六七八九]|[零〇][一二三四五六七八九])"
_RE_CLOCK = re.compile(
    rf"(?:(?P<per>{_PERIODS})\s*(?:的|大概|大約|差不多|約)?\s*)?"
    rf"(?:(?P<h>\d{{1,2}}):(?P<m>\d{{2}})(?::\d{{2}})?(?!\d)"
    rf"|(?P<h2>\d{{1,2}}|[{_C}]{{1,3}})\s*(?:點(?![水式]|一線)鐘?|時(?![間候常刻光機段]))"
    rf"(?:\s*(?:(?P<half>半)|(?P<qt>[一三])刻|(?P<m2>\d{{2}}|{_MCN})(?!\s*(?:[點個天週月號次年歲塊元:]|小時|分鐘))(?:\s*分)?"
    rf"|(?P<m3>\d{{1,2}}|[一二三四五六七八九十]{{1,3}})\s*分(?!鐘)|整))?"
    rf"|(?P<h3>\d{{1,2}})(?=\s*[ap]m\b))"
    rf"\s*(?P<ap>[ap]m\b)?")
_RE_PERIOD = re.compile(rf"(?P<per>{_PERIODS})(?!好|安)")
_RE_BEFORE = re.compile(r"\s*(?:之前|以前|前)")

_RE_SAMETIME = re.compile(r"(?:這個?|同樣|同一個?)(?:時候|時間)|此時|現在這時")

_VAGUE = ((re.compile(r"晚一?點|稍晚|晚些"), 3600.0),
          (re.compile(r"等一?下下?|等等|待會兒?|一會兒?|稍後|過一下|過一會|\blater\b"), 900.0))

# 規則認不出、但確實在講時間的字眼：這些情況才採用模型換算的時間（完全沒提時間時，模型猜的一律不用）
_RE_TIMEISH = re.compile(r"[節]|生日|放假|下班|放學|上班|上課|下課|飯前|飯後|吃完飯|睡醒|到時|那天|當天|月初|月中|年底|過幾天|(?<!\d)\d{3,4}(?!\d)")
_PM_CUE = re.compile(r"晚餐|晚飯|宵夜|下班|放學|電影|睡覺|就寢|直播|酒")
_AM_CUE = re.compile(r"起床|起來|早餐|早飯|上班|上課|上學|鬧鐘|晨")


@dataclass
class When:
    """parse_when 的結果。at 為 None = 還不能確定時間。"""
    at: datetime | None = None
    repeat: str = ""             # "" / daily / weekly:0,2 / monthly:5 / yearly:12-25
    relative: bool = False       # 「N 分鐘後」：不必再確認幾點
    has_date: bool = False
    has_time: bool = False       # 有講到幾點
    vague: bool = False          # 只有「明天」「早上」「等等」，時間是補上去的
    ambiguous: bool = False      # 「七點」沒說早晚
    past: bool = False           # 指定的時間已經過了
    unsupported: bool = False    # 每 N 分鐘/小時/幾天：做不到
    after_midnight: bool = False  # 凌晨說的「明天」，當成天亮以後的今天
    shift: float = 0.0           # 提前（負）/延後（正）的秒數；沒有基準時間時由呼叫端套用
    spans: list[tuple[int, int]] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.spans)


# ---------------------------------------------------------------- 小工具
def _add_months(d: date, n: int) -> date:
    y, m0 = divmod(d.year * 12 + d.month - 1 + n, 12)
    return date(y, m0 + 1, min(d.day, calendar.monthrange(y, m0 + 1)[1]))


def _mkdate(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _at(d: date, h: int, m: int, tz) -> datetime:
    """h 可以 >= 24（晚上 12 點 = 隔天 0 點）。"""
    d = d + timedelta(days=h // 24)
    return datetime(d.year, d.month, d.day, h % 24, m, tzinfo=tz)


def _plus(t: datetime, seconds: float) -> datetime:
    return datetime.fromtimestamp(t.timestamp() + seconds, t.tzinfo)


def _hour24(h: int, per: str) -> tuple[int, bool]:
    """(24 小時制的小時（可 >= 24 表示隔天）, 是否已確定早晚)。"""
    if h > 12 or h == 0:
        return h, True
    if per in ("am", "pm"):
        return (h % 12) + (12 if per == "pm" else 0), True
    if per in _DAWN:
        return h % 12, True
    if per in _MORNING:
        return h, True
    if per in _NOON:
        return (h if h >= 10 else h + 12), True
    if per in _AFTERNOON:
        return (12 if h == 12 else h + 12), True
    if per in _EVENING:
        return (24 if h == 12 else h + 24 if h <= 4 else h + 12), True
    if per in _MIDNIGHT:
        return (24 if h == 12 else h if h <= 6 else h + 12), True
    return h, False


def next_at(repeat: str, h: int, m: int, after: datetime) -> datetime | None:
    """重複提醒在 after 之後的下一次（同一個時區的當地時間）。"""
    kind, _, arg = repeat.partition(":")
    for i in range(0, 1500):
        d = after.date() + timedelta(days=i)
        if kind == "weekly" and str(d.weekday()) not in arg.split(","):
            continue
        if kind == "monthly" and d.day != min(int(arg), calendar.monthrange(d.year, d.month)[1]):
            continue
        if kind == "yearly":
            mo, dd = (int(x) for x in arg.split("-"))
            if d.month != mo or d.day != min(dd, calendar.monthrange(d.year, mo)[1]):
                continue
        t = _at(d, h, m, after.tzinfo)
        if t > after:
            return t
    return None


def valid_repeat(r: str) -> bool:
    return bool(re.fullmatch(r"|daily|weekly:[0-6](?:,[0-6])*|monthly:(?:[1-9]|[12]\d|3[01])"
                             r"|yearly:(?:[1-9]|1[0-2])-(?:[1-9]|[12]\d|3[01])", r or ""))


def repeat_from_word(word: str, at: datetime) -> str:
    """模型給的重複種類 → 內部格式（以第一次的時間決定星期幾/幾號）。"""
    return {"daily": "daily", "weekdays": "weekly:0,1,2,3,4", "weekends": "weekly:5,6",
            "weekly": f"weekly:{at.weekday()}", "monthly": f"monthly:{at.day}",
            "yearly": f"yearly:{at.month}-{at.day}"}.get(word, "")


def _holiday(m: re.Match, today: date) -> date | None:
    """節日名稱 → 下一次的國曆日期（農曆節日用 state/calendar.py 驗證過的表；表外年份回 None）。"""
    from companion.state.calendar import LUNAR, mothers_day, qingming
    fixed = {"白色情人": (3, 14), "情人": (2, 14), "元旦": (1, 1), "兒童": (4, 4), "勞動": (5, 1), "父親": (8, 8),
             "教師": (9, 28), "國慶": (10, 10), "雙十": (10, 10), "萬聖": (10, 31), "平安夜": (12, 24),
             "聖誕": (12, 25), "耶誕": (12, 25), "跨年": (12, 31)}
    for y in (today.year, today.year + 1):
        lunar = {k: _mkdate(y, *v) for k, v in LUNAR.get(y, {}).items()}
        spring, name, d = lunar.get("春節"), m["n"] or "", None
        if m["eve"]:
            d = spring - timedelta(days=1) if spring else None
        elif m["nth"]:
            d = spring + timedelta(days="一二三四五".index(m["nth"])) if spring else None
        elif name in ("春節", "過年"):
            d = spring
        elif name.startswith("元宵"):
            d = spring + timedelta(days=14) if spring else None
        elif name.startswith("母親"):
            d = mothers_day(y)
        elif name.startswith("清明"):
            d = qingming(y)
        elif name[:2] in lunar:
            d = lunar[name[:2]]
        else:
            d = next((_mkdate(y, *v) for k, v in fixed.items() if name.startswith(k)), None)
        if d and d >= today:
            return d
    return None


# ---------------------------------------------------------------- 主解析
def parse_when(text: str, now: datetime, *, base: datetime | None = None,
               default_hm: tuple[int, int] = (10, 0), cue: str = "") -> When:
    """從一句話找出時間。now 要帶時區。

    base：正在更改的提醒原本的時間（「改成四點」沿用原本那天；「延後半小時」以它為準）。
    cue：額外的線索文字（例如要提醒的事是「起床」），只用來猜早上或晚上。
    """
    s = norm(text)
    tz, out = now.tzinfo, When()
    buf = s

    def take(m: re.Match, end: int | None = None) -> None:
        nonlocal buf
        a, b = m.start(), m.end() if end is None else end
        out.spans.append((a, b))
        buf = buf[:a] + "\x00" * (b - a) + buf[b:]

    day: date | None = None
    explicit_year = nearest_week = False
    period = ""
    clock: tuple[int, int] | None = None
    dur_days = False

    # 1) ISO（模型換算好的格式）
    m = _RE_ISO.search(buf)
    if m:
        d = _mkdate(int(m[1]), int(m[2]), int(m[3]))
        if d:
            day, explicit_year, out.has_date = d, True, True
            if m[4]:
                clock = (int(m[4]), int(m[5]))
            take(m)

    # 2) 重複
    m = _RE_INTERVAL.search(buf) or _RE_EVERY_N.search(buf)
    if m:
        out.unsupported = True
        take(m)
        return out
    rep_day_missing = False
    for rx in (_RE_YEARLY, _RE_MONTHLY, _RE_WORKDAY, _RE_WEEKEND, _RE_WEEKLY, _RE_DAILY, _RE_DAILY_P, _RE_WEEKLY_BARE):
        m = rx.search(buf)
        if not m:
            continue
        if rx is _RE_YEARLY:
            mo, dd = _int(m["mo"]), _int(m["d"])
            if not (mo and dd and _mkdate(2024, mo, dd)):
                continue
            out.repeat = f"yearly:{mo}-{dd}"
        elif rx is _RE_MONTHLY:
            dd = 31 if m["end"] else _int(m["d"])
            if not dd or dd > 31:
                continue
            out.repeat = f"monthly:{dd}"
        elif rx is _RE_WORKDAY:
            out.repeat = "weekly:0,1,2,3,4"
        elif rx is _RE_WEEKEND:
            out.repeat = "weekly:5,6"
        elif rx is _RE_WEEKLY:
            ds = sorted({_weekday(c) for c in re.sub(_WEEK, "", m["ds"]) if _weekday(c) is not None})
            out.repeat = "weekly:" + ",".join(map(str, ds))
        elif rx is _RE_WEEKLY_BARE:
            rep_day_missing = True
        else:
            out.repeat = "daily"
            if rx is _RE_DAILY_P:
                period = m["p"]
        take(m)
        break

    # 3) 提前 / 延後（以某個時間為準往前或往後）
    for rx, sign in ((_RE_EARLIER, -1), (_RE_DELAY, 1), (_RE_AGO, -1)):
        m = rx.search(buf)
        d = _dur(m) if m else None
        if d and (d.seconds or d.days):
            out.shift = sign * (d.seconds + d.days * 86400.0)
            take(m)
            break

    # 4) N 分鐘後 / 再 N 小時 / 三天後
    rel_s: float | None = None
    for m in _RE_REL.finditer(buf):
        d = _dur(m)
        if d is None or _is_minute_of_clock(buf, m):
            continue
        whole = not re.sub(r"[\s\x00吧啊喔哦欸啦好嗎了~!?。，,.]", "", buf[:m.start()] + buf[m.end():])
        if not (m["pre"] or m["suf"] or m["post"] or whole):
            continue
        end = m.start("post") if m["post"] else m.end()
        if d.days or d.months:
            day = _add_months(now.date(), d.months) + timedelta(days=d.days)
            out.has_date = dur_days = True
        else:
            rel_s = d.seconds
        take(m, end)
        break
    if rel_s is not None:
        out.at, out.relative, out.has_time = _plus(now, max(rel_s, 1.0)), True, True
        return out

    # 5) 日期
    if day is None and not out.repeat:
        day, period, explicit_year, nearest_week = _find_date(buf, now, out, take, period)
    rep_week_only = False
    if day is None and not out.repeat:
        m = _RE_NEXTWEEK.search(buf)
        if m:                       # 只說「下週」沒說哪天
            rep_week_only = True
            take(m)

    # 6) 幾點
    before = False
    if clock is None:
        for m in _RE_CLOCK.finditer(buf):
            hs = m["h"] or m["h2"] or m["h3"]
            if hs == "一" and m["h2"] and _is_little(buf, m):
                continue
            h = _int(hs)
            mi = (30 if m["half"] else {"一": 15, "三": 45}.get(m["qt"] or "") or
                  _int(m["m"] or m["m2"] or m["m3"] or "0"))
            if h is None or mi is None or h > 24 or mi > 59 or buf[max(0, m.start() - 1):m.start()] == "第":
                continue
            clock = (h, mi)
            period = m["ap"] or m["per"] or period
            take(m)
            b = _RE_BEFORE.match(buf, m.end())
            if b and not out.shift:
                before = True
                take(b)
            break
    if clock is None and out.has_date:
        m = _RE_SAMETIME.search(buf)
        if m:
            clock, out.ambiguous = (now.hour, now.minute), False
            period = "" if now.hour > 12 or now.hour == 0 else "上午" if now.hour < 12 else "中午"
            take(m)
    if clock is None or not period:
        m = _RE_PERIOD.search(buf)
        if m and not period:
            guess = m["per"]
            # 句子別處的「早上/晚上」：只有合理時才拿來解讀幾點（早上三點這種不算）
            if clock is None or not (guess in _MORNING and clock[0] < 5):
                period = guess
                take(m)

    if clock is not None:
        out.has_time = True
        _resolve_clock(out, clock, period, day, now, base, tz, cue=cue or s,
                       explicit_year=explicit_year, nearest_week=nearest_week)
        if before and out.at is not None:
            out.at = _plus(out.at, -600.0)           # 「三點前提醒我」→ 早一點說
    elif period and period in _PERIOD_HM and not rep_week_only:
        h, mi = _PERIOD_HM[period]
        out.vague = True
        if out.repeat:
            out.at = next_at(out.repeat, h, mi, now)
        elif day is not None:
            t = _at(day, h, mi, tz)
            out.at = t if t > now else None
        else:
            t = _at((base or now).date(), h, mi, tz)
            if t <= now:
                # 「早上叫我」在晚上說 = 明天早上；「晚上提醒我」在晚上說 = 還不知道幾點
                t = None if period in _EVENING and now.hour >= 18 else _at(now.date() + timedelta(days=1), h, mi, tz)
            out.at = t
    elif day is not None:
        same_day = day == now.date()
        if base is not None:                         # 「改成週五」→ 沿用原本的幾點
            out.at = _at(day, base.hour, base.minute, tz)
        elif not same_day or out.after_midnight:
            out.vague = True
            d = day
            b = next((x for x in (_RE_BEFORE.match(buf, e) for _a, e in out.spans) if x), None)
            if b:                                    # 「週五前」→ 前一天就說
                take(b)
                if day > now.date():
                    d = max(now.date() + timedelta(days=1), day - timedelta(days=1))
            out.at = _at(d, *default_hm, tz)
        if out.at is not None and out.at <= now:
            out.past = True
    elif out.repeat and base is not None:
        out.at = next_at(out.repeat, base.hour, base.minute, now)
    elif not out.repeat and not rep_day_missing and not rep_week_only and not out.shift:
        for rx, sec in _VAGUE:
            m = rx.search(buf)
            if m:
                out.at, out.vague, out.relative = _plus(now, sec), True, True
                take(m)
                break

    if out.after_midnight and (out.past or out.at is None or out.at <= now):
        out.after_midnight = False
        redo = parse_when(text, now.replace(hour=4, minute=0), base=base, default_hm=default_hm, cue=cue)
        out.at, out.past = redo.at, bool(redo.at and redo.at <= now)
    if rep_week_only or rep_day_missing:             # 「每週三點」「下週」：還缺哪一天
        out.at = None
    if out.shift:
        ref = out.at or (base if not (out.has_date or out.has_time) else None)
        if ref is not None:
            out.at = _plus(ref, out.shift)
            out.past = out.at <= now
    return out


def _weekday(c: str) -> int | None:
    if c.isdigit():
        return int(c) - 1 if 1 <= int(c) <= 7 else None
    return {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6, "末": 5}.get(c)


def _is_little(s: str, m: re.Match) -> bool:
    """「一點」是不是「一點點」的意思（早一點、吃一點、快一點…），而不是一點鐘。"""
    a = m.start("h2")
    after = s[a + 2:a + 3]
    if after == "鐘" or m["per"] or m["half"] or m["qt"] or m["m2"] or m["m3"] or m["ap"]:
        return False
    before = s[a - 1:a] if a else ""
    return not (before in ("", *" \x00\n,，。、!！?？:~在到於約是成為改") and after not in tuple("點都也兒東事小心意"))


def _is_minute_of_clock(s: str, m: re.Match) -> bool:
    """「三點十分」「8點20分」的「十分」是幾分，不是十分鐘。"""
    a = m.start("m") if m["m"] else -1
    return a > 0 and s[a - 1:a] in ("點", "時") and "分鐘" not in m.group(0)


def _find_date(buf: str, now: datetime, out: When, take, period: str):
    """(日期, 時段, 有沒有明講年份, 是不是「週三」這種取最近一次的)。"""
    today = now.date()
    m = _RE_DAYWORD.search(buf)
    if m:
        if m["en"]:
            d = today + timedelta(days=1 if m["en"] == "tomorrow" else 0)
            period = "晚" if m["en"] == "tonight" else period
        else:
            d = today + timedelta(days={"今": 0, "明": 1, "後": 2, "大後": 3}[m["w"]])
            if m["u"] in "早晚":
                period = m["u"]
            if now.hour < 4 and m["w"] != "今" and not re.search(r"凌晨|半夜|深夜|午夜", buf):
                # 半夜還沒睡的人說「明天早上七點」，指的是睡醒以後（日曆上的今天）；照字面會晚一整天，等於沒叫到
                d, out.after_midnight = d - timedelta(days=1), True
        out.has_date = True
        take(m)
        return d, period, False, False
    m = _RE_HOLIDAY.search(buf)
    d = _holiday(m, today) if m else None
    if d:
        out.has_date = True
        take(m)
        return d, period, False, False
    for m in _RE_WEEKDAY.finditer(buf):
        if not m["p"] and re.search(rf"[\d{_C}個]$", buf[:m.start()]):    # 「兩週一次」不是「週一」
            continue
        wd = _weekday(m["d"])
        monday = today - timedelta(days=today.weekday())
        out.has_date = True
        take(m)
        if m["p"]:
            return monday + timedelta(days=wd + 7 * {"這": 0, "本": 0, "下": 1, "下下": 2}[m["p"]]), period, False, False
        return today + timedelta(days=(wd - today.weekday()) % 7), period, False, True
    m = _RE_EN_WEEKDAY.search(buf)          # 英文的 on friday、next monday（只認完整拼法，免得 sun、sat 被當成星期）
    if m:
        wd = _EN_WD.index(m["d"])
        out.has_date = True
        take(m)
        if m["p"] == "next":
            return today - timedelta(days=today.weekday()) + timedelta(days=wd + 7), period, False, False
        return today + timedelta(days=(wd - today.weekday()) % 7), period, False, m["p"] != "this"
    for m in list(_RE_MD.finditer(buf)) + list(_RE_SLASH.finditer(buf)):
        mo, dd = _int(m["mo"]), _int(m["d"])
        yr = m.groupdict().get("y")
        d = _mkdate(int(yr) if yr else today.year, mo or 0, dd or 0)
        if d is None:
            continue
        if not yr and d < today:
            d = _mkdate(today.year + 1, mo, dd) or d
        out.has_date = True
        take(m)
        return d, period, bool(yr), False
    m = _RE_MONTHEND.search(buf)
    if m:
        first = _add_months(today.replace(day=1), 1 if (m["rel"] or "").startswith("下") else 0)
        out.has_date = True
        take(m)
        return first.replace(day=calendar.monthrange(first.year, first.month)[1]), period, False, False
    for m in _RE_DAY.finditer(buf):
        dd = _int(m["d"])
        if not dd or dd > 31:
            continue
        rel = m["rel"] or ""
        n = 2 if rel.startswith("下下") else 1 if rel.startswith("下") else 0
        for k in range(n, n + 3):
            first = _add_months(today.replace(day=1), k)
            d = _mkdate(first.year, first.month, dd)
            if d and (rel or d >= today):
                out.has_date = True
                take(m)
                return d, period, bool(rel), False
    return None, period, False, False


def _resolve_clock(out: When, clock, period: str, day: date | None, now: datetime, base: datetime | None, tz, *,
                   cue: str, explicit_year: bool, nearest_week: bool) -> None:
    h, mi = clock
    h24, sure = _hour24(h, period)
    out.ambiguous = not sure

    def options(d: date) -> list[datetime]:
        if sure:
            return [_at(d, h24, mi, tz)]
        return [_at(d, h % 12, mi, tz), _at(d, h % 12 + 12, mi, tz)] + ([_at(d, 24, mi, tz)] if h == 12 else [])

    def daylight(cands: list[datetime]) -> datetime:
        """沒說早晚時的常理：半夜 0~5 點不太可能；七點之後看是起床還是晚餐。"""
        am, pm = cands[0], cands[1]
        if h == 12:
            return pm
        if h <= 6:
            return am if _AM_CUE.search(cue) and h >= 4 else pm
        return pm if _PM_CUE.search(cue) else am

    if out.repeat:
        if sure:
            out.at = next_at(out.repeat, h24, mi, now)
        else:
            t = daylight(options(now.date()))
            out.at = next_at(out.repeat, t.hour, mi, now)
        return
    if day is None and base is not None:             # 更改既有提醒：留在同一天，早晚取靠近原本的
        cands = [t for t in options(base.date()) if t > now] or [t for t in options(now.date()) if t > now]
        if cands:
            out.at = min(cands, key=lambda t: abs(t.timestamp() - base.timestamp()))
            return
    if day is None:
        cands = [t for k in (0, 1) for t in options(now.date() + timedelta(days=k)) if t > now]
        late_night = now.hour >= 21 or now.hour < 6
        if not sure and not late_night:              # 白天說「三點」不會是指凌晨三點
            cands = [t for t in cands if t.hour >= 6 or h == 12] or cands
        if not sure and _PM_CUE.search(cue) and not _AM_CUE.search(cue):
            cands = [t for t in cands if t.hour >= 12 or t.hour < 3] or cands
        if not sure and _AM_CUE.search(cue) and not _PM_CUE.search(cue) and h >= 4:
            cands = [t for t in cands if t.hour < 12] or cands
        out.at = min(cands) if cands else None
        return
    opts = options(day)
    if day == now.date() and not (out.after_midnight and not sure):
        future = [t for t in opts if t > now]
        if future:
            out.at = min(future)
        elif period in _MIDNIGHT or period in _DAWN:  # 「今天半夜兩點」在晚上說 = 接下來的凌晨
            out.at = _at(day + timedelta(days=1), h24 % 24, mi, tz)
        elif nearest_week:
            out.at = daylight(options(day + timedelta(days=7))) if not sure else options(day + timedelta(days=7))[0]
        else:
            out.at, out.past = max(opts), True
        return
    out.at = opts[0] if sure else daylight(opts)
    out.past = out.at <= now


def timeish(text: str) -> bool:
    """這段話有沒有提到時間（規則看得懂的，或「下班」「聖誕節」這類）。"""
    s = norm(text)
    if _RE_TIMEISH.search(s):
        return True
    return parse_when(s, datetime(2026, 1, 1, 12, 0).astimezone()).found


def _parse_iso(s: str, now: datetime) -> datetime | None:
    m = _RE_ISO.search(norm(s))
    d = _mkdate(int(m[1]), int(m[2]), int(m[3])) if m and m[4] else None
    if d is None or int(m[4]) > 23 or int(m[5]) > 59:
        return None
    t = _at(d, int(m[4]), int(m[5]), now.tzinfo)
    return t if t > now else None


def settle(when: str, iso: str, repeat: str, *, said: str, context: str, now: datetime,
           base: datetime | None = None, cue: str = "", default_hm: tuple[int, int] = (10, 0)) -> When:
    """把「規則解析」和「模型換算」合成最後的時間。

    規則看得懂就用規則的；只有早晚不明（七點）才參考模型；規則完全認不出（「下班前」）才用模型換算的時間。
    said：對方這句話（只有一件事時才給，模型漏抄時間時用它補）。context：最近對話，只用來確認真的有提過時間。
    """
    w = parse_when(when, now, base=base, cue=cue, default_hm=default_hm) if (when or "").strip() else When()
    if not w.found and said:
        w = parse_when(said, now, base=base, cue=cue, default_hm=default_hm)
    t = _parse_iso(iso, now) if iso else None
    if t is not None and not timeish(f"{when}\n{said}\n{context}"):
        t = None                                     # 對方根本沒提時間，是模型自己猜的
    if w.unsupported or w.past:
        return w
    if w.at is None:
        if w.shift > 0 and base is None and not (w.has_date or w.has_time):
            w.at, w.relative = _plus(now, w.shift), True      # 「晚半小時再叫我」
        elif not w.found and t is not None:
            w.at, w.has_date, w.has_time, w.vague = t, True, True, True
    elif w.ambiguous and t is not None and not w.shift:
        same_clock = t.minute == w.at.minute and t.hour % 12 == w.at.hour % 12
        odd = t.hour < 6 <= w.at.hour                # 規則說白天、模型說凌晨：不信模型
        if same_clock and not odd:
            if w.repeat:
                w.at = next_at(w.repeat, t.hour, t.minute, now) or w.at
            elif t.date() == w.at.date() or (not w.has_date and (t - now) <= timedelta(days=2)):
                w.at = t
    if w.at is not None and not w.repeat and repeat not in ("", "none") and not w.relative \
            and re.search(r"每|天天|平日|固定|以後|都|定期|習慣|every", norm(f"{when}\n{said}")):
        r = repeat_from_word(repeat, w.at)
        if r:
            w.repeat = r
            w.at = next_at(r, w.at.hour, w.at.minute, now) or w.at
    return w


# ---------------------------------------------------------------- 說法
def clock_label(t: datetime) -> str:
    h = t.hour
    part = ("凌晨" if h < 5 else "早上" if h < 11 else "中午" if h < 13 else "下午" if h < 18 else "晚上")
    return f"{part}{h % 12 or 12}:{t.minute:02d}"


def day_label(t: datetime, now: datetime) -> str:
    wd = "一二三四五六日"[t.weekday()]
    n = (t.date() - now.date()).days
    full = f"{t.month}月{t.day}日 週{wd}" if t.year == now.year else f"{t.year}年{t.month}月{t.day}日 週{wd}"
    name = {0: "今天", 1: "明天", 2: "後天"}.get(n)
    return name if n == 0 else f"{name}（{full}）" if name else full


def when_label(t: datetime, now: datetime, repeat: str = "") -> str:
    if repeat:
        return f"{repeat_label(repeat)}{clock_label(t)}"
    d = day_label(t, now)
    return f"{d}{'' if d.endswith(('天', '）')) else ' '}{clock_label(t)}"


def repeat_label(repeat: str) -> str:
    kind, _, arg = (repeat or "").partition(":")
    if kind == "daily":
        return "每天"
    if kind == "weekly":
        if arg == "0,1,2,3,4":
            return "平日（週一到週五）"
        if arg == "5,6":
            return "每個週末"
        return "每週" + "、".join("一二三四五六日"[int(x)] for x in arg.split(","))
    if kind == "monthly":
        return "每月最後一天" if arg == "31" else f"每月{arg}號"
    if kind == "yearly":
        mo, dd = arg.split("-")
        return f"每年{mo}月{dd}日"
    return ""


def mentions_time(text: str, t: datetime) -> bool:
    """回覆裡有沒有把幾點講出來（15:00、3點、三點都算）。"""
    s = norm(text)
    h12 = t.hour % 12 or 12
    cn = ("零一二三四五六七八九十"[h12] if h12 <= 10 else "十" + "一二"[h12 - 11])
    names = {str(t.hour), str(h12), cn, "兩" if h12 == 2 else cn}
    if h12 == 12 and t.hour == 12 and "中午" in s:
        return True
    return any(re.search(rf"(?<![\d{_C}]){n}\s*(?:點|:|時(?!間))", s) for n in names)


# ---------------------------------------------------------------- 文字
MAX_TEXT = 80
_LEAD = re.compile(r"^(?:(?:早上好|晚上好|下午好|早安|晚安|哈囉|嗨|以後|幫我|請|麻煩|拜託|可以|能不能|可不可以|記得|到時候?|要|再|就|然後|"
                   r"那|你|妳|欸|誒|嘿|喂|好|嗯|對了|順便|大概|大約|差不多|左右|[設定調]一?個|at\b|to\b)[，, ]*)+")
_CALL = re.compile(r"(?:記得|幫我|請|麻煩|拜託|可以|能不能|可不可以|再|就|要|你|妳|來|用)*"
                   r"(?:提醒(?:一下)?\s*(?:我|人家)?|(?:叫醒?|通知|喊|吵醒?|催|敲|戳)(?:一下)?(?:我|人家)|(?:call|cue|ping|tag)\s*(?:我|me)|remind\s*me)"
                   r"(?:一下|一聲)?\s*(?:要記得|記得要?|要|去|該|to\b)?|(?:設|定|調)?(?:一?個)?鬧鐘|"
                   r"(?:別|不要|不)讓我忘(?:記|了)?(?:要|去)?|跟我[說講](?:一聲|一下)?")
_TAIL = re.compile(r"(?:好嗎|好不好|可以嗎|可不可以|行嗎|謝謝你?|感謝|感恩|拜託了?|麻煩了?|喔|哦|噢|啊|啦|嗎|吧|呢|欸|哈+|~|!|！|\?|？|。|，|,|\s)+$")


def clean_text(s: str) -> str:
    """要提醒的事：去掉標註、引號、換行，限制長度。"""
    s = re.sub(r"<[@#][!&]?\d+>|@everyone|@here", "", s or "")
    s = re.sub(r"\s+", " ", s).strip(" \t\"'「」『』“”。，,.!！~～:：-")
    return s[:MAX_TEXT].strip()


def strip_request(text: str, spans, names=()) -> str:
    """規則版的「要提醒什麼」：拿掉時間、「提醒我」和語尾，剩下的就是內容。"""
    s = text or ""
    for a, b in sorted(spans, reverse=True):
        s = s[:a] + " " + s[b:]
    for n in names:
        if n:
            s = s.replace(n, " ")
    s = _CALL.sub(" ", s)
    parts = [p for p in re.split(r"[\n，,。;；！!？?]+", s)]
    parts = [_TAIL.sub("", _LEAD.sub("", p.strip())).strip(" 的在到於~～") for p in parts]
    return clean_text(" ".join(p for p in parts if p))


def to_you(text: str) -> str:
    """「我媽生日」→「你媽生日」：把他的說法換成角色對他說的話（給固定句型用；模型自己會換）。"""
    return re.sub(r"(?<!自)我|[你妳]", lambda m: "你" if m.group() == "我" else "我", text)


_STOP = set("的了我你妳他她要去一下跟和在是有個這那記得喔啊啦嗎吧把就來到先再也都該會給用好不很又 ")


def covers(message: str, text: str) -> bool:
    """提醒訊息裡真的有講到那件事嗎（共用任一個有意義的字就算）。沒有內容的提醒永遠算有。"""
    msg, t = norm(message).lower(), norm(text).lower()
    words = re.findall(r"[a-z0-9]{2,}", t)
    if any(w in msg for w in words):
        return True
    chars = {c for c in t if "\u4e00" <= c <= "\u9fff" and c not in _STOP}
    if not chars and not words:
        return True
    return any(c in msg for c in chars)


def same_thing(a: str, b: str) -> bool:
    x, y = (re.sub(r"[\W_]+", "", norm(s)) for s in (a, b))
    return x == y or bool(x and y and (x in y or y in x))


# ---------------------------------------------------------------- 要不要多花一次呼叫去理解（便宜的規則）
_STRONG = re.compile(r"提醒|鬧鐘|叫醒|remind|wake\s*me|別讓我忘|不要讓我忘|叫我起|記得(?:要)?(?:叫|喊|call|敲|戳)我?")
_WEAK = re.compile(r"(?:叫|喊|吵|催|盯|敲|戳|踢|標|通知|call|cue|ping|tag)(?:一下|醒)?\s*(?:我|人家)|(?:跟|和)我[說講](?:一聲|一下)?|說一聲|告訴我")
_CHANGE = re.compile(r"改|換|取消|不用|不要|不必|算了|延|提早|提前|晚一?點|早一?點|等等|等一?下|待會|再|還沒|記錯|不對|刪")
CANCEL = re.compile(r"(?:取消|不用|不要|不必|別|刪掉?|關掉?|算了).{0,8}(?:提醒|叫我|鬧鐘|喊我|通知)|(?:提醒|鬧鐘).{0,6}(?:取消|刪|關掉|不用了|算了)")
_NOT_REQUEST = re.compile(r"昨天|剛剛|剛才|謝謝|感謝|提醒了|叫了我|有提醒|沒提醒|會提醒我|他|她|媽|爸|老闆|同事|別人")


def strong_trigger(text: str) -> bool:
    return bool(_STRONG.search(norm(text)))


def weak_trigger(text: str) -> bool:
    return bool(_WEAK.search(norm(text)))


def change_words(text: str) -> bool:
    return bool(_CHANGE.search(norm(text)))


def looks_like_request(text: str) -> bool:
    """模型不能用時，規則敢不敢自己記下來：要明確在請你提醒，而且不像在講別人或過去的事。"""
    s = norm(text)
    return bool((_STRONG.search(s) or _WEAK.search(s)) and not _NOT_REQUEST.search(s) and not CANCEL.search(s))


# ---------------------------------------------------------------- 儲存（scheduled_actions，kind='reminder'）
class ReminderBook:
    def __init__(self, db, clock):
        self.db, self.clock = db, clock

    @staticmethod
    def unpack(row: dict) -> dict:
        r = dict(row)
        try:
            p = json.loads(r.get("payload_json") or "{}")
        except ValueError:
            p = {}
        r["p"] = p
        r["text"] = str(p.get("text") or "")
        r["repeat"] = p.get("repeat") if valid_repeat(p.get("repeat") or "") else ""
        r["repeat"] = r["repeat"] or ""
        r["guild_id"] = p.get("guild_id")
        r["tz"] = p.get("tz") or ""
        return r

    async def add(self, *, char_id: str, user_id: int, channel_id: int, guild_id, text: str, at: float,
                  repeat: str, tz: str, src_msg: int | None = None, name: str = "") -> int:
        payload = {"text": text, "repeat": repeat, "tz": tz, "guild_id": guild_id, "src_msg": src_msg,
                   "name": name, "created_at": self.clock.now(), "orig_due": float(at)}
        return await self.db.execute(
            "INSERT INTO scheduled_actions(character_id, user_id, channel_id, kind, due_at, payload_json, status) "
            "VALUES(?,?,?,?,?,?, 'pending')",
            (char_id, user_id, channel_id, KIND, float(at), json.dumps(payload, ensure_ascii=False)))

    async def get(self, rid: int) -> dict | None:
        r = await self.db.fetchone("SELECT * FROM scheduled_actions WHERE id=? AND kind=?", (int(rid), KIND))
        return self.unpack(r) if r else None

    async def active(self, char_id: str, user_id: int, *, guild_id=None) -> list[dict]:
        """還沒到的提醒。guild_id 給了就只列在那個伺服器交代的（私訊裡說的不能在群組漏出去）。"""
        rows = await self.db.fetchall(
            "SELECT * FROM scheduled_actions WHERE kind=? AND status='pending' AND character_id=? AND user_id=? "
            "ORDER BY due_at", (KIND, char_id, user_id))
        out = [self.unpack(r) for r in rows]
        return out if guild_id is None else [r for r in out if r["guild_id"] == guild_id]

    async def recent_sent(self, char_id: str, user_id: int, within_s: float, *, guild_id=None) -> list[dict]:
        """剛剛才提醒過的（「再十分鐘叫我」要知道是哪件事）。"""
        rows = await self.db.fetchall(
            "SELECT * FROM scheduled_actions WHERE kind=? AND character_id=? AND user_id=? "
            "AND status IN ('done','pending') ORDER BY id DESC LIMIT 40", (KIND, char_id, user_id))
        since = self.clock.now() - within_s
        out = [r for r in map(self.unpack, rows) if float(r["p"].get("sent_at") or 0) >= since]
        if guild_id is not None:
            out = [r for r in out if r["guild_id"] == guild_id]
        return sorted(out, key=lambda r: -float(r["p"]["sent_at"]))

    async def due(self, before: float) -> list[dict]:
        rows = await self.db.fetchall(
            "SELECT * FROM scheduled_actions WHERE status='pending' AND due_at<=? AND kind=? ORDER BY due_at",
            (before, KIND))
        return [self.unpack(r) for r in rows]

    async def save(self, r: dict, *, at: float | None = None, status: str | None = None, **changes) -> None:
        """更新一筆（changes 寫進 payload）。只動還沒結束的，避免蓋掉同時發生的取消。"""
        p = {**r["p"], **changes}
        await self.db.execute(
            "UPDATE scheduled_actions SET due_at=?, payload_json=?, status=? WHERE id=? AND status='pending'",
            (float(at if at is not None else r["due_at"]), json.dumps(p, ensure_ascii=False),
             status or "pending", r["id"]))

    async def cancel(self, char_id: str, user_id: int, rid: int) -> dict | None:
        r = await self.get(rid)
        if not r or r["status"] != "pending" or r["character_id"] != char_id or int(r["user_id"]) != int(user_id):
            return None
        await self.db.execute("UPDATE scheduled_actions SET status='cancelled' WHERE id=? AND status='pending'", (r["id"],))
        return r

    async def purge(self, char_id: str, user_id: int) -> int:
        """/memory forget-all：連提醒的內容一起刪掉。回傳刪掉幾個還沒到的。"""
        n = len(await self.active(char_id, user_id))
        await self.db.execute("DELETE FROM scheduled_actions WHERE kind=? AND character_id=? AND user_id=?",
                              (KIND, char_id, user_id))
        for kind in ("remnote", "remask"):         # 還沒跟對方講的結果、還在等他說時間的問題
            key = f"{kind}:{char_id}:{user_id}:"
            await self.db.execute("DELETE FROM kv WHERE substr(key, 1, ?)=?", (len(key), key))
        return n
