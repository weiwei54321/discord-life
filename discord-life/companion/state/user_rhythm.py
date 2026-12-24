"""學對方的作息：只看對方自己傳訊息的「時間」（不看內容），推估平常幾點開始出現、幾點後就沒聲音、大概睡哪一段。

用在三個地方，都不多呼叫模型：
1. 主動訊息的頻率倍率（rhythm_mult）：對方平常醒著聊天的時段多一點，平常在睡的時段少很多；還不知道 = 1。
2. 私訊裡對方在「不像他」的時間出現（比平常晚很多還醒著、比平常早很多起床）→ 一天最多一次，多給模型一句提示。
3. /debug rhythm 用的人看得懂的描述（describe）。

上半部是純函式（好測）；RhythmMixin 給 Pipeline 繼承。時間一律走 ctx.clock、隨機走 ctx.rng。
對方的作息只會出現在私訊的提示詞裡，伺服器裡一律不放。
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from datetime import tzinfo as _TzInfo
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

FALLBACK_TZ = "Asia/Taipei"
BINS = 48                       # 半小時一格
BIN_MIN = 1440 // BINS
LOOKBACK_DAYS = 42              # 往回看幾天的訊息
HALF_LIFE_DAYS = 14.0           # 越近的日子越重要：兩週前的一天只算一半
MIN_DAYS = 7                    # 少於這麼多天或這麼多則 → 還不知道（unknown）
MIN_MSGS = 40
MIN_DAY_MSGS = 3                # 算「幾點開始、幾點收工」時，優先只用那天講超過這麼多句的日子
LOW_FRAC_PEAK = 0.2             # 低活動 = 低於最高時段的這個比例 …
LOW_FRAC_MEAN = 0.5             # … 而且低於平均的這個比例（取兩者較嚴的）…
LOW_ABS = 0.08                  # … 不過「不到一成的日子會出現」一律算低活動（偶爾熬夜一晚不會把睡覺時段打斷）
MIN_SLEEP_BINS = 6              # 低活動區段至少三小時才算睡覺時段
LONG_SLEEP_BINS = 24            # 超過十二小時：邊界很模糊（例如只在晚上出現的人），不判斷「早起」
NIGHT_BONUS = 0.6               # 挑睡覺時段時，深夜的格子加分（免得把「上班時間不講話」當成睡覺）
CACHE_TTL_S = 6 * 3600.0
MAX_ROWS = 6000
LATE_MARGIN_MIN = 90            # 比平常最後一則晚這麼多分鐘以上 → 算「特別晚」
EARLY_MARGIN_MIN = 90           # 比平常第一則早這麼多分鐘以上 → 算「特別早」
LATE_SPAN_MIN = 360             # 「特別晚」只算到平常最後一則之後六小時內（再晚就分不清是熬夜還是作息整個不一樣）
EARLY_SPAN_MIN = 360            # 「特別早」只算平常第一則之前六小時內
UNUSUAL_FRAC = 0.5              # 這個時段的活動量高於平均的這個比例 → 對方其實常在這時出現，不算反常
STILL_UP_GAP_MIN = 120          # 往回看訊息，間隔不超過這麼久就算「一直醒著」
FRESH_S = 30 * 60.0             # 回覆離對方傳訊息超過這麼久（晚回、睡醒才回）就不提
HINT_GAP_S = 10 * 3600.0        # 同一個角色對同一個人，兩次作息提示至少隔這麼久
SPARK = "▁▂▃▄▅▆▇█"
AXIS = "0     6     12    18    "  # 對齊 24 格 sparkline 的刻度

LATE_HINT = ("對方平常這個時間早就睡了，今天特別晚還醒著。可以順口關心一下（像問怎麼還沒睡），一句就好；"
             "不要說教、不要催對方去睡，也不要提到你有在注意對方幾點睡。")
EARLY_HINT = ("對方今天比平常早起。可以順口提一下（像問怎麼這麼早），一句就好，不用追問，"
              "也不要提到你有在注意對方幾點起床。")


def _zone(tz) -> _TzInfo:
    if isinstance(tz, _TzInfo):
        return tz
    try:
        return ZoneInfo(str(tz or FALLBACK_TZ))
    except Exception:
        return ZoneInfo(FALLBACK_TZ)


def _tz_name(z: _TzInfo) -> str:
    return getattr(z, "key", None) or str(z)


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _minute(dt: datetime) -> int:
    return dt.hour * 60 + dt.minute


@dataclass
class Rhythm:
    """一個人的作息。時間都是「一天中的第幾分鐘」（對方自己的時區）。"""
    known: bool = False
    days: int = 0                                # 有傳訊息的天數
    msgs: int = 0                                # 訊息數（去重後）
    conf: float = 0.0                            # 把握度 0..1；不知道 = 0
    hist: list[float] = field(default_factory=lambda: [0.0] * BINS)   # 每半小時「有出現的日子比例」（加權、平滑過）
    sleep: tuple[int, int] | None = None         # 睡覺時段 [開始, 結束)，可以跨午夜（開始 > 結束）
    wake: int | None = None                      # 平常第一則訊息
    last: int | None = None                      # 平常最後一則訊息
    split: int = 240                             # 「一天」從哪裡切：睡覺時段的中間（沒有就用最安靜的時段）
    tz: str = FALLBACK_TZ
    early_ok: bool = True                        # 睡覺時段太長、邊界太模糊時不判斷「早起」

    def in_sleep(self, minute: int) -> bool:
        if not self.sleep:
            return False
        s, e, m = self.sleep[0], self.sleep[1], int(minute) % 1440
        return s <= m < e if s < e else (m >= s or m < e)

    def pos(self, minute: int) -> int:
        """從「這一天的起點」（睡覺時段中間）算起過了幾分鐘：0 = 半夜最深的時候，越大越接近下一個半夜。"""
        return (int(minute) - self.split) % 1440

    def mean(self) -> float:
        return sum(self.hist) / len(self.hist) if self.hist else 0.0

    def level(self, minute: int) -> float:
        return self.hist[(int(minute) % 1440) // BIN_MIN] if self.hist else 0.0


# ---------------------------------------------------------------------- 直方圖
def recency_weight(age_s: float, half_life_days: float = HALF_LIFE_DAYS) -> float:
    if half_life_days <= 0:
        return 1.0
    return 0.5 ** (max(0.0, float(age_s)) / 86400.0 / float(half_life_days))


def circular_smooth(h: list[float], kernel: tuple[float, ...] = (1.0, 2.0, 1.0)) -> list[float]:
    """環狀平滑（最後一格的鄰居是第一格），總量不變。"""
    n, k = len(h), len(kernel)
    if n == 0 or k == 0:
        return list(h)
    tot, half = float(sum(kernel)), k // 2
    return [sum(kernel[j] * h[(i + j - half) % n] for j in range(k)) / tot for i in range(n)]


def activity_histogram(stamps, tz, now: float, *, half_life_days: float = HALF_LIFE_DAYS,
                       smooth: bool = True) -> list[float]:
    """每半小時一格：「這個時段有出現的日子」的加權比例（越近的日子越重）。

    同一天同一格不管傳幾則都只算一次，所以一次狂傳五十則不會把整張圖拉歪。值在 0..1。
    """
    z = _zone(tz)
    day_w: dict = {}
    cells: set = set()
    for t in stamps:
        dt = datetime.fromtimestamp(float(t), z)
        d = dt.date()
        day_w[d] = max(day_w.get(d, 0.0), recency_weight(now - float(t), half_life_days))
        cells.add((d, _minute(dt) // BIN_MIN))
    h = [0.0] * BINS
    total = sum(day_w.values())
    if total <= 0:
        return h
    for d, b in cells:
        h[b] += day_w[d]
    h = [v / total for v in h]
    return circular_smooth(h) if smooth else h


def _night(b: int) -> float:
    hr = b * BIN_MIN / 60.0
    if 1.0 <= hr < 7.0:
        return 1.0
    if hr >= 23.0 or hr < 1.0 or 7.0 <= hr < 9.0:
        return 0.5
    return 0.0


def sleep_window(h: list[float], *, low_frac_peak: float = LOW_FRAC_PEAK, low_frac_mean: float = LOW_FRAC_MEAN,
                 low_abs: float = LOW_ABS, min_bins: int = MIN_SLEEP_BINS,
                 night_bonus: float = NIGHT_BONUS) -> tuple[int, int] | None:
    """最長（深夜加分）的低活動區段 → (開始格, 結束格)，[開始, 結束)，可以跨午夜（開始 > 結束）。找不到 → None。"""
    n = len(h)
    peak = max(h) if h else 0.0
    if peak <= 0:
        return None
    thr = max(low_abs, min(low_frac_peak * peak, low_frac_mean * sum(h) / n))
    low = [v <= thr for v in h]
    if all(low) or not any(low):
        return None
    s0 = next(i for i in range(n) if not low[i])   # 從一個有活動的格子開始繞一圈，跨午夜的區段才不會被切成兩段
    best, run = None, []
    for k in range(1, n + 1):
        i = (s0 + k) % n
        if low[i]:
            run.append(i)
            continue
        if run:
            score = sum(1.0 + night_bonus * _night(b) for b in run)
            if best is None or score > best[0]:
                best = (score, run[0], len(run))
            run = []
    if best is None or best[2] < min_bins:
        return None
    return best[1], (best[1] + best[2]) % n


# ---------------------------------------------------------------------- 每天幾點開始、幾點收工
def weighted_median(pairs) -> float | None:
    pts = sorted((float(v), float(w)) for v, w in pairs if w > 0)
    if not pts:
        return None
    half, acc = sum(w for _, w in pts) / 2.0, 0.0
    for v, w in pts:
        acc += w
        if acc >= half:
            return v
    return pts[-1][0]


def _wmad(pairs, med: float) -> float:
    m = weighted_median([(abs(float(v) - med), w) for v, w in pairs])
    return m if m is not None else 0.0


def day_bounds(stamps, tz, now: float, split: int, half_life_days: float = HALF_LIFE_DAYS) -> list[tuple]:
    """把一天從 split 切開（半夜跨日的訊息算前一天），每天 →（第一則位置, 最後一則位置, 則數, 權重）。位置 = 離 split 幾分鐘。"""
    z = _zone(tz)
    per: dict = {}
    for t in stamps:
        dt = datetime.fromtimestamp(float(t), z) - timedelta(minutes=split)
        p, w = _minute(dt), recency_weight(now - float(t), half_life_days)
        d = per.get(dt.date())
        if d is None:
            per[dt.date()] = [p, p, 1, w]
        else:
            d[0], d[1], d[2], d[3] = min(d[0], p), max(d[1], p), d[2] + 1, max(d[3], w)
    return [tuple(v) for v in per.values()]


def compute_rhythm(stamps, tz, now: float, *, half_life_days: float = HALF_LIFE_DAYS,
                   min_days: int = MIN_DAYS, min_msgs: int = MIN_MSGS) -> Rhythm:
    """對方自己的訊息時間戳 → Rhythm。資料不夠 → known=False（unknown）。"""
    z = _zone(tz)
    pts = sorted(float(t) for t in stamps if t is not None and float(t) <= now)
    r = Rhythm(days=len({datetime.fromtimestamp(t, z).date() for t in pts}), msgs=len(pts), tz=_tz_name(z))
    if r.days < min_days or r.msgs < min_msgs:
        return r
    r.hist = activity_histogram(pts, z, now, half_life_days=half_life_days)
    win = sleep_window(r.hist)
    if win is not None:
        s, e = win[0] * BIN_MIN, win[1] * BIN_MIN
        length = (e - s) % 1440
        r.sleep, r.split, r.early_ok = (s, e), (s + length // 2) % 1440, length <= LONG_SLEEP_BINS * BIN_MIN
    else:   # 看不出睡覺時段：用最安靜的那半小時當一天的切點
        r.split = min(range(BINS), key=lambda b: (r.hist[b], -_night(b))) * BIN_MIN + BIN_MIN // 2
    bounds = day_bounds(pts, z, now, r.split, half_life_days)
    full = [b for b in bounds if b[2] >= MIN_DAY_MSGS]
    use = full if len(full) >= 5 else bounds
    first = [(b[0], b[3]) for b in use]
    last = [(b[1], b[3]) for b in use]
    fw, lw = weighted_median(first), weighted_median(last)
    if fw is None or lw is None:
        return r
    r.wake, r.last = (int(round(fw)) + r.split) % 1440, (int(round(lw)) + r.split) % 1440
    spread = (_wmad(first, fw) + _wmad(last, lw)) / 2.0
    coverage = math.sqrt(_clamp(r.days / 21.0)) * _clamp(r.msgs / 150.0) ** 0.3
    regular = _clamp(1.0 - (spread - 60.0) / 180.0)          # 每天差不到一小時 = 很規律；差到四小時 = 看不出來
    shape = (1.0 if r.early_ok else 0.7) if r.sleep else 0.4
    r.conf, r.known = round(coverage * regular * shape, 3), True
    return r


# ---------------------------------------------------------------------- 用途
def _local(r: Rhythm, local_dt: datetime) -> datetime:
    return local_dt.astimezone(_zone(r.tz)) if local_dt.tzinfo is not None else local_dt


def rhythm_mult(r: Rhythm | None, local_dt: datetime, *, sleep_mult: float = 0.2, active_max: float = 1.4) -> float:
    """主動訊息 hazard 的倍率：平常在睡 → 遠小於 1；平常常出現的時段 → 大於 1；不知道 → 1。依把握度往 1 拉。"""
    if r is None or not r.known or r.conf <= 0:
        return 1.0
    m = _minute(_local(r, local_dt))
    if r.in_sleep(m):
        raw = float(sleep_mult)
    else:
        mean = r.mean()
        ratio = r.level(m) / mean if mean > 0 else 1.0
        raw = _clamp(0.6 + 0.4 * ratio, 0.6, max(1.0, float(active_max)))
    return round(1.0 + _clamp(r.conf) * (raw - 1.0), 4)


def classify(r: Rhythm | None, minute: int, *, awake_min: float | None = None,
             late_margin: float = LATE_MARGIN_MIN, early_margin: float = EARLY_MARGIN_MIN) -> str:
    """對方在這個時間出現算不算反常 → "late"（比平常晚很多還醒著）/ "early"（比平常早很多起來）/ ""。

    awake_min = 對方從多久前就一直有在傳訊息（間隔不超過兩小時）；半夜那段分不清是「還沒睡」還是「早起」時用它判斷。
    """
    if r is None or not r.known or r.wake is None or r.last is None:
        return ""
    m = int(minute) % 1440
    in_sleep = r.in_sleep(m)
    mean = r.mean()
    if not in_sleep and mean > 0 and r.level(m) > UNUSUAL_FRAC * mean:
        return ""          # 這個時段對方其實常出現
    p, pw, pl = r.pos(m), r.pos(r.wake), r.pos(r.last)
    if (p >= pl + late_margin or (in_sleep and p > pl)) and p <= pl + LATE_SPAN_MIN:
        return "late"
    if r.early_ok and pw - EARLY_SPAN_MIN <= p <= pw - early_margin:
        if awake_min is not None and awake_min > p:
            return "late"  # 從半夜前就一直有在講話：不是早起，是還沒睡
        return "early"
    return ""


def adjust_kind(r: Rhythm | None, kind: str, minute: int, rng, *, tension: float = 0.0,
                min_conf: float = 0.5) -> str:
    """主動訊息種類照對方的作息微調：早安挑對方平常剛開始出現的時候、晚安挑對方平常快收工的時候。"""
    if r is None or not r.known or r.conf < min_conf or r.wake is None or r.last is None:
        return kind
    p, pw, pl = r.pos(minute), r.pos(r.wake), r.pos(r.last)
    near_wake = pw - 30 <= p <= pw + 120
    near_night = pl - 90 <= p <= pl + 15
    if kind == "good_morning" and not near_wake:
        return "share_life"     # 對方還沒起來，或早就醒很久了：這時說早安怪怪的
    if kind == "good_night" and not near_night:
        return "share_life"
    if tension >= 0.35 or kind not in ("share_life", "miss_you"):
        return kind
    if near_wake and rng.random() < 0.5 * r.conf:
        return "good_morning"
    if near_night and rng.random() < 0.5 * r.conf:
        return "good_night"
    return kind


# ---------------------------------------------------------------------- 給人看的描述（/debug rhythm）
def clock_text(minute: float) -> str:
    """一天中的第幾分鐘 → 「早上 9 點」「凌晨 1 點半」（取到半小時）。"""
    m = int(round(float(minute) / 30.0)) * 30 % 1440
    h, half = divmod(m, 60)
    tail = "點半" if half else "點"
    if h == 0:
        return f"半夜 12 {tail}"
    if h < 5:
        return f"凌晨 {h} {tail}"
    if h < 12:
        return f"早上 {h} {tail}"
    if h == 12:
        return f"中午 12 {tail}"
    if h < 18:
        return f"下午 {h - 12} {tail}"
    return f"晚上 {h - 12} {tail}"


def sparkline(h: list[float], width: int = 24) -> str:
    """把一天的活動量畫成 width 個字（預設一小時一格，從 0 點開始）。"""
    if not h or width <= 0:
        return ""
    step = len(h) / float(width)
    vals = []
    for i in range(width):
        a, b = int(round(i * step)), max(int(round(i * step)) + 1, int(round((i + 1) * step)))
        seg = [h[j % len(h)] for j in range(a, b)]
        vals.append(sum(seg) / len(seg))
    peak = max(vals)
    if peak <= 0:
        return SPARK[0] * width
    return "".join(SPARK[min(len(SPARK) - 1, int(v / peak * len(SPARK)))] for v in vals)


def describe(r: Rhythm | None) -> str:
    if r is None or not r.known:
        d, n = (r.days, r.msgs) if r is not None else (0, 0)
        return f"還不太知道對方的作息（目前 {d} 天、{n} 則；至少要 {MIN_DAYS} 天、{MIN_MSGS} 則）。"
    parts = []
    if r.wake is not None and r.last is not None:
        parts.append(f"通常{clock_text(r.wake)}左右開始傳訊息，{clock_text(r.last)}後就沒聲音了")
    if r.sleep and r.early_ok:
        parts.append(f"大概睡在{clock_text(r.sleep[0])}到{clock_text(r.sleep[1])}")
    elif r.sleep:          # 安靜的時段太長：不一定是在睡，只是不太出現
        parts.append(f"{clock_text(r.sleep[0])}到{clock_text(r.sleep[1])}幾乎不會出現")
    head = "，".join(parts) + "。" if parts else "看不太出固定的作息。"
    return "\n".join([head, f"把握度 {r.conf:.0%}（{r.days} 天、{r.msgs} 則，時區 {r.tz}）",
                      sparkline(r.hist), AXIS])


# ---------------------------------------------------------------------- Pipeline 用
class RhythmMixin:
    """需要宿主提供：ctx（db/clock/rng）、_b、_flag、_tz、_user_settings、_kv_get、_kv_set、_decision。"""

    async def _rhythm_tz(self, uid: int, *, tz: str | None = None, char=None) -> str:
        """對方自己的時區 → 角色的時區 → 設定檔的時區。"""
        if tz:
            return str(tz)
        try:
            st = await self._user_settings(uid)
        except Exception:
            st = {}
        if st.get("timezone"):
            return str(st["timezone"])
        if char is not None:
            return self._tz(char)
        return str(self._b("timezone", FALLBACK_TZ))

    async def _rhythm_floor(self, since: float) -> int:
        """第一則 created_at >= since 的訊息 id。messages 沒有時間索引，用 rowid 二分搜尋（每步只讀一列），一小時算一次。"""
        now = self.ctx.clock.now()
        memo = self.__dict__.get("_rhythm_floor_memo")
        if memo and 0 <= now - memo[0] < 3600 and memo[1] <= since:
            return memo[2]
        db = self.ctx.db
        row = await db.fetchone("SELECT MAX(id) AS hi FROM messages")
        if not row or row["hi"] is None:
            return 0
        lo, hi = 0, int(row["hi"]) + 1
        for _ in range(80):
            if lo >= hi:
                break
            mid = (lo + hi) // 2
            r = await db.fetchone("SELECT id, created_at FROM messages WHERE id>=? ORDER BY id LIMIT 1", (mid,))
            if r is None or float(r["created_at"] or 0.0) >= since:
                hi = mid
            else:
                lo = int(r["id"]) + 1
        self.__dict__["_rhythm_floor_memo"] = (now, since, lo)
        return lo

    async def _rhythm_stamps(self, uid: int, since: float) -> list[float]:
        """對方自己傳的訊息時間（所有角色、私訊和伺服器都算；同一則被好幾個角色記下只算一次）。"""
        floor = await self._rhythm_floor(since)
        rows = await self.ctx.db.fetchall(
            "SELECT created_at, discord_msg_id FROM messages WHERE id>=? AND role='user' AND author_id=? "
            "AND created_at>=? ORDER BY id DESC LIMIT ?", (floor, int(uid), since, MAX_ROWS))
        seen, out = set(), []
        for r in rows:
            t = float(r["created_at"] or 0.0)
            key = ("d", r["discord_msg_id"]) if r.get("discord_msg_id") else ("t", round(t))
            if key not in seen:
                seen.add(key)
                out.append(t)
        return out

    async def rhythm_profile(self, uid: int, *, tz: str | None = None, char=None, fresh: bool = False) -> Rhythm:
        """對方的作息（每人快取約六小時）。出錯或資料不夠 → known=False。"""
        name = await self._rhythm_tz(uid, tz=tz, char=char)
        cache = self.__dict__.setdefault("_rhythm_cache", {})
        now = self.ctx.clock.now()
        hit = cache.get((int(uid), name))
        ttl = float(self._b("rhythm_cache_h", CACHE_TTL_S / 3600.0)) * 3600.0
        if hit and not fresh and 0 <= now - hit[0] < ttl:
            return hit[1]
        prefs = await self.rhythm_prefs(uid)
        if prefs.get("off"):                       # 對方用 /memory rhythm 關掉了：當作不知道
            r = Rhythm(tz=_tz_name(_zone(name)))
            cache[(int(uid), name)] = (now, r)
            return r
        try:
            days = float(self._b("rhythm_lookback_days", LOOKBACK_DAYS))
            since = max(now - days * 86400.0, float(prefs.get("reset_at") or 0.0))   # 清除過：只看之後的訊息
            stamps = await self._rhythm_stamps(uid, since)
            r = compute_rhythm(stamps, name, now, half_life_days=float(self._b("rhythm_half_life_days",
                                                                              HALF_LIFE_DAYS)))
        except Exception:
            log.debug("rhythm profile failed", exc_info=True)
            r = Rhythm(tz=_tz_name(_zone(name)))
        cache[(int(uid), name)] = (now, r)
        return r

    async def _rhythm_mult(self, uid: int, now_ts: float, *, tz: str | None = None, char=None) -> float:
        """主動訊息 hazard 的倍率（tick_proactive 用）：對方平常醒著聊天 > 1，平常在睡遠小於 1，不知道 = 1。"""
        if not self._flag("rhythm_enabled"):
            return 1.0
        try:
            r = await self.rhythm_profile(uid, tz=tz, char=char)
            if not r.known:
                return 1.0
            local = datetime.fromtimestamp(float(now_ts), _zone(r.tz))
            return rhythm_mult(r, local, sleep_mult=float(self._b("rhythm_sleep_mult", 0.2)),
                               active_max=float(self._b("rhythm_active_max", 1.4)))
        except Exception:
            log.debug("rhythm mult failed", exc_info=True)
            return 1.0

    async def _rhythm_kind(self, uid: int, kind: str, local: datetime, *, tz: str | None = None, char=None,
                           tension: float = 0.0) -> str:
        """主動訊息種類照對方作息微調（早安/晚安挑對的時間）。不知道就原樣回傳，也不吃亂數。"""
        if kind not in ("good_morning", "good_night", "share_life", "miss_you") \
                or not self._flag("rhythm_enabled") or not self._flag("rhythm_greet_enabled"):
            return kind
        try:
            r = await self.rhythm_profile(uid, tz=tz, char=char)
            if not r.known:
                return kind
            return adjust_kind(r, kind, _minute(_local(r, local)), self.ctx.rng, tension=tension,
                               min_conf=float(self._b("rhythm_hint_min_conf", 0.5)))
        except Exception:
            log.debug("rhythm kind failed", exc_info=True)
            return kind

    async def _rhythm_awake_min(self, char, uid: int, at: float) -> float | None:
        """對方在這個私訊裡，從多久前就一直有在傳訊息（間隔不超過兩小時）。只讀最近幾十則，走 (character_id, scope_key, id) 索引。"""
        try:
            rows = await self.ctx.db.fetchall(
                "SELECT created_at FROM messages WHERE character_id=? AND scope_key=? AND role='user' "
                "ORDER BY id DESC LIMIT 60", (char.id, f"dm:{uid}"))
        except Exception:
            return None
        start = at
        for t in sorted((float(r["created_at"] or 0.0) for r in rows), reverse=True):
            if t > at:
                continue
            if start - t > STILL_UP_GAP_MIN * 60.0:
                break
            start = t
        return (at - start) / 60.0

    async def _rhythm_kv(self, key: str) -> dict:
        try:
            d = json.loads(await self._kv_get(key) or "{}")
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    async def _rhythm_hint(self, char, uid: int, in_guild: bool, now_local: datetime, *, at_ts: float | None = None,
                           rel=None, appraisal=None) -> str:
        """私訊裡對方在反常的時間出現 → 一句提示（同一個角色對同一個人，一天最多一次）；不然空字串。

        at_ts = 對方這則訊息的時間（Msg.created_at；沒給就用 now_local）。伺服器、對方難過、陌生人、吵架中一律不做。
        """
        if in_guild or not self._flag("rhythm_enabled") or not self._flag("rhythm_hint_enabled"):
            return ""
        try:
            if appraisal is not None and float(getattr(appraisal, "distress_level", 0.0) or 0.0) >= 0.5:
                return ""
            if rel is not None and (getattr(rel, "stage", "") == "stranger"
                                    or float(getattr(rel, "tension", 0.0) or 0.0) >= 0.35):
                return ""      # 不熟的人記得你幾點睡很怪；吵架中也不適合
            now = self.ctx.clock.now()
            at = float(at_ts) if at_ts else now
            if now - at > FRESH_S:
                return ""      # 晚回、睡醒才回：那時的事就別提了
            r = await self.rhythm_profile(uid, char=char)
            if not r.known or r.conf < float(self._b("rhythm_hint_min_conf", 0.5)):
                return ""
            local = datetime.fromtimestamp(at, _zone(r.tz)) if at_ts else _local(r, now_local)
            kind = classify(r, _minute(local), awake_min=await self._rhythm_awake_min(char, uid, at),
                            late_margin=float(self._b("rhythm_late_margin_min", LATE_MARGIN_MIN)),
                            early_margin=float(self._b("rhythm_early_margin_min", EARLY_MARGIN_MIN)))
            if not kind:
                return ""
            day = (local - timedelta(minutes=r.split)).date().isoformat()   # 半夜跨日還算同一天
            key = f"rhythm:{char.id}:{uid}"
            d = await self._rhythm_kv(key)
            if d.get("day") == day or now - float(d.get("ts") or 0.0) < HINT_GAP_S:
                return ""
            await self._kv_set(key, json.dumps({"day": day, "ts": now, "kind": kind}))
            await self._decision(char, uid, "rhythm_hint", kind=kind, conf=r.conf)
            return LATE_HINT if kind == "late" else EARLY_HINT
        except Exception:
            log.debug("rhythm hint failed", exc_info=True)
            return ""

    # ----- 使用者自己看得到、清得掉（/memory rhythm）-----
    async def rhythm_prefs(self, uid: int) -> dict:
        """{"reset_at": 清除的時間, "off": 是否不要學}；存在 kv 的 rhythm_user:<uid>。"""
        return await self._rhythm_kv(f"rhythm_user:{int(uid)}")

    def _rhythm_drop_cache(self, uid: int) -> None:
        cache = self.__dict__.setdefault("_rhythm_cache", {})
        for k in [k for k in cache if k[0] == int(uid)]:
            cache.pop(k, None)

    async def rhythm_forget(self, uid: int) -> None:
        """清除學到的作息：之前的訊息時間都不再拿來算（訊息本身不刪），快取和已經提示過的紀錄也清掉。"""
        prefs = await self.rhythm_prefs(uid)
        prefs["reset_at"] = self.ctx.clock.now()
        await self._kv_set(f"rhythm_user:{int(uid)}", json.dumps(prefs))
        await self.ctx.db.execute("DELETE FROM kv WHERE key LIKE ?", (f"rhythm:%:{int(uid)}",))
        self._rhythm_drop_cache(uid)

    async def rhythm_set_off(self, uid: int, off: bool) -> None:
        """不要學（off=True）/ 恢復學（off=False）。關掉時順便清掉已經學到的。"""
        if off:
            await self.rhythm_forget(uid)
        prefs = await self.rhythm_prefs(uid)
        prefs["off"] = bool(off)
        await self._kv_set(f"rhythm_user:{int(uid)}", json.dumps(prefs))
        self._rhythm_drop_cache(uid)

    async def rhythm_describe(self, uid: int, *, char=None) -> str:
        """/debug rhythm 用：重新算一次，回傳人看得懂的描述 + 24 格活動圖。"""
        try:
            return describe(await self.rhythm_profile(uid, char=char, fresh=True))
        except Exception:
            log.debug("rhythm describe failed", exc_info=True)
            return "作息資料讀取失敗。"
