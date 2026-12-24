"""時間節奏的共用分佈：有尾巴的延遲、範圍外重抽、軟上限、起床到看手機、讀訊息的時間。

人的反應時間不是均勻分佈：大多集中在某個典型值，偶爾拖很久（長尾），也不會剛好卡在某個上下限。
這裡的函式都只用傳入的 rng（或由字串種子建的確定性 rng），方便測試重現。
"""
from __future__ import annotations

import math
import random

from companion.types import Obj


def lognormal(rng, median: float, sigma: float) -> float:
    """對數常態：median 為中位數，sigma 為對數空間的標準差（越大尾巴越長）。"""
    return median * math.exp(rng.gauss(0.0, sigma))


def bounded_lognormal(rng, median: float, sigma: float, lo: float, hi: float, tries: int = 6) -> float:
    """對數常態，但落在 [lo, hi] 外就重抽；重抽 tries 次都不行才 clamp（避免兩端堆積成尖峰）。"""
    x = median
    for _ in range(max(1, tries)):
        x = lognormal(rng, median, sigma)
        if lo <= x <= hi:
            return x
    return max(lo, min(hi, x))


def tailed_delay(rng, lo: float, hi: float, *, tail: float = 2.5, floor_frac: float = 0.6) -> float:
    """取代 U(lo, hi)：中位數在 lo、hi 的幾何平均，約九成落在 [lo, hi]，
    往上有尾巴（最多 hi*tail）、往下稍微超出（最少 lo*floor_frac）。"""
    lo, hi = float(min(lo, hi)), float(max(lo, hi))
    if lo <= 0 or hi <= lo:
        return max(0.0, lo)
    median = math.sqrt(lo * hi)
    sigma = math.log(hi / lo) / 3.3          # ±1.645σ ≈ [lo, hi]
    return bounded_lognormal(rng, median, sigma, lo * floor_frac, hi * tail)


def soft_cap(x: float, cap: float, room: float, rng=None, jitter: float = 0.35) -> float:
    """軟上限：x ≤ cap 原樣；超過後增長遞減，漸近於 cap + room（不會剛好卡在 cap）。
    有給 rng 時，漸近值本身帶小隨機（room 乘上 1 - jitter·U(0,1)）：遠超過上限的值不會全擠在 cap+room 附近成尖峰。"""
    if x <= cap or room <= 0:
        return x if room > 0 else min(x, cap)
    if rng is not None and jitter > 0:
        room *= 1.0 - max(0.0, min(0.9, jitter)) * rng.random()
    return cap + room * (1.0 - math.exp(-(x - cap) / room))


def seeded_rng(*parts) -> random.Random:
    """由字串組出的確定性 rng（str 種子在不同行程間結果一致，不受 PYTHONHASHSEED 影響）。"""
    return random.Random(":".join(str(p) for p in parts))


# ---------------------------------------------------------------- 起床到看手機
WAKE_PHONE_MAX_S = 2 * 3600.0


def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, Obj):
        return obj.get(key, default)
    if isinstance(obj, dict):
        return obj.get(key, default)
    return default


def wake_phone_median_min(char) -> float:
    """起床後多久才滑手機回訊息（中位數，分鐘）。reply_style.wake_phone_min 可指定；
    沒指定就用 temperament：越愛社交越早看手機（約 10–40 分）。"""
    rs = _get(char, "reply_style")
    v = _get(rs, "wake_phone_min")
    if v is not None:
        try:
            return max(1.0, float(v))
        except (TypeError, ValueError):
            pass
    soc = _get(_get(char, "temperament"), "sociability", 0.5)
    try:
        soc = max(0.0, min(1.0, float(soc)))
    except (TypeError, ValueError):
        soc = 0.5
    return 40.0 - 30.0 * soc


def wake_phone_delay(char, rng) -> float:
    """睡醒 → 真的拿起手機看訊息的秒數：對數常態、有長尾，上限約 2 小時（範圍外重抽）。"""
    med = wake_phone_median_min(char) * 60.0
    return bounded_lognormal(rng, med, 0.6, 60.0, WAKE_PHONE_MAX_S)


def wake_user_stagger(rng) -> float:
    """同一次起床，不同人的待回訊息錯開：每位各自再晚一點（中位數約 3 分鐘，最多 25 分鐘）。"""
    return bounded_lognormal(rng, 180.0, 0.8, 10.0, 1500.0)


def wake_due(char, uid: int, wake_at: float) -> float:
    """待回訊息的到期時間 = 睡醒 + 看手機延遲（同一次起床對所有人一樣）+ 每位使用者自己的抖動。
    用確定性種子：同一人同一次起床重排（多則訊息合併）時算出來的時間不變。"""
    cid = _get(char, "id", "")
    base = wake_phone_delay(char, seeded_rng("wake", cid, round(wake_at)))
    stagger = wake_user_stagger(seeded_rng("wake_user", cid, uid, round(wake_at)))
    return wake_at + base + stagger


# ---------------------------------------------------------------- 讀訊息的時間
def read_delay(text: str, rng) -> float:
    """看完對方訊息要的時間：每 10 個字約 0.3–0.8 秒，很短；超過 8 秒後軟上限，最多 12 秒。
    長訊息不會一律剛好 12.00 秒（漸近值帶小隨機）。"""
    n = len(text or "")
    if n <= 0:
        return 0.0
    per10 = bounded_lognormal(rng, 0.5, 0.3, 0.3, 0.8)
    return min(12.0, soft_cap(n / 10.0 * per10, 8.0, 4.0, rng))


# ---------------------------------------------------------------- 作息抖動
SCHED_DRIFT_SHARE = 0.45     # 整天一起偏早/偏晚的部分（乘上 jitter_min）
SCHED_LOCAL_SHARE = 0.8      # 每個時段起訖各自的抖動部分
SCHED_DRIFT_CARRY = 0.6      # 前一天的偏移帶到今天的比例：整天偏移本身相鄰兩天相關約 0.6；
                             # 但每個起訖還疊了各自的抖動（約佔一半變異），單一起訖時刻的相鄰日相關實測約 0.2–0.25
SCHED_TAIL_MAX = 2.2         # 單一起訖的抖動最多 ±2.2 × jitter_min（尾巴，但不會離譜）


def tailed_jitter(rng, j: float) -> float:
    """取代 U(-j, j)：只抽一次 rng.random()（擲骰次數不變），用邏輯斯分佈的反函數：
    大多落在 ±j 內、偶爾超出（有尾巴），標準差跟 U(-j, j) 差不多。"""
    u = rng.random()
    if j <= 0:
        return 0.0
    u = min(max(u, 1e-9), 1.0 - 1e-9)
    x = (j / math.pi) * math.log(u / (1.0 - u))      # 邏輯斯，標準差 = j/√3（與 U(-j, j) 相同）
    return max(-SCHED_TAIL_MAX * j, min(SCHED_TAIL_MAX * j, x))


def _drift_z(cid, date_str: str) -> float:
    return seeded_rng("sched_drift", cid, date_str).gauss(0.0, 1.0)


def day_drift(cid, date_str: str) -> float:
    """這一天整體偏早/偏晚（標準化，約 N(0,1)）：今天自己的一份 + 前一天的一部分。
    前一天晚睡 → 隔天也傾向晚起。用日期種子，不吃排程 rng。"""
    import datetime as _dt
    try:
        prev = (_dt.date.fromisoformat(date_str) - _dt.timedelta(days=1)).isoformat()
    except (TypeError, ValueError):
        return 0.0
    c = SCHED_DRIFT_CARRY
    return c * _drift_z(cid, prev) + math.sqrt(1.0 - c * c) * _drift_z(cid, date_str)


def schedule_jitter(rng, jits: list[float], cid, date_str: str) -> list[list[int]]:
    """每個時段起訖的抖動（分鐘，整數）：整天共同的偏移（跟前一天相關）+ 各自有尾巴的抖動。
    每個時段仍只擲兩次 rng（與舊版 U(-j, j) 擲骰次數相同）；jitter_min 0 永遠是 0。"""
    drift = day_drift(cid, date_str)
    out = []
    for j in jits:
        j = max(0.0, float(j or 0.0))
        a, b = tailed_jitter(rng, j), tailed_jitter(rng, j)
        base = SCHED_DRIFT_SHARE * j * drift
        out.append([round(base + SCHED_LOCAL_SHARE * a), round(base + SCHED_LOCAL_SHARE * b)])
    return out


# ---------------------------------------------------------------- 危機秒回、按表情前的閱讀時間
CRISIS_DELAY = (2.2, 0.45, 1.0, 5.0)    # 危機秒回：對數常態（中位數, sigma, 下限, 上限），上限 5 秒不變（範圍外重抽，不 clamp）


def crisis_delay(rng) -> float:
    """危機訊息的回覆延遲：1–5 秒，但不是均勻分佈（多半兩秒左右，偶爾三四秒），上限 5 秒照舊。"""
    return bounded_lognormal(rng, *CRISIS_DELAY)


REACT_DELAY = (4.5, 0.6, 1.2, 25.0)       # 點開、看完、按表情：多半 2–20 秒
REACT_TAIL_P = 0.07                      # 偶爾看到了但晚一點才按（滑去別的地方又回來）
REACT_TAIL = (40.0, 0.6, 15.0, 240.0)


def react_delay(text: str, rng) -> float:
    """按表情前的時間 = 讀訊息 + 找表情、按下去（對數常態）；偶爾拖一下（長尾，最多約 4 分鐘）。
    舊版有空時一律秒按，跟真人「看到才按」差很多。"""
    d = read_delay(text, rng) + bounded_lognormal(rng, *REACT_DELAY)
    if rng.random() < REACT_TAIL_P:
        d += bounded_lognormal(rng, *REACT_TAIL)
    return d


# ---------------------------------------------------------------- 字數軟上限
SOFT_LIMIT = (1.05, 0.17)       # 每次的實際上限 = 原上限 × 對數常態（中位數, sigma）
SOFT_LIMIT_FROM = 0.75          # 上限範圍的下緣（原上限 × 0.75）
SOFT_LIMIT_TO = 1.45            # 上緣（原上限 × 1.45）


def soft_char_limit(limit: int, rng) -> int:
    """回覆字數的軟上限：每次重抽一個「這次大概寫到多長就收」，落在原上限的 0.75–1.45 倍、多半在 1 倍附近。
    舊版 short 一律切在 19 字，約 5% 的回覆剛好卡在 19 字，長度直方圖在那裡是一道斷崖。"""
    f = bounded_lognormal(rng, SOFT_LIMIT[0], SOFT_LIMIT[1], SOFT_LIMIT_FROM, SOFT_LIMIT_TO)
    return max(1, int(round(limit * f)))
