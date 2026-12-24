"""真實天氣（Open-Meteo，免金鑰）。一次抓昨天～明天的逐時資料，全部角色共用；抓不到就當作不知道，絕不編。

只會送出 config.yaml 裡的經緯度，跟使用者無關。
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

log = logging.getLogger("companion.weather")

URL = "https://api.open-meteo.com/v1/forecast"
FIELDS = ("temperature_2m", "apparent_temperature", "precipitation", "precipitation_probability",
          "weather_code", "wind_gusts_10m")
STALE_S = 12 * 3600.0          # 超過這麼久沒更新成功，就當作不知道天氣
KINDS = ("rain", "heavy_rain", "thunder", "after_rain", "dry", "clear", "typhoon", "cold_wave", "cool", "hot", "offline")
_THUNDER = (95, 96, 99)


def _sky(code: Optional[float]) -> str:
    c = int(code) if code is not None else -1
    if c in _THUNDER:
        return "打雷下雨"
    if c in (65, 67, 82):
        return "下大雨"
    if c in (51, 53, 55, 56, 57, 61, 80):
        return "下小雨"
    if c in (63, 66, 81):
        return "下雨"
    if c in (71, 73, 75, 77, 85, 86):
        return "下雪"
    if c in (45, 48):
        return "起霧"
    return {0: "晴天", 1: "晴天", 2: "多雲", 3: "陰天"}.get(c, "")


def _feel(t: float) -> str:
    return ("很冷" if t <= 12 else "有點冷" if t <= 17 else "涼涼的" if t <= 21 else
            "很熱" if t >= 34 else "有點熱" if t >= 30 else "")


class Weather:
    def __init__(self, clock, *, latitude: float, longitude: float, place: str = "", refresh_min: float = 60,
                 transport: Any = None):
        self.clock = clock
        self.latitude, self.longitude, self.place = float(latitude), float(longitude), str(place or "")
        self.refresh_s = max(10.0, float(refresh_min)) * 60.0
        self.transport = transport          # 測試用
        self.fetched_at: Optional[float] = None
        self._h: dict[int, dict] = {}       # 整點 epoch → 欄位

    @classmethod
    def from_config(cls, cfg, clock) -> Optional["Weather"]:
        w = cfg.get("weather")
        if w is None or not w.get("enabled", True):
            return None
        try:
            return cls(clock, latitude=w.get("latitude"), longitude=w.get("longitude"), place=w.get("place", ""),
                       refresh_min=w.get("refresh_min", 60))
        except (TypeError, ValueError):
            log.warning("weather 的 latitude / longitude 不是數字，天氣功能停用")
            return None

    # ------------------------------------------------------------------ 抓資料
    async def refresh(self) -> bool:
        import httpx
        params = {"latitude": self.latitude, "longitude": self.longitude, "hourly": ",".join(FIELDS),
                  "past_days": 1, "forecast_days": 2, "timeformat": "unixtime", "timezone": "UTC"}
        try:
            async with httpx.AsyncClient(timeout=15, transport=self.transport) as c:
                r = await c.get(URL, params=params)
                r.raise_for_status()
                self.load(r.json())
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("抓天氣失敗（%s），先用舊的或當作不知道", type(e).__name__)
            return False

    def load(self, payload: dict) -> None:
        h = payload["hourly"]
        rows = {int(t): {k: h[k][i] if i < len(h.get(k) or []) else None for k in FIELDS}
                for i, t in enumerate(h["time"])}
        if not rows:
            raise ValueError("empty forecast")
        self._h, self.fetched_at = rows, self.clock.now()

    async def loop(self) -> None:
        while True:
            ok = await self.refresh()
            await self.clock.sleep(self.refresh_s if ok else min(600.0, self.refresh_s))

    # ------------------------------------------------------------------ 查詢（同步）
    def ready(self) -> bool:
        return self.fetched_at is not None and self.clock.now() - self.fetched_at <= STALE_S

    def _at(self, at: float) -> Optional[dict]:
        """at 那個小時的資料。氣象資料的雨量和降雨機率講的是「前一小時」，所以這兩項取下一個整點。"""
        if not self.ready():
            return None
        t = int(at // 3600) * 3600
        row = self._h.get(t)
        if row is None or row.get("temperature_2m") is None:
            return None
        nxt = self._h.get(t + 3600) or {}
        return {**row, **{k: nxt[k] for k in ("precipitation", "precipitation_probability") if nxt.get(k) is not None}}

    def temp_at(self, at: float) -> Optional[float]:
        r = self._at(at)
        return float(r["temperature_2m"]) if r else None

    @staticmethod
    def _wet(r: dict) -> bool:
        return float(r.get("precipitation") or 0.0) >= 0.3

    def matches(self, kind: str, at: float) -> Optional[bool]:
        """事件標的天氣在 at 那個小時對不對得上；None = 不知道。"""
        if kind == "offline":           # 只在沒開真實天氣時才會有的事（放颱風假、地震）：真假查不到就不說
            return False
        r = self._at(at)
        if r is None:
            return None
        rain, code = float(r.get("precipitation") or 0.0), int(r.get("weather_code") or 0)
        t, feel = float(r["temperature_2m"]), float(r.get("apparent_temperature") or r["temperature_2m"])
        gust, wet = float(r.get("wind_gusts_10m") or 0.0), self._wet(r)
        if kind == "after_rain":
            prev = self._at(at - 3600)
            return None if prev is None else (self._wet(prev) and not wet)
        return {"rain": wet, "heavy_rain": rain >= 4.0 or (wet and code in _THUNDER),
                "thunder": wet and code in _THUNDER, "dry": not wet,
                "clear": not wet and code <= 2 and t >= 16, "typhoon": gust >= 75 and wet,
                "cold_wave": t <= 12, "cool": feel <= 18, "hot": feel >= 33}.get(kind, True)

    def first_match(self, kind: str, start: float, end: float) -> tuple[Optional[bool], float]:
        """[start, end] 之間第一個對得上的時刻 → (True, 時刻)；都確定對不上 → (False, _)；有不知道的 → (None, _)。"""
        unknown, t = False, start
        while t <= end:
            m = self.matches(kind, t)
            if m:
                return True, t
            unknown |= m is None
            t = (math.floor(t / 3600) + 1) * 3600.0
        return (None if unknown else False), start

    def rain_soon(self, at: float, hours: int = 5) -> str:
        """'now' 正在下 / 'later' 幾小時內大概會下 / ''（不會下，或不知道）。"""
        r = self._at(at)
        if r is None:
            return ""
        if self._wet(r):
            return "now"
        for i in range(1, hours + 1):
            f = self._at(at + i * 3600)
            if f and self._wet(f) and float(f.get("precipitation_probability") or 0) >= 50:
                return "later"
        return ""

    def describe(self, at: float) -> str:
        """給提示詞的一句話；不知道就空字串。"""
        r = self._at(at)
        if r is None:
            return ""
        wet = self._wet(r)
        sky = _sky(r.get("weather_code"))
        if wet and "雨" not in sky and "雪" not in sky:
            sky = "下雨"
        elif not wet and sky.endswith("雨"):    # 天氣代碼是雨、但幾乎沒雨量
            sky = "陰天"
        t = float(r["temperature_2m"])
        feel = _feel(float(r.get("apparent_temperature") if r.get("apparent_temperature") is not None else t))
        s = "，".join(x for x in (sky, f"大約 {round(t)} 度", feel) if x)
        if self.rain_soon(at) == "later":
            s += "，晚點可能會下雨"
        return f"你那邊（{self.place}）外面現在：{s}。" if self.place else f"你那邊外面現在：{s}。"


# ---------------------------------------------------------------- 每個人自己的城市
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"


async def geocode(name: str, *, transport: Any = None) -> Optional[dict]:
    """城市名稱 → {label, lat, lon}。只送出城市名稱。台灣的地名優先（「高雄」不會跑到別的國家）。"""
    import httpx
    name = (name or "").strip()[:40]
    if not name:
        return None
    alt = name.replace("台", "臺")
    tries = list(dict.fromkeys([name, alt, *(n + "市" for n in (name, alt) if not n.endswith(("市", "縣")))]))
    found: dict = {}
    try:
        async with httpx.AsyncClient(timeout=10, transport=transport) as c:
            for q in tries:
                r = await c.get(GEO_URL, params={"name": q, "count": 10, "language": "zh", "format": "json"})
                r.raise_for_status()
                for x in r.json().get("results") or []:
                    found.setdefault(x.get("id"), x)
    except Exception as e:  # noqa: BLE001
        log.warning("查城市失敗（%s）", type(e).__name__)
        return None
    if not found:
        return None
    # 同名的小地方很多（屏東也有個「新竹」）：台灣優先，再挑人口最多的（沒有人口資料的排最後）
    best = sorted(found.values(), key=lambda x: (x.get("country_code") != "TW", -(x.get("population") or 0)))[0]
    label = _tw(best.get("name") or name)
    if best.get("country_code") != "TW" and best.get("country"):
        label += f"（{_tw(best['country'])}）"
    return {"name": name, "label": label, "lat": round(float(best["latitude"]), 2), "lon": round(float(best["longitude"]), 2)}


def _tw(s: str) -> str:
    """查到的地名有時是簡體字（东京都、台湾）：轉成繁體。"""
    try:
        from companion.behavior.postprocess import _opencc
        return _opencc().convert(s)    # 同一套轉換：台北不會變臺北
    except Exception:  # noqa: BLE001
        return s


class WeatherPool:
    """使用者自己設定的城市，各一份天氣（同一個座標共用）。用到才抓，一小時最多抓一次。"""

    def __init__(self, clock, *, refresh_min: float = 60, cap: int = 30, transport: Any = None):
        self.clock, self.refresh_min, self.cap, self.transport = clock, refresh_min, int(cap), transport
        self._w: dict[tuple, Weather] = {}
        self._tried: dict[tuple, float] = {}

    async def get(self, lat: float, lon: float, place: str = "") -> Optional[Weather]:
        key = (round(float(lat), 2), round(float(lon), 2))
        w = self._w.get(key)
        if w is None:
            if len(self._w) >= self.cap:
                self._w.pop(next(iter(self._w)))
            w = self._w[key] = Weather(self.clock, latitude=key[0], longitude=key[1], place=place,
                                       refresh_min=self.refresh_min, transport=self.transport)
        else:
            self._w[key] = self._w.pop(key)          # 最近用過的排到後面
        w.place = place or w.place
        now = self.clock.now()
        stale = w.fetched_at is None or now - w.fetched_at >= w.refresh_s
        if stale and now - self._tried.get(key, 0.0) >= 600:
            self._tried[key] = now
            import asyncio
            try:
                await asyncio.wait_for(w.refresh(), 8)
            except Exception:  # noqa: BLE001
                log.warning("抓 %s 的天氣逾時", place or key)
        return w if w.ready() else None
