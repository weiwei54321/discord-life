"""最近的新聞標題（RSS，預設 Google 新聞台灣版）。只抓標題、來源、時間，不抓內文，不花模型費用。

用途有兩個：
- 對方聊到時事時，讓角色知道「今天滑手機看過哪些標題」，不用靠舊知識亂猜（細節還是要用搜尋工具查）。
- 每個角色每天可能「看到」一則輕鬆的新聞，放進生活裡，想到再聊。

只會向設定的 feed 網址送出請求，跟使用者無關。抓不到就當作沒看新聞。
"""
from __future__ import annotations

import hashlib
import html
import logging
import re
from email.utils import parsedate_to_datetime
from typing import Any, Optional

log = logging.getLogger("companion.news")

DEFAULT_FEED = "https://news.google.com/rss?hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
STALE_S = 12 * 3600.0           # 超過這麼久沒更新成功，就當作沒看新聞
MAX_AGE_S = 48 * 3600.0         # 太舊的標題不算「最近」
MAX_BYTES = 2_000_000
# 不適合當成閒聊話題「分享」的新聞（對方自己問到時還是會列出來）
HEAVY = re.compile(r"死|亡|殺|撞|墜|傷|性侵|猥褻|虐|輕生|命案|屍|兇|罹難|槍|爆炸|地獄|霸凌|失蹤|毒|詐|車禍|火警|火災|"
                   r"判刑|起訴|羈押|遺體|病逝|辭世|逝世|過世|離世|癌|地震|颱風|戰|飛彈|空襲|恐攻|暴跌|重挫|崩盤|裁員|倒閉")
POLITICS = re.compile(r"藍白|綠白|藍綠|國民黨|民進黨|民眾黨|立委|議員|議長|市長|縣長|總統|副總統|院長|部長|選舉|罷免|"
                      r"黨|政院|立法院|府|政治|川普|習近平|賴清德|柯文哲|爆料|轟")
_ITEM = re.compile(r"<item\b.*?</item>", re.S | re.I)
_TAG = {k: re.compile(rf"<{k}\b[^>]*>(.*?)</{k}>", re.S | re.I) for k in ("title", "pubDate", "source", "link")}
_CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.S)
_TALK = re.compile(r"新聞|時事|頭條|熱搜|快訊|報導|報紙|最近.{0,6}(發生|怎麼了|大事|什麼事|新聞|消息|很紅|在吵)|"
                   r"你(有)?(看到|聽說|知道).{0,12}(嗎|沒)|聽說|今天.{0,4}(怎麼|發生)|外面.{0,4}(怎麼|發生)")


def _text(raw: str) -> str:
    m = _CDATA.search(raw)
    s = m.group(1) if m else raw
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def parse_rss(xml: str, now: float) -> list[dict]:
    """RSS → [{title, source, ts}]，新的在前；去掉標題尾巴的「 - 來源」，重複的標題只留一則。"""
    out, seen = [], set()
    for item in _ITEM.findall(xml or ""):
        g = {k: (_TAG[k].search(item) or [None, ""])[1] for k in _TAG}
        title, source = _text(g["title"]), _text(g["source"])
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3].strip()
        title = re.sub(r"\s+", " ", title)[:80]
        try:
            ts = parsedate_to_datetime(_text(g["pubDate"])).timestamp()
        except Exception:
            ts = now
        if not title or title in seen or now - ts > MAX_AGE_S:
            continue
        seen.add(title)
        out.append({"title": title, "source": source[:20], "ts": min(ts, now)})
    out.sort(key=lambda x: -x["ts"])
    return out


def light(item: dict) -> bool:
    """適合當閒聊話題分享的：不沉重、不政治。"""
    return not (HEAVY.search(item["title"]) or POLITICS.search(item["title"]))


def talks_about_news(text: str, items: list[dict]) -> bool:
    """對方是不是在聊時事：講到新聞相關的話，或跟某則標題有一段一樣的字（四個字以上）。"""
    t = text or ""
    if _TALK.search(t):
        return True
    chunks = {t[i:i + 4] for i in range(max(0, len(t) - 3)) if re.fullmatch(r"[\u4e00-\u9fff]{4}", t[i:i + 4])}
    return any(c in it["title"] for it in items for c in chunks)


class News:
    def __init__(self, clock, *, feed: str = DEFAULT_FEED, refresh_h: float = 3, max_items: int = 15,
                 share_rate: float = 0.5, transport: Any = None):
        self.clock, self.feed = clock, str(feed or DEFAULT_FEED)
        self.refresh_s = max(0.5, float(refresh_h)) * 3600.0
        self.max_items = max(1, int(max_items))
        self.share_rate = max(0.0, min(1.0, float(share_rate)))
        self.transport = transport          # 測試用
        self.fetched_at: Optional[float] = None
        self.items: list[dict] = []

    @classmethod
    def from_config(cls, cfg, clock) -> Optional["News"]:
        n = cfg.get("news")
        if n is None or not n.get("enabled", True):
            return None
        return cls(clock, feed=n.get("feed", DEFAULT_FEED), refresh_h=n.get("refresh_h", 3),
                   max_items=n.get("max_items", 15), share_rate=n.get("share_rate", 0.5))

    async def refresh(self) -> bool:
        import httpx
        try:
            async with httpx.AsyncClient(timeout=20, transport=self.transport, follow_redirects=True,
                                         headers={"User-Agent": "Mozilla/5.0 (compatible; discord-life)"}) as c:
                r = await c.get(self.feed)
                r.raise_for_status()
                if len(r.content) > MAX_BYTES:
                    raise ValueError("feed too large")
                items = parse_rss(r.text, self.clock.now())
            if not items:
                raise ValueError("no items")
            self.items, self.fetched_at = items[: self.max_items], self.clock.now()
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("抓新聞失敗（%s），先用舊的或當作沒看新聞", type(e).__name__)
            return False

    async def loop(self) -> None:
        while True:
            ok = await self.refresh()
            await self.clock.sleep(self.refresh_s if ok else min(900.0, self.refresh_s))

    def ready(self) -> bool:
        return self.fetched_at is not None and self.clock.now() - self.fetched_at <= STALE_S

    def headlines(self, n: int = 8) -> list[dict]:
        return self.items[:n] if self.ready() else []

    def seen_today(self, char, date_str: str, interests=()) -> Optional[dict]:
        """這個角色今天滑手機「看到」的一則輕鬆新聞（同一天固定同一則；有一定機率今天沒看）。"""
        pool = [it for it in self.headlines(self.max_items) if light(it)]
        if not pool:
            return None
        seed = int(hashlib.sha256(f"news:{char.id}:{date_str}".encode()).hexdigest()[:12], 16)
        if (seed % 1000) / 1000.0 >= self.share_rate:
            return None
        liked = [it for it in pool if any(str(k) and str(k) in it["title"] for k in interests or ())]
        pick = liked or pool
        return pick[(seed // 1000) % len(pick)]
