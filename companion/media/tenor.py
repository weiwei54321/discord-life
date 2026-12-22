"""Tenor GIF 搜尋（v2）。任何失敗都回 None，絕不 raise。

注意：Google 公告自 2026-01 起不再接受新的 Tenor API client；既有金鑰仍可用。沒有金鑰就整個功能靜默關閉。
"""
from __future__ import annotations

import logging
import os
from urllib.parse import urlparse

import httpx

log = logging.getLogger("companion.media.tenor")

ENDPOINT = "https://tenor.googleapis.com/v2/search"
CLIENT_KEY = "discord-life"
_OK_HOSTS = ("tenor.com", "tenor.googleapis.com")


def api_key() -> str:
    return os.environ.get("TENOR_API_KEY", "").strip()


def _ok_url(u) -> bool:
    try:
        p = urlparse(str(u))
        h = (p.hostname or "").lower()
        return p.scheme == "https" and any(h == d or h.endswith("." + d) for d in _OK_HOSTS)
    except Exception:
        return False


async def search(query: str, tcfg, rng, *, transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = 8.0) -> dict | None:
    """回 {url, title}（url 為頁面網址 itemurl，沒有則為直連 gif）；失敗回 None。"""
    key = api_key()
    q = (query or "").strip()[:60]
    if not key or not q:
        return None
    g = (lambda k, d: tcfg.get(k, d)) if tcfg is not None else (lambda k, d: d)
    limit = max(1, min(50, int(g("limit", 8))))
    params = {"key": key, "client_key": CLIENT_KEY, "q": q, "limit": limit,
              "contentfilter": str(g("contentfilter", "medium")), "locale": "zh_TW",
              "media_filter": "gif,tinygif"}
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as c:
            r = await c.get(ENDPOINT, params=params)
            if r.status_code != 200:
                log.info("tenor: HTTP %s", r.status_code)
                return None
            results = (r.json() or {}).get("results") or []
    except Exception as e:  # noqa: BLE001
        log.info("tenor failed: %s", type(e).__name__)
        return None
    usable = []
    for it in results[:limit]:
        url = it.get("itemurl")
        if not _ok_url(url):
            mf = (it.get("media_formats") or {})
            url = (mf.get("gif") or mf.get("tinygif") or {}).get("url")
        if _ok_url(url):
            usable.append({"url": url, "title": it.get("content_description") or it.get("title") or q})
    return rng.choice(usable) if usable else None
