"""網路工具：Bing 搜尋（直接解析 HTML，不需 API key）、抓連結內容、讀文件（txt/md/csv/json/pdf/docx/xlsx）。

原則：
- 所有公開函式都不 raise；失敗回帶 error 的結果。
- SSRF 防護：只允許 http/https、不允許網址帶帳密、非標準 port 預設拒絕、每一跳（含重新導向）都先解析 DNS，
  只要解析到非公開 IP（私有/loopback/link-local/保留/metadata）就拒絕。
- 外部內容一律視為不可信資料（包 envelope 由 registry 負責）。
"""
from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import logging
import re
import socket
import time
from collections import OrderedDict
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse

import httpx

log = logging.getLogger("companion.web")

DEFAULT_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0.0.0 Safari/537.36")
SEARCH_URL = "https://www.bing.com/search"
DDG_URL = "https://html.duckduckgo.com/html/"
MAX_REDIRECTS = 4

TEXT_EXTS = {"txt", "md", "csv", "json", "log", "py", "js", "html", "htm", "xml", "yaml", "yml", "tsv", "ini", "toml"}
DOC_EXTS = {"pdf", "docx", "xlsx"}

# 測試可覆寫
_transport: httpx.AsyncBaseTransport | None = None


def set_transport(t: httpx.AsyncBaseTransport | None) -> None:
    global _transport
    _transport = t


def _wc(cfg) -> dict:
    try:
        w = cfg.get("web") if cfg is not None else None
    except Exception:
        w = None
    if w is None:
        return {}
    return w.raw() if hasattr(w, "raw") else dict(w)


def _g(cfg, key: str, default):
    v = _wc(cfg).get(key, default)
    return default if v is None else v


# ---------------------------------------------------------------- SSRF
class BlockedURL(Exception):
    pass


def _ip_ok(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None or (ip.teredo is not None):
            return False
    return bool(ip.is_global) and not ip.is_multicast


async def _resolve(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [i[4][0] for i in infos]


async def check_url(url: str, cfg=None) -> str:
    """驗證單一網址（含 DNS）。通過回正規化後的網址；否則 raise BlockedURL(原因)。"""
    try:
        p = urlparse(url.strip())
    except Exception:
        raise BlockedURL("網址格式不對") from None
    schemes = _g(cfg, "allowed_schemes", ["https", "http"])
    if p.scheme.lower() not in [str(s).lower() for s in schemes]:
        raise BlockedURL("只支援 http/https 網址")
    if p.username or p.password or "@" in (p.netloc or ""):
        raise BlockedURL("網址不能帶帳號密碼")
    host = (p.hostname or "").lower().rstrip(".")
    if not host:
        raise BlockedURL("網址沒有主機名稱")
    try:
        port = p.port
    except ValueError:
        raise BlockedURL("port 不合法") from None
    allowed_ports = {80, 443} | {int(x) for x in (_g(cfg, "allowed_ports", []) or [])}
    if port is not None and port not in allowed_ports:
        raise BlockedURL("不支援的 port")
    for d in (_g(cfg, "blocked_domains", []) or []):
        d = str(d).lower().strip().lstrip(".")
        if d and (host == d or host.endswith("." + d)):
            raise BlockedURL("這個網站在封鎖清單內")
    allow_private = bool(_g(cfg, "allow_private", False))
    eff_port = port or (443 if p.scheme.lower() == "https" else 80)
    try:
        lit = ipaddress.ip_address(host)
    except ValueError:
        lit = None
    if lit is not None:
        if not allow_private and not _ip_ok(lit):
            raise BlockedURL("不能連到內部網路位址")
        return p.geturl()
    if not allow_private and (host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan",
                                                                    ".home", ".corp"))):
        raise BlockedURL("不能連到內部網路位址")
    try:
        ips = await _resolve(host, eff_port)
    except Exception:
        raise BlockedURL("找不到這個網站") from None
    if not ips:
        raise BlockedURL("找不到這個網站")
    if not allow_private:
        for ip in ips:
            try:
                if not _ip_ok(ipaddress.ip_address(ip.split("%")[0])):
                    raise BlockedURL("不能連到內部網路位址")
            except ValueError:
                raise BlockedURL("位址解析異常") from None
    return p.geturl()


# ---------------------------------------------------------------- HTTP
def _client(cfg, timeout: float | None = None) -> httpx.AsyncClient:
    t = float(timeout if timeout is not None else _g(cfg, "timeout_s", 10))
    return httpx.AsyncClient(timeout=t, transport=_transport, follow_redirects=False,
                             headers={"User-Agent": str(_g(cfg, "user_agent", "") or DEFAULT_UA),
                                      "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.6"})


class _Resp:
    def __init__(self, status: int, headers, body: bytes, url: str, truncated: bool):
        self.status, self.headers, self.body, self.url, self.truncated = status, headers, body, url, truncated


async def _get(url: str, cfg, *, max_bytes: int, extra_headers: dict | None = None,
               validate: bool = True, data: dict | None = None) -> _Resp:
    """手動跟隨重新導向（每一跳都驗證），串流讀取並限制大小。raise BlockedURL / httpx.HTTPError / ValueError。"""
    cur = url
    async with _client(cfg) as c:
        for hop in range(MAX_REDIRECTS + 1):
            if validate:
                cur = await check_url(cur, cfg)
            method, body = ("POST", data) if (data is not None and hop == 0) else ("GET", None)
            async with c.stream(method, cur, headers=extra_headers or {}, data=body) as r:
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                    if hop >= MAX_REDIRECTS:
                        raise ValueError("重新導向太多次")
                    cur = urljoin(cur, r.headers["location"])
                    continue
                cl = r.headers.get("content-length")
                if cl and cl.isdigit() and int(cl) > max_bytes:
                    raise ValueError(f"檔案太大（超過 {max_bytes // 1024} KB）")
                buf = bytearray()
                truncated = False
                async for chunk in r.aiter_bytes():
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        truncated = True
                        del buf[max_bytes:]
                        break
                return _Resp(r.status_code, r.headers, bytes(buf), cur, truncated)
    raise ValueError("重新導向太多次")


# ---------------------------------------------------------------- cache
class _TTL:
    def __init__(self, ttl: float, cap: int = 64):
        self.ttl, self.cap, self.d = ttl, cap, OrderedDict()

    def get(self, k):
        v = self.d.get(k)
        if v is None:
            return None
        if time.monotonic() - v[0] > self.ttl:
            self.d.pop(k, None)
            return None
        self.d.move_to_end(k)
        return v[1]

    def put(self, k, val):
        self.d[k] = (time.monotonic(), val)
        self.d.move_to_end(k)
        while len(self.d) > self.cap:
            self.d.popitem(last=False)

    def clear(self):
        self.d.clear()


_search_cache = _TTL(600)
_fetch_cache = _TTL(600)
_last_search = 0.0


def clear_caches() -> None:
    global _last_search
    _search_cache.clear()
    _fetch_cache.clear()
    _last_search = 0.0


# ---------------------------------------------------------------- text helpers
def decode_text(data: bytes, hint: str | None = None) -> str:
    encs = []
    if hint:
        encs.append(hint)
    encs += ["utf-8", "big5", "gb18030"]
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encs.insert(0, "utf-16")
    for e in encs:
        try:
            return data.decode(e)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _charset(headers) -> str | None:
    ct = headers.get("content-type", "") if headers else ""
    m = re.search(r"charset=([\w\-]+)", ct, re.I)
    return m.group(1) if m else None


def _meta_charset(data: bytes) -> str | None:
    m = re.search(rb"<meta[^>]+charset=[\"']?([\w\-]+)", data[:4096], re.I)
    return m.group(1).decode("ascii", "ignore") if m else None


def _collapse(s: str) -> str:
    s = s.replace("\u00a0", " ").replace("\u200b", "")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r" ?\n ?", "\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + "…（內容太長，已截斷）", True


def _bs():
    try:
        from bs4 import BeautifulSoup
        return BeautifulSoup
    except Exception:
        return None


_BLOCK = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote", "td", "th", "figcaption", "dd", "dt"]


def html_to_text(html: str) -> tuple[str, str]:
    """回 (title, text)。丟掉 script/style/nav/footer 等，保留標題/段落/清單。"""
    BS = _bs()
    if BS is None:
        t = re.sub(r"(?is)<(script|style|noscript|nav|footer|header|aside|svg)\b.*?</\1>", " ", html)
        mt = re.search(r"(?is)<title[^>]*>(.*?)</title>", t)
        title = _collapse(re.sub(r"<[^>]+>", " ", mt.group(1))) if mt else ""
        t = re.sub(r"(?i)</(p|div|li|h\d|tr|br)>|<br\s*/?>", "\n", t)
        t = re.sub(r"<[^>]+>", " ", t)
        import html as _h
        return title, _collapse(_h.unescape(t))
    soup = BS(html, "html.parser")
    title = _collapse(soup.title.get_text(" ")) if soup.title else ""
    for t in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe",
                   "template", "button", "select"]):
        t.decompose()
    root = soup.body or soup
    lines: list[str] = []
    seen = set()
    for tag in root.find_all(_BLOCK):
        if any(getattr(p, "name", None) in _BLOCK for p in tag.parents):
            continue
        txt = _collapse(tag.get_text(" ", strip=True))
        if not txt or txt in seen and len(txt) < 40:
            continue
        seen.add(txt)
        n = tag.name
        if n[0] == "h" and len(n) == 2 and n[1].isdigit():
            lines.append("\n" + "#" * int(n[1]) + " " + txt)
        elif n == "li":
            lines.append("- " + txt)
        else:
            lines.append(txt)
    text = _collapse("\n".join(lines))
    if len(text) < 200:
        alt = _collapse(root.get_text("\n", strip=True))
        if len(alt) > len(text):
            text = alt
    return title, text


# ---------------------------------------------------------------- Bing
def decode_bing_url(href: str) -> str:
    """bing.com/ck/a?...&u=a1<base64url> → 真正網址；不是跳轉連結就原樣回傳。"""
    try:
        p = urlparse(href)
        if p.hostname and p.hostname.endswith("bing.com") and p.path.startswith("/ck/"):
            u = parse_qs(p.query).get("u", [""])[0]
            if u.startswith("a1"):
                b = u[2:]
                b += "=" * (-len(b) % 4)
                dec = base64.urlsafe_b64decode(b).decode("utf-8", "replace")
                if dec.startswith(("http://", "https://")):
                    return dec
            elif u.startswith(("http://", "https://")):
                return unquote(u)
    except Exception:
        pass
    return href


_BLOCK_MARKERS = ("b_captcha", "captcha", "unusual traffic", "verify you are a human", "我們偵測到異常",
                  "異常流量", "consent.bing", "Before you continue", "ensConsent", "bnp_container")


def parse_bing(html: str, n: int = 5) -> list[dict]:
    BS = _bs()
    out: list[dict] = []
    seen = set()
    if BS is None:
        return out
    soup = BS(html, "html.parser")
    items = soup.select("li.b_algo")
    if not items:
        items = [h.parent for h in soup.select("#b_results h2") if h.parent is not None]
    for li in items:
        a = li.select_one("h2 a") or li.select_one("a[href^=http]")
        if a is None or not a.get("href"):
            continue
        url = decode_bing_url(a["href"])
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        host = (urlparse(url).hostname or "")
        if host.endswith("bing.com"):
            continue
        title = _collapse(a.get_text(" ", strip=True))
        sn = li.select_one(".b_caption p") or li.select_one("p.b_lineclamp2, p.b_lineclamp3, p.b_lineclamp4") \
            or li.select_one(".b_snippet") or li.select_one("p")
        snippet = _collapse(sn.get_text(" ", strip=True)) if sn else ""
        if not title:
            continue
        seen.add(url)
        out.append({"title": title[:200], "url": url, "snippet": snippet[:300]})
        if len(out) >= n:
            break
    return out


def _unavailable(reason: str) -> list[dict]:
    return [{"error": "search_unavailable", "title": "搜尋暫時無法使用", "url": "", "snippet": reason}]


def is_error(results) -> bool:
    return bool(results) and isinstance(results[0], dict) and "error" in results[0]


def decode_ddg_url(href: str) -> str:
    """//duckduckgo.com/l/?uddg=<urlencoded> → 真正網址。"""
    try:
        h = href.strip()
        if h.startswith("//"):
            h = "https:" + h
        p = urlparse(h)
        if (p.hostname or "").endswith("duckduckgo.com") and p.path.startswith("/l/"):
            u = parse_qs(p.query).get("uddg", [""])[0]
            if u:
                return u
        return h
    except Exception:
        return href


_DDG_BLOCK = ("anomaly", "bots use duckduckgo", "unfortunately, bots", "challenge-form", "captcha")


def parse_ddg(html: str, n: int = 5) -> list[dict]:
    BS = _bs()
    out: list[dict] = []
    if BS is None:
        return out
    soup = BS(html, "html.parser")
    seen = set()
    for a in soup.select("a.result__a"):
        href = a.get("href") or ""
        url = decode_ddg_url(href)
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        if (urlparse(url).hostname or "").endswith("duckduckgo.com"):   # 廣告/內部連結
            continue
        title = _collapse(a.get_text(" ", strip=True))
        box = a.find_parent(class_="result")
        sn = (box.select_one(".result__snippet") if box is not None else None)
        snippet = _collapse(sn.get_text(" ", strip=True)) if sn else ""
        if not title:
            continue
        seen.add(url)
        out.append({"title": title[:200], "url": url, "snippet": snippet[:300]})
        if len(out) >= n:
            break
    return out


async def _engine_bing(q: str, n: int, cfg) -> tuple[list[dict], str]:
    url = f"{SEARCH_URL}?q={quote_plus(q)}&setlang=zh-Hant&cc=TW&mkt=zh-TW"
    r = await _get(url, cfg, max_bytes=int(_g(cfg, "search_max_bytes", 1_500_000)),
                   extra_headers={"Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                                  "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.5"})
    host = (urlparse(r.url).hostname or "")
    if host != "bing.com" and not host.endswith(".bing.com"):
        return [], "Bing 被導向到別的頁面（可能是同意/驗證頁）"
    if r.status in (403, 429, 503):
        return [], f"Bing 拒絕請求（HTTP {r.status}），可能被限流"
    if r.status != 200:
        return [], f"Bing 回應異常（HTTP {r.status}）"
    html = decode_text(r.body, _charset(r.headers))
    results = parse_bing(html, n)
    if results:
        return results, ""
    low = html.lower()
    if any(m.lower() in low for m in _BLOCK_MARKERS):
        return [], "Bing 要求驗證或同意"
    if "b_results" in html or "b_noresults" in html or "沒有找到" in html or "No results" in html:
        return [], ""
    return [], "解析不到 Bing 結果（頁面格式可能改了）"


async def _engine_ddg(q: str, n: int, cfg) -> tuple[list[dict], str]:
    r = await _get(DDG_URL, cfg, max_bytes=int(_g(cfg, "search_max_bytes", 1_500_000)),
                   data={"q": q, "kl": "tw-tzh"},
                   extra_headers={"Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                                  "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.5",
                                  "Referer": "https://html.duckduckgo.com/"})
    host = (urlparse(r.url).hostname or "")
    if not host.endswith("duckduckgo.com"):
        return [], "DuckDuckGo 被導向到別的頁面"
    if r.status in (202, 403, 429, 503):
        return [], f"DuckDuckGo 要求驗證或限流（HTTP {r.status}）"
    if r.status != 200:
        return [], f"DuckDuckGo 回應異常（HTTP {r.status}）"
    html = decode_text(r.body, _charset(r.headers))
    results = parse_ddg(html, n)
    if results:
        return results, ""
    low = html.lower()
    if any(m in low for m in _DDG_BLOCK):
        return [], "DuckDuckGo 要求驗證（bot challenge）"
    if "no results" in low or "result--no-result" in low or "no_results" in low:
        return [], ""
    return [], "解析不到 DuckDuckGo 結果（頁面格式可能改了）"


_ENGINES = {"bing": ("Bing", _engine_bing), "duckduckgo": ("DuckDuckGo", _engine_ddg)}


def engine_order(cfg) -> list[str]:
    raw = _g(cfg, "search_engines", ["bing", "duckduckgo"])
    if isinstance(raw, str):
        raw = [raw]
    out = []
    for e in raw or []:
        k = str(e).lower().replace(" ", "")
        k = {"ddg": "duckduckgo"}.get(k, k)
        if k in _ENGINES and k not in out:
            out.append(k)
    return out or ["bing", "duckduckgo"]


async def web_search(query: str, n: int = 5, cfg=None) -> list[dict]:
    """依 web.search_engines 順序（預設 bing → duckduckgo）搜尋；前一個出錯/被擋/解析失敗/零結果就換下一個。
    成功回 [{title,url,snippet,engine}]；全部失敗回 `[{error:'search_unavailable',...}]`；絕不 raise。"""
    global _last_search
    q = " ".join(str(query or "").split())[:200]
    if not q:
        return _unavailable("沒有搜尋關鍵字")
    n = max(1, min(int(n or 5), 10))
    key = (q.lower(), n)                       # 快取只看查詢，不分引擎
    hit = _search_cache.get(key)
    if hit is not None:
        return [dict(x) for x in hit]
    reasons: list[str] = []
    clean_empty = False
    blocked = [str(d).lower().lstrip(".") for d in (_g(cfg, "blocked_domains", []) or [])]
    for eng in engine_order(cfg):
        label, fn = _ENGINES[eng]
        try:
            gap = float(_g(cfg, "search_min_interval_s", 1.0))
            if gap > 0:
                wait = _last_search + gap - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
            _last_search = time.monotonic()
            results, why = await fn(q, n, cfg)
        except BlockedURL as e:
            results, why = [], f"{label}：{e}"
        except Exception as e:  # noqa: BLE001
            log.warning("%s search failed: %s", label, e)
            results, why = [], f"{label} 連線失敗或逾時"
        if blocked:
            results = [x for x in results
                       if not any((urlparse(x["url"]).hostname or "").endswith(d) for d in blocked)]
        if results:
            for x in results:
                x["engine"] = label
            _search_cache.put(key, [dict(x) for x in results])
            return results
        clean_empty = clean_empty or not why
        reasons.append(why or f"{label} 沒有結果")
    if clean_empty:
        return []
    return _unavailable("；".join(reasons))


bing_search = web_search   # 舊名稱（相容）


# ---------------------------------------------------------------- document readers
def _read_pdf(data: bytes, max_pages: int, cfg=None) -> str:
    try:
        from pypdf import PdfReader
    except Exception:
        raise RuntimeError("沒有安裝 pypdf，無法讀 PDF") from None
    rd = PdfReader(io.BytesIO(data))
    if getattr(rd, "is_encrypted", False):
        try:
            if not rd.decrypt(""):
                raise RuntimeError("PDF 有加密，打不開")
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError("PDF 有加密，打不開") from None
    total = len(rd.pages)
    parts = []
    for i in range(min(total, max_pages)):
        try:
            t = rd.pages[i].extract_text() or ""
        except Exception:
            t = ""
        if t.strip():
            parts.append(f"[第 {i + 1} 頁]\n{t.strip()}")
    if total > max_pages:
        parts.append(f"（共 {total} 頁，只讀了前 {max_pages} 頁）")
    if not parts:
        return "（這份 PDF 沒有可擷取的文字，可能是掃描檔）"
    return "\n\n".join(parts)


def _read_docx(data: bytes, max_chars: int) -> str:
    try:
        import docx
    except Exception:
        raise RuntimeError("沒有安裝 python-docx，無法讀 DOCX") from None
    d = docx.Document(io.BytesIO(data))
    lines: list[str] = []
    size = 0
    for p in d.paragraphs:
        t = p.text.strip()
        if t:
            st = (p.style.name or "") if p.style is not None else ""
            if st.startswith("Heading"):
                t = "# " + t
            lines.append(t)
            size += len(t)
        if size > max_chars * 2:
            break
    for tb in d.tables[:5]:
        for row in tb.rows[:50]:
            lines.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n".join(lines) or "（文件沒有文字內容）"


def _read_xlsx(data: bytes, max_sheets: int = 3, max_rows: int = 100) -> str:
    try:
        import openpyxl
    except Exception:
        raise RuntimeError("沒有安裝 openpyxl，無法讀 xlsx") from None
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out = []
    names = wb.sheetnames
    for name in names[:max_sheets]:
        ws = wb[name]
        out.append(f"[工作表 {name}]")
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= max_rows:
                out.append(f"…（只顯示前 {max_rows} 列）")
                break
            cells = ["" if v is None else str(v) for v in row]
            if any(cells):
                out.append("\t".join(cells))
    if len(names) > max_sheets:
        out.append(f"（共 {len(names)} 個工作表，只讀了前 {max_sheets} 個）")
    wb.close()
    return "\n".join(out)


def _ext(url_or_name: str) -> str:
    path = urlparse(url_or_name).path if "://" in url_or_name else url_or_name
    path = unquote(path)
    return path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""


def kind_of(data: bytes, content_type: str, name: str) -> str:
    """html | text | pdf | docx | xlsx | image | binary"""
    ct = (content_type or "").split(";")[0].strip().lower()
    ext = _ext(name)
    if ct.startswith("image/") or ext in ("png", "jpg", "jpeg", "gif", "webp", "bmp", "svg"):
        return "image"
    if data[:5] == b"%PDF-" or ct == "application/pdf" or ext == "pdf":
        return "pdf"
    if ct.endswith("wordprocessingml.document") or ext == "docx":
        return "docx"
    if ct.endswith("spreadsheetml.sheet") or ext == "xlsx":
        return "xlsx"
    if ct in ("text/html", "application/xhtml+xml") or (ext in ("html", "htm") and not ct.startswith("text/plain")):
        return "html"
    if ct.startswith("text/") or ct in ("application/json", "application/xml", "application/x-yaml",
                                        "application/javascript", "application/csv") or ext in TEXT_EXTS:
        return "text"
    if data[:2] == b"PK":
        return "binary"
    if b"\x00" not in data[:2048]:
        head = data[:512].lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html")):
            return "html"
        return "text"
    return "binary"


def extract(data: bytes, headers_ct: str, name: str, cfg, hdr_charset: str | None = None) -> dict:
    """bytes → {ok, kind, title, text, truncated, error}"""
    max_chars = int(_g(cfg, "max_chars", 3500))
    max_pages = int(_g(cfg, "max_doc_pages", 15))
    kind = kind_of(data, headers_ct, name)
    title = ""
    try:
        if kind == "image":
            return {"ok": False, "kind": kind, "error": "這是圖片，不是文字內容（圖片會由看圖功能處理）"}
        if kind == "binary":
            return {"ok": False, "kind": kind, "error": "不支援的檔案格式"}
        if kind == "html":
            enc = hdr_charset or _meta_charset(data)
            title, text = html_to_text(decode_text(data, enc))
        elif kind == "pdf":
            text = _read_pdf(data, max_pages)
        elif kind == "docx":
            text = _read_docx(data, max_chars)
        elif kind == "xlsx":
            text = _read_xlsx(data)
        else:
            text = _collapse(decode_text(data, hdr_charset)) if _ext(name) != "csv" else decode_text(data, hdr_charset).strip()
        text, trunc = truncate(text, max_chars)
        if not text.strip():
            return {"ok": False, "kind": kind, "error": "沒有讀到文字內容"}
        return {"ok": True, "kind": kind, "title": title, "text": text, "truncated": trunc}
    except RuntimeError as e:
        return {"ok": False, "kind": kind, "error": str(e)}
    except Exception as e:  # noqa: BLE001
        log.warning("extract %s failed: %s", kind, e)
        return {"ok": False, "kind": kind, "error": "檔案讀不開（可能已損毀）"}


# ---------------------------------------------------------------- fetch / read
async def fetch_url(url: str, cfg=None, *, max_bytes: int | None = None, doc_only: bool = False) -> dict:
    """回 {ok,url,title,text,kind,truncated,error}。絕不 raise。"""
    url = str(url or "").strip()
    if not url:
        return {"ok": False, "url": "", "error": "沒有網址"}
    cached = _fetch_cache.get(url)
    if cached is not None and max_bytes is None:
        return dict(cached)
    mb = int(max_bytes or _g(cfg, "max_bytes", 2_000_000))
    try:
        r = await _get(url, cfg, max_bytes=mb)
    except BlockedURL as e:
        return {"ok": False, "url": url, "error": f"不能開這個網址：{e}"}
    except httpx.TimeoutException:
        return {"ok": False, "url": url, "error": "網站太慢，逾時了"}
    except ValueError as e:
        return {"ok": False, "url": url, "error": str(e)}
    except Exception as e:  # noqa: BLE001
        log.warning("fetch_url failed: %s", e)
        return {"ok": False, "url": url, "error": "連不上這個網站"}
    if r.status >= 400:
        return {"ok": False, "url": r.url, "error": f"網站回應錯誤（HTTP {r.status}）"}
    if r.truncated and kind_of(r.body, r.headers.get("content-type", ""), r.url) in ("pdf", "docx", "xlsx"):
        return {"ok": False, "url": r.url, "error": f"檔案太大（超過 {mb // 1024} KB），讀不了"}
    res = extract(r.body, r.headers.get("content-type", ""), r.url, cfg, _charset(r.headers))
    res["url"] = r.url
    if res.get("ok") and r.truncated:
        res["truncated"] = True
    if res.get("ok") and max_bytes is None:
        _fetch_cache.put(url, dict(res))
    return res


async def read_document(source: str, cfg=None, db=None, *, max_bytes: int | None = None) -> dict:
    """讀文件。source 是網址（附件引用由 registry 先換成網址）。回傳格式同 fetch_url。"""
    src = str(source or "").strip()
    if not re.match(r"(?i)^https?://", src):
        return {"ok": False, "url": src, "error": "請給文件網址，或使用者附件的引用代號（例如 f1）"}
    return await fetch_url(src, cfg, max_bytes=max_bytes, doc_only=True)
