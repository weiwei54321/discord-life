"""MediaService：候選目錄（伺服器表情/貼圖、角色圖庫、使用者圖）、排序、送出閘門、使用者圖庫儲存。

pipeline 只透過 prepare_offer / extract / resolve / touch_used 使用；任何失敗都不得影響文字回覆。
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import yaml

from companion.media import markers as mk
from companion.media import tenor
from companion.types import Obj
from companion.vision import url_allowed

log = logging.getLogger("companion.media")

PEOPLE_CATEGORIES = ("人像", "截圖")
_EXT = {"PNG": "png", "JPEG": "jpg", "GIF": "gif", "WEBP": "webp"}
OFFER_BOOST = 2.5


@dataclass
class Offer:
    items: list[dict]
    allow_gif: bool
    p_send: float                      # 模型放了標記且同時有文字時，實際送出的機率
    block: str = ""
    tags: dict = field(default_factory=dict)


# 來源頻道：media_library 沒有 channel_id 欄位（要加得改 db.py migration），先以特殊標籤存在 tags JSON 裡。
_CH_TAG = "__ch:"


def channel_tag(channel_id) -> str:
    return f"{_CH_TAG}{int(channel_id)}"


def split_channel_tag(tags: list) -> tuple[int | None, list]:
    """tags → (來源頻道 id 或 None, 去掉內部標籤後的 tags)。"""
    src, out = None, []
    for t in tags:
        if isinstance(t, str) and t.startswith(_CH_TAG):
            try:
                src = int(t[len(_CH_TAG):])
            except ValueError:
                pass
            continue
        out.append(t)
    return src, out


def _scope_channel(scope) -> int | None:
    if isinstance(scope, str) and scope.startswith("ch:"):
        try:
            return int(scope[3:])
        except ValueError:
            return None
    return None


def _raw(o) -> dict:
    if o is None:
        return {}
    if isinstance(o, Obj):
        return o.raw()
    return o if isinstance(o, dict) else {}


class MediaService:
    def __init__(self, cfg, db, llm, clock, rng, *, vision=None, access=None,
                 transport: httpx.AsyncBaseTransport | None = None, root: str = "."):
        self.cfg, self.db, self.llm, self.clock, self.rng = cfg, db, llm, clock, rng
        self.vision, self.access = vision, access
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self.root = root
        paths = _raw(cfg.get("paths"))
        self.media_dir = os.path.join(root, paths.get("media", "media"))
        self.store_dir = os.path.join(root, paths.get("media_store", "data/media_store"))
        self._clients: dict[str, object] = {}
        self._lib: dict[str, tuple[float, list[dict]]] = {}
        self._emb: dict[tuple, np.ndarray] = {}
        self._ingest_lock = asyncio.Lock()

    # ------------------------------------------------------------ config
    @property
    def m(self) -> dict:
        return _raw(self.cfg.get("media"))

    def char_m(self, char) -> dict:
        return _raw(char.get("media")) if char is not None else {}

    def enabled(self, char=None) -> bool:
        return bool(self.m.get("enabled", True)) and bool(self.char_m(char).get("enabled", True))

    def tenor_on(self, char=None) -> bool:
        t = _raw(self.m.get("tenor"))
        return (bool(t.get("enabled", True)) and bool(self.char_m(char).get("allow_gif", True))
                and bool(tenor.api_key()))

    def register_client(self, char_id: str, client) -> None:
        self._clients[char_id] = client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------ catalog: guild
    def _guilds(self, char_id: str, guild_id):
        client = self._clients.get(char_id)
        if client is None:
            return []
        if guild_id is not None:
            g = client.get_guild(guild_id)
            return [g] if g is not None else []
        if not self.m.get("dm_custom_emoji", True):
            return []
        out = []
        for g in getattr(client, "guilds", []) or []:
            if self.access is None or self.access.guild_allowed(g.id):
                out.append(g)
        return out

    async def guild_items(self, char_id: str, guild_id) -> list[dict]:
        items: list[dict] = []
        for g in self._guilds(char_id, guild_id):
            for e in getattr(g, "emojis", []) or []:
                if not getattr(e, "available", True):
                    continue
                anim = bool(getattr(e, "animated", False))
                items.append({"kind": "emoji", "id": f"e{e.id}", "emoji_id": int(e.id), "name": e.name,
                              "description": e.name, "tags": [], "animated": anim,
                              "text": f"<{'a' if anim else ''}:{e.name}:{e.id}>",
                              "url": str(getattr(e, "url", "") or ""), "cache_key": f"emoji:{e.id}"})
            for s in getattr(g, "stickers", []) or []:
                lottie = getattr(getattr(s, "format", None), "value", None) == 3
                items.append({"kind": "sticker", "id": f"s{s.id}", "sticker_id": int(s.id), "name": s.name,
                              "description": s.name, "tags": [], "lottie": lottie,
                              "url": str(getattr(s, "url", "") or ""), "cache_key": f"sticker:{s.id}"})
        if items:
            keys = [i["cache_key"] for i in items]
            try:
                rows = await self.db.fetchall(
                    f"SELECT key, description FROM media_cache WHERE key IN ({','.join('?' * len(keys))})", keys)
                d = {r["key"]: r["description"] for r in rows}
                for i in items:
                    desc = d.get(i["cache_key"])
                    if desc:
                        i["description"] = f"{i['name']}：{desc}"
            except Exception:
                log.debug("media_cache lookup failed", exc_info=True)
        return items

    async def describe_catalog(self, char_id: str, limit: int = 12) -> int:
        """開機時盡力替還沒描述過的表情/貼圖做一次視覺描述（有每日上限與快取）。"""
        if self.vision is None or not getattr(self.vision, "enabled", True):
            return 0
        n = 0
        client = self._clients.get(char_id)
        gids = [g.id for g in getattr(client, "guilds", []) or []] if client else []
        for gid in gids:
            if self.access is not None and not self.access.guild_allowed(gid):
                continue
            for it in await self.guild_items(char_id, gid):
                if n >= limit:
                    return n
                if it["description"] != it["name"] or it.get("lottie") or not it.get("url"):
                    continue
                try:
                    await self.vision.describe_media([{"kind": it["kind"], "id": it["emoji_id"] if it["kind"] == "emoji"
                                                       else it["sticker_id"], "url": it["url"], "name": it["name"]}])
                    n += 1
                except Exception:
                    log.debug("describe_catalog failed", exc_info=True)
        return n

    # ------------------------------------------------------------ catalog: library
    def _parse_index(self, char_id: str) -> tuple[list[dict], list[str], float]:
        d = Path(self.media_dir) / char_id
        idx = d / "index.yaml"
        if not idx.is_file():
            return [], [], 0.0
        try:
            data = yaml.safe_load(idx.read_text(encoding="utf-8")) or []
        except Exception:
            log.warning("media index %s unreadable", idx, exc_info=True)
            return [], [], idx.stat().st_mtime
        if isinstance(data, dict):
            data = data.get("items") or []
        entries, missing = [], []
        base = d.resolve()
        max_bytes = int(float(self.m.get("max_file_mb", 8)) * 1024 * 1024)
        for n, e in enumerate(data if isinstance(data, list) else [], 1):
            if not isinstance(e, dict) or not e.get("file"):
                continue
            p = (d / str(e["file"])).resolve()
            if base not in p.parents or not p.is_file() or p.stat().st_size > max_bytes:
                missing.append(str(e["file"]))
                continue
            tags = e.get("tags") or []
            tags = [str(t) for t in tags] if isinstance(tags, list) else [str(tags)]
            entries.append({"kind": "library", "id": f"L{n}", "name": p.stem, "path": str(p),
                            "description": str(e.get("description") or "").strip(), "tags": tags,
                            "mood": str(e.get("mood") or "")})
        return entries, missing, idx.stat().st_mtime

    async def library_items(self, char_id: str) -> list[dict]:
        entries, _missing, mtime = self._parse_index(char_id)
        cached = self._lib.get(char_id)
        if cached and cached[0] == mtime and not any(not e["description"] for e in cached[1]):
            return cached[1]
        for e in entries:
            if e["description"]:
                continue
            desc = ""
            if self.vision is not None:
                try:
                    desc, _cat = await self.vision.describe_bytes(Path(e["path"]).read_bytes(), "image")
                except Exception:
                    log.debug("library describe failed", exc_info=True)
            e["description"] = desc or "、".join(e["tags"]) or e["name"]
        self._lib[char_id] = (mtime, entries)
        return entries

    # ------------------------------------------------------------ catalog: user media
    async def user_items(self, guild_id: int, channel_id: int | None = None) -> list[dict]:
        """使用者圖庫。channel_id 給了 → 只回「在那個頻道貼的」圖（隱私：B 在 #私聊 貼的圖不會被拿到 #大廳）；
        沒有來源頻道紀錄的舊資料在這種情況下一律不提供。channel_id=None 只給管理/測試用（整個伺服器）。"""
        allow_people = bool(self.m.get("reuse_user_media_allow_people", False))
        rows = await self.db.fetchall(
            "SELECT * FROM media_library WHERE guild_id=? AND removed=0 ORDER BY id DESC LIMIT 300", (guild_id,))
        out = []
        for r in rows:
            if r.get("category") in PEOPLE_CATEGORIES and not allow_people:
                continue
            if not r.get("path") or not os.path.isfile(r["path"]):
                continue
            try:
                tags = json.loads(r.get("tags") or "[]")
            except Exception:
                tags = []
            if not isinstance(tags, list):
                tags = []
            src, tags = split_channel_tag(tags)
            if channel_id is not None and src != int(channel_id):
                continue
            emb = None
            if r.get("embedding"):
                emb = np.frombuffer(r["embedding"], dtype=np.float32)
            out.append({"kind": "user", "id": f"U{r['id']}", "row_id": r["id"], "name": f"U{r['id']}",
                        "path": r["path"], "description": r.get("description") or "", "tags": tags,
                        "embedding": emb})
        return out

    # ------------------------------------------------------------ ranking
    @staticmethod
    def _text(it: dict) -> str:
        return " ".join(x for x in [it.get("name", ""), it.get("description", ""), " ".join(it.get("tags") or []),
                                    it.get("mood", "")] if x)

    async def rank(self, items: list[dict], query: str, *, terms: list[str], fav_tags: list[str], k: int) -> list[dict]:
        if not items:
            return []
        vecs: dict[int, np.ndarray] = {}
        need: list[tuple[int, str]] = []
        for i, it in enumerate(items):
            if it.get("embedding") is not None:
                vecs[i] = it["embedding"]
                continue
            key = (it["id"], self._text(it))
            if key in self._emb:
                vecs[i] = self._emb[key]
            else:
                need.append((i, self._text(it)))
        qv = None
        if (query or "").strip():
            try:
                texts = [query.strip()[:300]] + [t for _, t in need[:64]]
                arr = await self.llm.embed(texts)
                qv = np.asarray(arr[0], dtype=np.float32)
                for (i, t), v in zip(need[:64], arr[1:]):
                    v = np.asarray(v, dtype=np.float32)
                    self._emb[(items[i]["id"], t)] = v
                    vecs[i] = v
            except Exception:
                log.info("media embed failed; ranking without embeddings")
        scored = []
        for i, it in enumerate(items):
            cos = float(np.dot(qv, vecs[i])) if (qv is not None and i in vecs and len(vecs[i]) == len(qv)) else 0.0
            text = self._text(it)
            hits = sum(1 for t in terms if t and t in text)
            fav = any(t and (t in (it.get("tags") or []) or t in text) for t in fav_tags)
            score = cos + 0.06 * min(hits, 2) + (0.08 if fav else 0.0) + self.rng.uniform(0, 0.04)
            scored.append((score, i))
        scored.sort(reverse=True)
        return [items[i] for _, i in scored[:max(0, k)]]

    # ------------------------------------------------------------ offer / extract / resolve
    async def _recent_sent(self, char_id: str, now: float) -> list[dict]:
        window = max(3600.0, float(self.m.get("cooldown_min", 8)) * 60.0)
        try:
            rows = await self.db.fetchall(
                "SELECT ts, detail_json FROM decision_log WHERE character_id=? AND decision='media_sent' AND ts>=? "
                "ORDER BY ts", (char_id, now - window))
        except Exception:
            return []
        return mk.parse_sent_rows(rows)

    async def prepare_offer(self, char, *, scope: str, guild_id, plan: str, appraisal, rel, state, mode: str,
                            history: list[dict], query: str) -> Offer | None:
        try:
            return await self._prepare_offer(char, scope, guild_id, plan, appraisal, rel, state, mode, history, query)
        except Exception:
            log.exception("media prepare_offer failed")
            return None

    async def _prepare_offer(self, char, scope, guild_id, plan, appraisal, rel, state, mode, history, query):
        if not self.enabled(char):
            return None
        m, cm = self.m, self.char_m(char)
        now = self.clock.now()
        last_a = next((h for h in reversed(history) if h.get("role") == "assistant"), None)
        last_was_media = bool(last_a and mk.TAG_START.match(last_a.get("content", "")))
        sent = await self._recent_sent(char.id, now)
        reason = mk.limit_block(m, now, sent=sent, scope=scope, last_was_media=last_was_media, plan=plan,
                                distress=float(getattr(appraisal, "distress_level", 0.0)), mode=mode)
        if reason:
            return None
        arousal = max(0.0, min(1.0, float(state.energy) * (0.4 + 0.6 * max(float(state.mood), 0.0))))
        inten = float(getattr(appraisal, "intensity", 0.0)) or arousal
        p = mk.send_probability(m, cm, intensity=inten, affection=float(rel.affection), plan=plan)
        if p <= 0:
            return None
        p_offer = min(1.0, p * OFFER_BOOST)
        if self.rng.random() >= p_offer:
            return None
        items: list[dict] = []
        items += await self.guild_items(char.id, guild_id)
        items += await self.library_items(char.id)
        ch_id = _scope_channel(scope)
        if (guild_id is not None and ch_id is not None and m.get("reuse_user_media", True)
                and cm.get("allow_user_media", True)):
            items += await self.user_items(guild_id, ch_id)
        allow_gif = self.tenor_on(char)
        terms = [t for t in [getattr(appraisal, "user_emotion", "")] + list(getattr(appraisal, "topics", []) or []) if t]
        favs = [str(t) for t in (cm.get("favorite_tags") or [])]
        top = await self.rank(items, query, terms=terms, fav_tags=favs, k=int(m.get("candidates", 8)))
        if not top and not allow_gif:
            return None
        offer = Offer(items=top, allow_gif=allow_gif, p_send=min(1.0, p / p_offer))
        offer.block = self.render_block(offer)
        return offer

    @staticmethod
    def render_block(offer: Offer) -> str:
        lines = ["## 這一輪你可以選擇附上一張圖（可以不用）"]
        lines += [mk.candidate_line(i) for i in offer.items]
        if offer.allow_gif:
            lines.append("[[gif:關鍵字]] 找一張 GIF（關鍵字用 1～3 個簡短的中文或英文詞描述這個反應，例如 開心、無言、facepalm）")
        return "\n".join(lines)

    def extract(self, text: str, offer: Offer | None) -> tuple[str, dict | None]:
        """剝掉所有標記，回 (乾淨文字, 通過驗證的 item 或 None)。沒有 offer 時一律不接受任何標記。"""
        clean, found = mk.strip_markers(text)
        if offer is None:
            return clean, None
        return clean, mk.pick_valid(found, offer.items, offer.allow_gif)

    async def resolve(self, item: dict | None, char=None) -> dict | None:
        if item is None:
            return None
        if item["kind"] != "gif":
            return item
        hit = await tenor.search(item["name"], _raw(self.m.get("tenor")) or None, self.rng,
                                 transport=self._transport)
        if not hit:
            return None
        return {"kind": "gif", "name": item["name"], "url": hit["url"], "description": hit.get("title", "")}

    async def touch_used(self, item: dict) -> None:
        if item.get("kind") != "user":
            return
        try:
            await self.db.execute(
                "UPDATE media_library SET use_count=use_count+1, last_used_at=? WHERE id=?",
                (self.clock.now(), item["row_id"]))
        except Exception:
            log.debug("touch_used failed", exc_info=True)

    # ------------------------------------------------------------ user media store
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0, transport=self._transport, follow_redirects=False)
        return self._client

    async def _download(self, url: str) -> bytes | None:
        if not url_allowed(url):
            return None
        cap = int(float(self.m.get("max_file_mb", 8)) * 1024 * 1024)
        buf = bytearray()
        async with self._http().stream("GET", url) as r:
            if r.status_code != 200:
                return None
            async for chunk in r.aiter_bytes():
                buf.extend(chunk)
                if len(buf) > cap:
                    return None
        return bytes(buf) or None

    async def opted_out(self, user_id: int) -> bool:
        try:
            row = await self.db.fetchone("SELECT media_reuse FROM user_settings WHERE user_id=?", (user_id,))
        except Exception:
            return False
        return bool(row) and row.get("media_reuse") == 0

    async def ingest_media(self, *, guild_id, uploader_id: int, media: list[dict],
                           channel_id: int | None = None) -> int:
        """白名單伺服器 + 白名單使用者在伺服器頻道貼的圖/GIF/貼圖 → 存位元組進使用者圖庫。DM 一律不收。回新增筆數。"""
        m = self.m
        if guild_id is None or not (m.get("enabled", True) and m.get("reuse_user_media", True)):
            return 0
        if self.access is not None and not (self.access.guild_allowed(guild_id)
                                            and self.access.user_allowed(uploader_id, guild_id)):
            return 0
        if self.vision is None or not getattr(self.vision, "enabled", True):
            return 0          # 沒有視覺判斷就無法排除人像/截圖，寧可不存
        if await self.opted_out(uploader_id):
            return 0
        allow_people = bool(m.get("reuse_user_media_allow_people", False))
        added = 0
        for item in media[:4]:
            if item.get("kind") not in ("image", "gif", "sticker") or item.get("lottie") or not item.get("url"):
                continue
            try:
                async with self._ingest_lock:
                    added += await self._ingest_one(guild_id, uploader_id, item, allow_people, channel_id)
            except Exception:
                log.warning("media ingest failed", exc_info=True)
        if added:
            await self._evict()
        return added

    async def _ingest_one(self, guild_id, uploader_id, item, allow_people, channel_id=None) -> int:
        data = await self._download(str(item["url"]))
        if not data:
            return 0
        sha = hashlib.sha256(data).hexdigest()
        if await self.db.fetchone("SELECT id FROM media_library WHERE sha256=?", (sha,)):
            return 0
        try:
            from PIL import Image
            fmt = Image.open(io.BytesIO(data)).format
        except Exception:
            return 0
        ext = _EXT.get(fmt or "")
        if not ext:
            return 0
        desc, cat = await self.vision.describe_bytes(data, item.get("kind", "image"))
        if not desc or not cat:
            return 0
        if cat in PEOPLE_CATEGORIES and not allow_people:
            return 0
        os.makedirs(self.store_dir, exist_ok=True)
        path = os.path.join(self.store_dir, f"{sha}.{ext}")
        with open(path, "wb") as f:
            f.write(data)
        emb = None
        try:
            emb = np.asarray((await self.llm.embed([desc]))[0], dtype=np.float32).tobytes()
        except Exception:
            log.debug("ingest embed failed", exc_info=True)
        await self.db.execute(
            "INSERT INTO media_library(guild_id, uploader_id, sha256, path, kind, description, category, tags, "
            "embedding, created_at, use_count, removed) VALUES(?,?,?,?,?,?,?,?,?,?,0,0)",
            (guild_id, uploader_id, sha, path, item.get("kind", "image"), desc, cat,
             json.dumps(([item["name"]] if item.get("name") else [])
                        + ([channel_tag(channel_id)] if channel_id is not None else []), ensure_ascii=False),
             emb, self.clock.now()))
        return 1

    @staticmethod
    def _rm(path) -> None:
        try:
            if path and os.path.isfile(path):
                os.remove(path)
        except OSError:
            log.warning("could not delete %s", path)

    async def store_bytes(self) -> int:
        total = 0
        for r in await self.db.fetchall("SELECT path FROM media_library WHERE removed=0"):
            try:
                total += os.path.getsize(r["path"])
            except OSError:
                pass
        return total

    async def _evict(self) -> int:
        cap = int(float(self.m.get("max_store_mb", 200)) * 1024 * 1024)
        rows = await self.db.fetchall(
            "SELECT id, path FROM media_library WHERE removed=0 ORDER BY COALESCE(last_used_at, created_at) ASC, id ASC")
        sizes = {}
        for r in rows:
            try:
                sizes[r["id"]] = os.path.getsize(r["path"])
            except OSError:
                sizes[r["id"]] = 0
        total, n = sum(sizes.values()), 0
        for r in rows:
            if total <= cap:
                break
            self._rm(r["path"])
            await self.db.execute("DELETE FROM media_library WHERE id=?", (r["id"],))
            total -= sizes[r["id"]]
            n += 1
        return n

    async def remove(self, media_id: int) -> bool:
        """標記移除（保留 sha 以免同一張又被收進來）並刪檔。"""
        row = await self.db.fetchone("SELECT id, path, removed FROM media_library WHERE id=?", (media_id,))
        if not row or row["removed"]:
            return False
        self._rm(row["path"])
        await self.db.execute("UPDATE media_library SET removed=1 WHERE id=?", (media_id,))
        return True

    async def purge_user(self, user_id: int) -> int:
        rows = await self.db.fetchall(
            "SELECT id, path FROM media_library WHERE uploader_id=? AND removed=0", (user_id,))
        for r in rows:
            self._rm(r["path"])
        if rows:
            await self.db.execute("UPDATE media_library SET removed=1 WHERE uploader_id=? AND removed=0", (user_id,))
        return len(rows)

    async def list_items(self, limit: int = 20) -> list[dict]:
        return await self.db.fetchall(
            "SELECT id, guild_id, uploader_id, kind, description, category, use_count FROM media_library "
            "WHERE removed=0 ORDER BY id DESC LIMIT ?", (int(limit),))

    # ------------------------------------------------------------ --check
    async def check_rows(self, char_ids: list[str]) -> list[tuple[str, bool | None, str]]:
        rows: list[tuple[str, bool | None, str]] = []
        if not self.m.get("enabled", True):
            return [("媒體發送", None, "media.enabled=false，已關閉")]
        for cid in char_ids:
            entries, missing, _ = self._parse_index(cid)
            if missing:
                rows.append((f"圖庫 {cid}", None, "磁碟上找不到：" + "、".join(missing[:8])))
            else:
                rows.append((f"圖庫 {cid}", True, f"{len(entries)} 張"))
        has = bool(tenor.api_key())
        t_on = bool(_raw(self.m.get("tenor")).get("enabled", True))
        rows.append(("TENOR_API_KEY", None if (t_on and not has) else True,
                     "已設定" if has else ("未設定（GIF 搜尋靜默停用；Tenor 已不收新 API client）" if t_on else "tenor 已關閉")))
        mb = (await self.store_bytes()) / 1024 / 1024
        rows.append(("使用者圖庫容量", True if mb <= float(self.m.get("max_store_mb", 200)) else None,
                     f"{mb:.1f} / {self.m.get('max_store_mb', 200)} MB"))
        return rows
