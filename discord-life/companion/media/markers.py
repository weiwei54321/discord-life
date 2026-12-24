"""標記解析與送出閘門（純函式，方便測試）。

模型可在回覆中放至多一個獨立一行的標記：[[表情:名稱]] [[貼圖:名稱]] [[圖庫:id]] [[gif:關鍵字]]。
解析時一律從文字剝掉（包含格式錯誤的 [[…]] 與模仿歷史標籤的 [貼圖：…]），再用候選清單驗證。
"""
from __future__ import annotations

import json
import re

KINDS = {"表情": "emoji", "貼圖": "sticker", "圖庫": "library", "gif": "gif", "GIF": "gif", "Gif": "gif"}
_MARKER = re.compile(r"\[\[\s*(表情|貼圖|圖庫|gif|GIF|Gif)\s*[:：]\s*([^\]\n]*?)\s*\]\]")
_STRAY = re.compile(r"\[\[[^\]\n]*(?:\]\])?")
# 歷史裡 assistant 發過的媒體標籤，模型可能模仿：[貼圖：x] [表情 :x:] [圖片：x] [GIF：x]
_ECHO = re.compile(r"\[(?:貼圖|表情|圖片|GIF|圖庫)[^\]\n]*\]")
TAG_START = re.compile(r"^\s*\[(?:貼圖|表情 |圖片|GIF)")


def strip_markers(text: str) -> tuple[str, list[tuple[str, str]]]:
    """回 (乾淨文字, [(kind, arg), ...])；文字中絕不留下 [[...]]。"""
    found: list[tuple[str, str]] = []

    def grab(m):
        found.append((KINDS[m.group(1)], m.group(2).strip()))
        return ""

    out = _MARKER.sub(grab, text or "")
    out = _STRAY.sub("", out)
    out = _ECHO.sub("", out)
    lines = [ln.rstrip() for ln in out.split("\n")]
    out = "\n".join(ln for ln in lines if ln.strip())
    return out.strip(), found


def pick_valid(found: list[tuple[str, str]], candidates: list[dict], allow_gif: bool) -> dict | None:
    """只取第一個通過驗證的標記；不在候選清單內的一律拒絕。回傳 item dict（gif 為 {kind:'gif', name:關鍵字}）。"""
    for kind, arg in found:
        if not arg:
            continue
        if kind == "gif":
            if allow_gif:
                return {"kind": "gif", "name": arg[:40]}
            continue
        for it in candidates:
            if kind == "library":
                if it["kind"] in ("library", "user") and str(it["id"]).lower() == arg.lower():
                    return it
            elif it["kind"] == kind and it["name"] == arg:
                return it
    return None


def candidate_line(it: dict) -> str:
    desc = (it.get("description") or "").strip()
    if it["kind"] in ("library", "user"):
        head = f"[[圖庫:{it['id']}]]"
    elif it["kind"] == "emoji":
        head = f"[[表情:{it['name']}]]"
    else:
        head = f"[[貼圖:{it['name']}]]"
    if it["kind"] in ("emoji", "sticker") and desc == it["name"]:
        desc = ""
    return f"{head} {desc}".strip()


def media_tag(item: dict) -> str:
    """寫進 messages 的 assistant 標籤。"""
    k = item["kind"]
    if k == "sticker":
        return f"[貼圖：{item['name']}]"
    if k == "emoji":
        return f"[表情 :{item['name']}:]"
    if k == "gif":
        return f"[GIF：{item['name']}]"
    return f"[圖片：{(item.get('description') or item.get('name') or '').strip()}]"


# ---------------- 閘門 ----------------

def send_probability(m: dict, char_m: dict, *, intensity: float, affection: float, plan: str) -> float:
    base = float(char_m.get("base_rate", m.get("base_rate", 0.12)))
    inten = max(0.0, min(1.0, intensity))
    aff = max(0.0, min(100.0, affection))
    plan_f = {"short": 0.7}.get(plan, 1.0)
    return max(0.0, min(1.0, base * (0.6 + 0.8 * inten) * (0.7 + 0.6 * aff / 100.0) * plan_f))


def limit_block(m: dict, now: float, *, sent: list[dict], scope: str, last_was_media: bool, plan: str,
                distress: float, mode: str) -> str | None:
    """硬性上限。回傳被擋的原因，None 表示可以考慮送。sent = [{ts, scope}]（此角色近一小時以上的紀錄）。"""
    if mode == "wake":
        return "wake"
    if plan in ("none", ""):
        return "plan_none"
    if distress >= 0.5:
        return "distress"
    if last_was_media:
        return "back_to_back"
    cd = float(m.get("cooldown_min", 8)) * 60.0
    if any(r["scope"] == scope and now - r["ts"] < cd for r in sent):
        return "cooldown"
    if sum(1 for r in sent if now - r["ts"] < 3600.0) >= int(m.get("max_per_hour", 6)):
        return "hourly_cap"
    return None


def parse_sent_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        try:
            d = json.loads(r.get("detail_json") or "{}")
        except Exception:
            d = {}
        out.append({"ts": float(r["ts"]), "scope": d.get("scope", "")})
    return out
