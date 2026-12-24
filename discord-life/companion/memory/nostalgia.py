"""共同回憶的「懷舊提示」：偶爾讓角色想起幾個月前跟對方一起經歷的事。

真人朋友會偶爾回頭提舊事（「欸你還記得上次你…」）。這裡從既有的記憶（memories 快取）挑一條
「值得回頭提」的共同回憶，低頻地以一行提示放進 recall 的輸出（builder 本來就會把它放進「你想起的事」）。

挑選條件（全部要符合）：
- 對方的經歷或雙方的互動：category 是 event / joke（不拿角色自己的設定、承諾、單純偏好）。
- 夠久以前：建立在 3 週到 1 年之間；而且最近 3 週沒被重新提起、最近 30 天沒說出口過。
- 有情緒或有趣：joke、有 emotion、或重要度 ≥ 3；瑣事（重要度 1）不挑。
- 不敏感：private、健康安全、創傷、喪事、生日紀念日（另有模組處理）一律不挑；已刪除、被取代、
  forget / forget_all 過的本來就不在快取裡。
- 冷卻：同一條被拿來懷舊過後 60 天內不再挑（kv：nostalgia:<角色>:<uid>，forget_all 會一起刪）。

頻率（同一使用者、只在私訊）：
- 一段對話（相隔超過 3 小時算新的一段）的前 3 輪不給。
- 給過一次後，要再隔 5–10 輪（隨機）才可能再給；符合條件的輪次也只有一半機率真的給。
- 這輪對方看起來在危機或很難過（查詢文字命中危機關鍵字、或明顯的難過字眼；或呼叫端給了 distress ≥ 0.5）就不給。
  pipeline 在 distress ≥ 0.5 時會呼叫 fuzzy.sharpen_lines，那裡也會把懷舊提示拿掉（雙重保險）。

對方的難過事（emotion 或內容帶難過、分手、失業…）只用「關心後來怎樣」的口吻，不能當笑點。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from . import fuzzy

log = logging.getLogger(__name__)

DAY = 86400.0
MIN_AGE_DAYS = 21.0          # 至少三週前的事
MAX_AGE_DAYS = 365.0         # 一年以內
FRESH_DAYS = 21.0            # 最近三週又被提起（bump / 說出口）的不算「舊事」
SPOKEN_RECENT_DAYS = 30.0    # 最近 30 天說出口過的不挑
COOLDOWN_DAYS = 60.0         # 同一條懷舊過後 60 天內不再挑
WARMUP_TURNS = 3             # 一段對話的前 3 輪不給
GAP_MIN, GAP_MAX = 5, 10     # 給過之後，要再隔 5–10 輪
FIRE_P = 0.5                 # 符合條件的輪次真的給的機率
SESSION_GAP_S = 3 * 3600.0   # 相隔超過 3 小時算新的一段對話
DISTRESS_MAX = 0.5           # distress 到這裡就不給

CATEGORIES = frozenset({"event", "joke"})
MARK = fuzzy.NOSTALGIA_MARK    # 懷舊提示的開頭；sharpen_lines 靠它在對方難過時拿掉

# 創傷、暴力、失去：不拿來懷舊（fuzzy._NEVER_RE 之外再補）
_TRAUMA_RE = re.compile(r"性侵|侵犯|猥褻|虐待|被打|被揍|流產|墮胎|勒索|詐騙|被偷|搶劫|跟蹤|恐嚇|威脅|"
                        r"遺書|輕生|割腕|吞藥|墜樓|跳樓|失蹤|死掉|死了|去死|身亡|死亡|喪|殺")
# 對方當時的難過事：可以挑，但只能用關心的口吻
_SAD_RE = re.compile(r"難過|傷心|哭|崩潰|痛苦|委屈|失落|沮喪|低落|挫折|絕望|害怕|焦慮|壓力|孤單|寂寞|"
                     r"分手|失戀|吵架|冷戰|被甩|離婚|失業|被裁|裁員|被罵|被開除|落榜|沒考上|被拒|不順|丟臉|生氣")
# 這輪對方的話看起來很難過：不給（危機關鍵字另外查）
_SAD_NOW_RE = re.compile(r"好難過|很難過|超難過|想哭|在哭|哭了|崩潰|撐不下去|好痛苦|很痛苦|絕望|好累好累|"
                         r"不想活|活不下去|好想消失|好孤單|恐慌|喘不過氣")


def _num(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _text(m: dict) -> str:
    return " ".join([str(m.get("content") or ""), *(str(k) for k in (m.get("keywords") or []) if k)])


def sensitive(m: dict) -> bool:
    """私密、健康安全、創傷、喪事、重要日子：不拿來懷舊。"""
    if str(m.get("sensitivity") or "") != "normal":
        return True
    t = _text(m)
    return bool(fuzzy._NEVER_RE.search(t) or _TRAUMA_RE.search(t))


def is_sad(m: dict) -> bool:
    """對方當時是難過的事 → 只能關心後來怎樣，不能當笑點。"""
    return bool(_SAD_RE.search(str(m.get("emotion") or "")) or _SAD_RE.search(_text(m)))


def eligible(m: dict, now: float, used: dict[str, float] | None = None) -> bool:
    """這條記憶現在能不能拿來懷舊（不含頻率判斷）。"""
    if str(m.get("category") or "") not in CATEGORIES:
        return False
    if sensitive(m):
        return False
    created = _num(m.get("created_at"))
    if created <= 0:
        return False
    age = (now - created) / DAY
    if not (MIN_AGE_DAYS <= age <= MAX_AGE_DAYS):
        return False
    if (now - fuzzy.fresh_ts(m)) / DAY < FRESH_DAYS:
        return False
    spoken = _num(m.get("last_spoken_at"))
    if spoken > 0 and (now - spoken) / DAY < SPOKEN_RECENT_DAYS:
        return False
    imp = int(_num(m.get("importance"), 3))
    if imp < 2:
        return False
    if not (m.get("category") == "joke" or str(m.get("emotion") or "").strip() or imp >= 3):
        return False
    last = _num((used or {}).get(str(m.get("id"))))
    if last > 0 and (now - last) / DAY < COOLDOWN_DAYS:
        return False
    return True


def weight(m: dict) -> float:
    """有趣的、有情緒的、重要的比較常被想起。"""
    w = float(int(_num(m.get("importance"), 3)))
    if m.get("category") == "joke":
        w += 2.0
    if str(m.get("emotion") or "").strip():
        w += 1.0
    return w


def distressed(query: str, distress: float | None = None) -> bool:
    """這輪對方是不是在危機或很難過。拿不到 distress 時只看查詢文字。"""
    if distress is not None and _num(distress) >= DISTRESS_MAX:
        return True
    q = str(query or "")
    if _SAD_NOW_RE.search(q):
        return True
    try:
        from companion.state.crisis import crisis_keyword
        return crisis_keyword(q)
    except Exception:
        log.debug("crisis keyword check failed", exc_info=True)
        return False


def render(m: dict, when: str) -> str:
    """懷舊提示的一行（不出現「記憶/紀錄/資料庫」字眼）。"""
    content = str(m.get("content") or "").strip()
    if is_sad(m):
        return (f"{MARK}{when}：{content}。那時候對方不太好受；如果話題剛好接得上，可以輕輕關心一下"
                f"後來怎麼樣了，絕對不要拿來開玩笑；接不上就不要提。")
    if m.get("category") == "joke":
        return (f"{MARK}{when}：{content}。如果話題剛好接得上，可以笑笑地提一句「欸你還記得…」；"
                f"接不上就不要硬提。")
    return (f"{MARK}{when}：{content}。如果話題剛好接得上，可以自然提一下「欸你還記得…」、"
            f"問問後來怎樣；接不上就不要硬提。")


def strip_lines(lines: list[str]) -> list[str]:
    """拿掉懷舊提示（對方難過時用）。"""
    return [s for s in (lines or []) if not str(s).startswith(MARK)]


class Nostalgia:
    """每個（角色, 使用者）的輪數狀態放記憶體（重啟就重新暖身）；冷卻放 kv（跨重啟）。"""

    def __init__(self, store, clock, rng, cfg) -> None:
        self.store, self.clock, self.rng, self.cfg = store, clock, rng, cfg
        # (角色, uid) → {"turns": 這段對話第幾輪, "last": 上一輪時間, "next": 第幾輪起可以再給}
        self._turns: dict[tuple[str, int], dict] = {}

    def enabled(self) -> bool:
        try:
            v = self.cfg.memory.get("nostalgia_enabled", True)
        except Exception:
            return True
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() not in ("0", "false", "no", "off", "")

    @staticmethod
    def key(char_id: str, user_id: int) -> str:
        return f"nostalgia:{char_id}:{int(user_id)}"

    def _tick(self, char_id: str, user_id: int, now: float) -> dict:
        st = self._turns.get((char_id, user_id))
        if st is None or now - st["last"] > SESSION_GAP_S or now < st["last"]:
            st = {"turns": 0, "last": now, "next": WARMUP_TURNS + 1}
            self._turns[(char_id, user_id)] = st
        st["turns"] += 1
        st["last"] = now
        return st

    def _rand(self) -> float:
        try:
            return float(self.rng.random())
        except Exception:
            import random
            return random.random()

    def _gap(self) -> int:
        try:
            return int(self.rng.randint(GAP_MIN, GAP_MAX))
        except Exception:
            import random
            return random.randint(GAP_MIN, GAP_MAX)

    async def _used(self, char_id: str, user_id: int) -> dict[str, float]:
        try:
            row = await self.store.db.fetchone("SELECT value FROM kv WHERE key=?", (self.key(char_id, user_id),))
            v = json.loads((row or {}).get("value") or "{}")
            return {str(k): float(t) for k, t in v.items()} if isinstance(v, dict) else {}
        except Exception:
            return {}

    async def _mark(self, char_id: str, user_id: int, mem_id: int, now: float, used: dict[str, float]) -> None:
        keep = {k: t for k, t in used.items() if now - t < COOLDOWN_DAYS * DAY}
        keep[str(mem_id)] = now
        try:
            await self.store.db.execute("INSERT OR REPLACE INTO kv(key, value) VALUES(?, ?)",
                                        (self.key(char_id, user_id), json.dumps(keep)))
        except Exception:
            log.debug("nostalgia cooldown write failed", exc_info=True)

    async def pick(self, char_id: str, user_id: int, query: str, *, in_guild: bool,
                   exclude: set | None = None, distress: float | None = None) -> dict | None:
        """這輪要不要給懷舊提示；要的話回傳那條記憶（已記上冷卻），不要回 None。每輪對話呼叫一次。"""
        if in_guild or not self.enabled():
            return None
        now = self.clock.now()
        st = self._tick(char_id, user_id, now)
        if st["turns"] < st["next"] or distressed(query, distress):
            return None
        if self._rand() >= FIRE_P:
            return None
        metas, _ = self.store.candidates(char_id, user_id, in_guild=False)
        if not metas:
            return None
        used = await self._used(char_id, user_id)
        exclude = exclude or set()
        pool = [m for m in metas if m.get("id") not in exclude and eligible(m, now, used)]
        if not pool:
            return None
        try:
            m = self.rng.choices(pool, weights=[weight(x) for x in pool], k=1)[0]
        except Exception:
            m = max(pool, key=weight)
        await self._mark(char_id, user_id, m["id"], now, used)
        st["next"] = st["turns"] + self._gap()
        return m

    def reset(self, char_id: str, user_id: int) -> None:
        self._turns.pop((char_id, user_id), None)
