"""資料庫自動備份：sqlite3 online backup API（WAL 下也一致），可選 gzip，輪替保留。

備份檔含明文聊天紀錄，請注意存放與搬離主機的方式（見 README）。
"""
from __future__ import annotations

import asyncio
import glob
import gzip
import logging
import os
import re
import shutil
import sqlite3
import time
from datetime import datetime

log = logging.getLogger(__name__)

PREFIX = "companion-"
_NAME = re.compile(r"^companion-(\d{8}-\d{6})(?:-\d+)?\.db(\.gz)?$")
CHECK_EVERY_S = 3600.0
STALE_S = 20 * 3600.0
DAY_S = 86400.0


def settings(cfg) -> dict:
    try:
        b = cfg.get("backup") or {}
        b = b.raw() if hasattr(b, "raw") else dict(b)
    except Exception:
        b = {}
    return {"enabled": bool(b.get("enabled", True)), "compress": bool(b.get("compress", True)),
            "keep": max(1, int(b.get("keep", 7))), "keep_weekly": max(0, int(b.get("keep_weekly", 4))),
            "dir": str(b.get("dir") or "data/backups"), "interval_h": float(b.get("interval_h", 24))}


def db_path(cfg) -> str:
    return str(cfg.paths.get("db", "data/companion.db"))


def backup_dir(cfg) -> str:
    return os.path.abspath(settings(cfg)["dir"])


def _parse(name: str):
    m = _NAME.match(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def list_backups(dirpath: str) -> list[dict]:
    """新→舊。"""
    out = []
    for f in glob.glob(os.path.join(dirpath, PREFIX + "*")):
        name = os.path.basename(f)
        dt = _parse(name)
        if dt is None:
            continue
        try:
            st = os.stat(f)
        except OSError:
            continue
        out.append({"path": f, "name": name, "dt": dt, "size": st.st_size, "mtime": st.st_mtime})
    out.sort(key=lambda d: d["dt"], reverse=True)
    return out


def snapshot_sync(src: str, dirpath: str, *, compress: bool = True, now: datetime | None = None) -> str:
    """同步執行（請用 to_thread）。成功回傳備份檔路徑；失敗刪掉殘檔並 raise。"""
    os.makedirs(dirpath, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    final = os.path.join(dirpath, f"{PREFIX}{stamp}.db" + (".gz" if compress else ""))
    n = 1
    while os.path.exists(final):   # 同一秒重複備份
        n += 1
        final = os.path.join(dirpath, f"{PREFIX}{stamp}-{n}.db" + (".gz" if compress else ""))
    tmp_db = os.path.join(dirpath, f".partial-{stamp}-{os.getpid()}.db")
    leftovers = [tmp_db]
    try:
        s = sqlite3.connect(src, timeout=30)
        try:
            d = sqlite3.connect(tmp_db)
            try:
                s.backup(d)
                row = d.execute("PRAGMA integrity_check").fetchone()
            finally:
                d.close()
        finally:
            s.close()
        if not row or row[0] != "ok":
            raise RuntimeError(f"integrity_check failed: {row}")
        if compress:
            tmp_gz = tmp_db + ".gz"
            leftovers.append(tmp_gz)
            with open(tmp_db, "rb") as fi, gzip.open(tmp_gz, "wb", compresslevel=6) as fo:
                shutil.copyfileobj(fi, fo)
            os.replace(tmp_gz, final)
        else:
            os.replace(tmp_db, final)
        return final
    finally:
        for p in leftovers:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def verify_file(path: str) -> bool:
    """對備份檔跑 integrity_check（.gz 會先解壓到暫存檔）。"""
    tmp = None
    try:
        target = path
        if path.endswith(".gz"):
            tmp = path + ".verify.tmp"
            with gzip.open(path, "rb") as fi, open(tmp, "wb") as fo:
                shutil.copyfileobj(fi, fo)
            target = tmp
        c = sqlite3.connect(target)
        try:
            row = c.execute("PRAGMA integrity_check").fetchone()
        finally:
            c.close()
        return bool(row and row[0] == "ok")
    except Exception:
        return False
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def rotate(dirpath: str, keep: int, keep_weekly: int = 0) -> list[str]:
    """保留最新 keep 份；另外每個 ISO 週各留一份（最新那份），最多 keep_weekly 週。回傳被刪除的檔名。"""
    items = list_backups(dirpath)
    keepset = {b["path"] for b in items[:keep]}
    if keep_weekly > 0:
        seen = set()
        for b in items[keep:]:
            wk = b["dt"].isocalendar()[:2]
            if wk in seen:
                continue
            seen.add(wk)
            if len(seen) <= keep_weekly:
                keepset.add(b["path"])
    removed = []
    for b in items:
        if b["path"] not in keepset:
            try:
                os.remove(b["path"])
                removed.append(b["name"])
            except OSError:
                log.warning("無法刪除舊備份 %s", b["path"])
    return removed


def run_backup_sync(cfg, *, now: datetime | None = None) -> str:
    st = settings(cfg)
    d = backup_dir(cfg)
    path = snapshot_sync(db_path(cfg), d, compress=st["compress"], now=now)
    removed = rotate(d, st["keep"], st["keep_weekly"])
    log.info("DB 備份完成：%s（%.1f KB），清掉 %d 份舊備份", path, os.path.getsize(path) / 1024, len(removed))
    return path


async def backup_now(cfg) -> str:
    """在執行緒中備份，不阻塞事件迴圈。"""
    return await asyncio.to_thread(run_backup_sync, cfg)


def newest_age_s(cfg, now_ts: float | None = None) -> float | None:
    items = list_backups(backup_dir(cfg))
    if not items:
        return None
    return (now_ts if now_ts is not None else time.time()) - max(b["mtime"] for b in items)


async def backup_loop(cfg, *, check_every: float = CHECK_EVERY_S) -> None:
    """啟動時若最新備份超過 20 小時（或沒有）就先備份一次；之後每 interval_h 小時一次。"""
    first = True
    while True:
        try:
            st = settings(cfg)
            if st["enabled"]:
                age = newest_age_s(cfg)
                every = max(st["interval_h"], 0.01) * 3600
                due = min(STALE_S, every) if first else every
                first = False
                if age is None or age >= due:
                    await backup_now(cfg)
            await asyncio.sleep(check_every)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("DB 備份失敗")
            await asyncio.sleep(min(check_every, 600))


def restore_sync(cfg, backup_file: str) -> str:
    """把備份檔還原成目前的 DB；原 DB 改名為 *.before-restore-<ts>。回傳還原後 DB 路徑。"""
    dst = os.path.abspath(db_path(cfg))
    if not os.path.isfile(backup_file):
        raise FileNotFoundError(backup_file)
    if not verify_file(backup_file):
        raise RuntimeError("備份檔 integrity_check 未通過，拒絕還原")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".restoring"
    if backup_file.endswith(".gz"):
        with gzip.open(backup_file, "rb") as fi, open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    else:
        shutil.copyfile(backup_file, tmp)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if os.path.exists(dst):
        # 先確認沒有別的行程持有資料庫（Windows 上改名會失敗；POSIX 用寫入鎖探測）
        try:
            c = sqlite3.connect(dst, timeout=1)
            try:
                c.execute("BEGIN IMMEDIATE")
                c.rollback()
            finally:
                c.close()
        except sqlite3.OperationalError as e:
            os.remove(tmp)
            raise RuntimeError(f"資料庫正被其他行程使用（請先停止 bot）：{e}") from e
        os.replace(dst, f"{dst}.before-restore-{stamp}")
    for ext in ("-wal", "-shm"):   # 舊 DB 的 WAL 不能留給新 DB
        if os.path.exists(dst + ext):
            os.replace(dst + ext, f"{dst}.before-restore-{stamp}{ext}")
    os.replace(tmp, dst)
    return dst
