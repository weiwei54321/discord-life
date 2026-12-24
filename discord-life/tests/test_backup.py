"""自動備份 / 還原。"""
from __future__ import annotations

import asyncio
import gzip
import os
import sqlite3
import threading
from datetime import datetime, timedelta

import pytest

from companion import backup
from companion.db import DB
from companion.types import Obj

pytestmark = pytest.mark.asyncio


def make_cfg(tmp_path, **b):
    bk = {"enabled": True, "dir": str(tmp_path / "bk"), "compress": True, "keep": 3, "keep_weekly": 0,
          "interval_h": 24}
    bk.update(b)
    return Obj({"paths": {"db": str(tmp_path / "live.db")}, "backup": bk})


async def make_live(tmp_path, rows=5):
    d = await DB.open(str(tmp_path / "live.db"))
    for i in range(rows):
        await d.execute("INSERT INTO kv(key,value) VALUES(?,?)", (f"k{i}", f"v{i}"))
    return d


def read_kv(path):
    if path.endswith(".gz"):
        raw = path[:-3] + ".raw"
        with gzip.open(path, "rb") as fi, open(raw, "wb") as fo:
            fo.write(fi.read())
        path = raw
    c = sqlite3.connect(path)
    try:
        return dict(c.execute("SELECT key, value FROM kv").fetchall())
    finally:
        c.close()


async def test_snapshot_valid_and_restorable_while_db_open_wal(tmp_path):
    live = await make_live(tmp_path)          # DB 仍開著（WAL 模式），備份要一致
    cfg = make_cfg(tmp_path)
    path = await backup.backup_now(cfg)
    assert path.endswith(".db.gz") and backup.verify_file(path)
    kv = read_kv(path)
    assert kv["k0"] == "v0" and kv["k4"] == "v4" and kv["schema_version"] == str(max(1, int(kv["schema_version"])))
    assert not [f for f in os.listdir(os.path.dirname(path)) if f.startswith(".partial")]
    await live.close()


async def test_uncompressed_backup(tmp_path):
    live = await make_live(tmp_path)
    path = await backup.backup_now(make_cfg(tmp_path, compress=False))
    assert path.endswith(".db") and backup.verify_file(path) and read_kv(path)["k1"] == "v1"
    await live.close()


async def test_rotation_keeps_n(tmp_path):
    live = await make_live(tmp_path)
    cfg = make_cfg(tmp_path, keep=3)
    t0 = datetime(2026, 5, 1, 3, 0, 0)
    for i in range(6):
        backup.run_backup_sync(cfg, now=t0 + timedelta(days=i))
    names = [b["name"] for b in backup.list_backups(backup.backup_dir(cfg))]
    assert len(names) == 3
    assert names[0].startswith("companion-20260506") and names[-1].startswith("companion-20260504")
    await live.close()


async def test_rotation_weekly(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    base = datetime(2026, 3, 2, 3, 0, 0)    # 週一
    for i in range(30):
        (d / f"companion-{(base + timedelta(days=i)):%Y%m%d-%H%M%S}.db").write_bytes(b"x")
    (d / "other.txt").write_text("keep me")
    backup.rotate(str(d), keep=3, keep_weekly=2)
    left = sorted(p.name for p in d.iterdir())
    assert "other.txt" in left
    assert len([n for n in left if n.startswith("companion-")]) == 5     # 最新 3 + 兩個較舊的週


async def test_failed_backup_cleans_partial_files(tmp_path, monkeypatch):
    live = await make_live(tmp_path)
    cfg = make_cfg(tmp_path)
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(backup.shutil, "copyfileobj", boom)      # 壓縮階段失敗
    with pytest.raises(OSError):
        await backup.backup_now(cfg)
    bdir = backup.backup_dir(cfg)
    assert os.path.isdir(bdir) and os.listdir(bdir) == []
    await live.close()


async def test_backup_runs_off_event_loop_thread(tmp_path, monkeypatch):
    live = await make_live(tmp_path)
    cfg = make_cfg(tmp_path)
    main = threading.get_ident()
    seen = {}
    real = backup.snapshot_sync

    def spy(*a, **k):
        seen["tid"] = threading.get_ident()
        return real(*a, **k)

    monkeypatch.setattr(backup, "snapshot_sync", spy)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.001)
            ticks += 1

    t = asyncio.create_task(ticker())
    await backup.backup_now(cfg)
    t.cancel()
    assert seen["tid"] != main
    await live.close()


async def test_loop_backs_up_at_startup_only_when_stale(tmp_path):
    live = await make_live(tmp_path)
    cfg = make_cfg(tmp_path)

    async def run_loop_once():
        t = asyncio.create_task(backup.backup_loop(cfg, check_every=3600))
        await asyncio.sleep(0.5)
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass

    await run_loop_once()
    items = backup.list_backups(backup.backup_dir(cfg))
    assert len(items) == 1                       # 沒有備份 → 啟動補一份
    await run_loop_once()
    assert len(backup.list_backups(backup.backup_dir(cfg))) == 1      # 夠新 → 不重複
    old = items[0]["path"]
    past = datetime.now().timestamp() - 21 * 3600
    os.utime(old, (past, past))
    await run_loop_once()
    assert len(backup.list_backups(backup.backup_dir(cfg))) == 2      # >20h → 補一份
    await live.close()


async def test_loop_disabled(tmp_path):
    live = await make_live(tmp_path)
    cfg = make_cfg(tmp_path, enabled=False)
    t = asyncio.create_task(backup.backup_loop(cfg, check_every=3600))
    await asyncio.sleep(0.3)
    t.cancel()
    assert not os.path.exists(backup.backup_dir(cfg)) or backup.list_backups(backup.backup_dir(cfg)) == []
    await live.close()


async def test_restore_flow(tmp_path):
    live = await make_live(tmp_path, rows=3)
    cfg = make_cfg(tmp_path)
    path = await backup.backup_now(cfg)
    await live.execute("INSERT INTO kv(key,value) VALUES('after','backup')")
    await live.close()
    out = backup.restore_sync(cfg, path)
    assert out == os.path.abspath(str(tmp_path / "live.db"))
    kv = read_kv(out)
    assert "after" not in kv and kv["k2"] == "v2"
    kept = [f for f in os.listdir(tmp_path) if ".before-restore-" in f]
    assert any(f.endswith(".db") or ".before-restore-" in f for f in kept)
    old = [f for f in kept if not f.endswith(("-wal", "-shm"))][0]
    assert read_kv(str(tmp_path / old))["after"] == "backup"        # 原 DB 完整保留
    d2 = await DB.open(str(tmp_path / "live.db"))                    # 還原後可正常開啟
    assert (await d2.fetchone("SELECT value FROM kv WHERE key='k1'"))["value"] == "v1"
    await d2.close()


async def test_restore_refuses_corrupt_backup(tmp_path):
    live = await make_live(tmp_path)
    await live.close()
    bad = tmp_path / "companion-20260101-000000.db"
    bad.write_bytes(b"not a database" * 100)
    with pytest.raises(RuntimeError):
        backup.restore_sync(make_cfg(tmp_path), str(bad))
    assert read_kv(str(tmp_path / "live.db"))["k0"] == "v0"          # 現有 DB 沒被動到


async def test_app_restore_requires_yes(tmp_path, monkeypatch, capsys):
    import app
    live = await make_live(tmp_path)
    cfg = make_cfg(tmp_path)
    path = await backup.backup_now(cfg)
    await live.close()
    monkeypatch.setattr("companion.config.load_config", lambda p="config.yaml": cfg)
    assert app.do_restore(path, False) == 1
    assert app.do_restore(str(tmp_path / "missing.db"), True) == 2
    assert app.do_restore(path, True) == 0
    assert app.parse_args(["--restore", "x.db", "--yes"]).yes is True


async def test_integrity_failure_deletes_partial(tmp_path, monkeypatch):
    live = await make_live(tmp_path)
    cfg = make_cfg(tmp_path)
    real = sqlite3.connect

    class Conn(sqlite3.Connection):
        def execute(self, sql, *a):
            if "integrity_check" in sql:
                return real(":memory:").execute("SELECT 'corrupt'")
            return super().execute(sql, *a)

    monkeypatch.setattr(backup.sqlite3, "connect", lambda *a, **k: real(*a, factory=Conn, **k))
    with pytest.raises(RuntimeError):
        await backup.backup_now(cfg)
    assert os.listdir(backup.backup_dir(cfg)) == []
    await live.close()
