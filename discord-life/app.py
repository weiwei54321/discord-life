#!/usr/bin/env python
"""唯一啟動器。

python app.py               正式啟動
python app.py --check       驗證設定 / API key / 模型 / token
python app.py --chat ID     終端機對話（可加 --seed N --clock-speed X）
python app.py --reembed     換 embedding 模型後重算向量
python app.py --restore FILE [--yes]   從備份還原資料庫（需先停止 bot；原 DB 會留成 .before-restore-*）
"""
from __future__ import annotations

import sys

if sys.version_info < (3, 10):
    sys.exit("需要 Python 3.10 以上，目前是 " + sys.version.split()[0])

import argparse
import asyncio
import importlib
import logging
import logging.handlers
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# import 名稱 -> pip 名稱
REQUIRED = {
    "discord": "discord.py", "httpx": "httpx", "aiosqlite": "aiosqlite", "numpy": "numpy",
    "yaml": "PyYAML", "tzdata": "tzdata", "opencc": "opencc-python-reimplemented",
}


def _load_dotenv(path: str = ".") -> None:
    """極簡 .env 解析（不依賴任何套件，bootstrap 階段用）。"""
    p = Path(path)
    p = p / ".env" if p.is_dir() else p
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


def _missing() -> list[str]:
    out = []
    for mod, pipname in REQUIRED.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            out.append(pipname)
    return out


def ensure_deps() -> None:
    miss = _missing()
    if not miss:
        return
    print(f"缺少套件：{', '.join(miss)}", file=sys.stderr)
    if os.environ.get("AUTO_INSTALL", "0") != "1":
        sys.exit("請執行 pip install -r requirements.txt，或在 .env 設定 AUTO_INSTALL=1")
    if os.environ.get("_COMPANION_REEXEC") == "1":
        sys.exit("自動安裝後仍缺少套件，請手動檢查 pip install -r requirements.txt")
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")]
    print("AUTO_INSTALL=1，正在安裝依賴…", file=sys.stderr)
    if subprocess.call(cmd) != 0:
        print("安裝失敗，改用 --user 重試…", file=sys.stderr)
        if subprocess.call(cmd + ["--user"]) != 0:
            sys.exit("pip install 失敗，請手動安裝")
    os.environ["_COMPANION_REEXEC"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)


def setup_dirs_and_logging(verbose: bool = False) -> None:
    for d in ("data", "data/sandbox", "logs"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.handlers.RotatingFileHandler(ROOT / "logs" / "companion.log", maxBytes=2_000_000,
                                              backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    root.handlers[:] = [sh, fh]
    logging.getLogger("discord").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="discord life 陪伴型 Discord bot")
    ap.add_argument("--check", action="store_true", help="驗證設定、API key、模型與 token")
    ap.add_argument("--chat", metavar="ID", help="終端機對話模式（角色 id）")
    ap.add_argument("--reembed", action="store_true", help="重算所有記憶向量")
    ap.add_argument("--restore", metavar="FILE", help="從備份檔還原資料庫（需加 --yes 確認）")
    ap.add_argument("--yes", action="store_true", help="確認執行 --restore")
    ap.add_argument("--seed", type=int, default=None, help="固定亂數種子（重現行為）")
    ap.add_argument("--clock-speed", type=float, default=1.0, help="時間加速倍率（測試用）")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    from companion import console, runtime  # E 模組，延遲 import

    lock = None
    if not (args.check or args.reembed or args.chat):
        # Discord 模式：先拿單實例鎖再 build_context（開資料庫、跑 migration），第二個程序不會先動到資料庫
        try:
            lock = runtime.acquire_discord_lock({})
        except runtime.InstanceLockError as e:
            logging.getLogger("app").error("%s；請先關掉另一個程序再啟動", e)
            return 1
    try:
        ctx = await runtime.build_context({}, seed=args.seed, clock_speed=args.clock_speed)
    except BaseException:
        runtime.release_instance_lock(lock)
        raise
    try:
        if args.check:
            return int(await runtime.run_check(ctx) or 0)
        if args.reembed:
            await runtime.reembed(ctx)
            return 0
        if args.chat:
            await console.run_chat(ctx, args.chat)
            return 0
        await runtime.run_discord(ctx, instance_lock=lock)
        return 0
    finally:
        for closer in (getattr(ctx.llm, "aclose", None), getattr(ctx.db, "close", None)):
            try:
                if closer:
                    await closer()
            except Exception:
                logging.getLogger("app").exception("關閉資源失敗")
        runtime.release_instance_lock(lock)     # 資料庫關好才放鎖


def _secure_env_file() -> None:
    """POSIX：盡力把 .env 權限改成 600（Windows 無效，略過）。"""
    if os.name != "posix":
        return
    try:
        p = ROOT / ".env"
        if p.is_file() and (p.stat().st_mode & 0o077):
            p.chmod(0o600)
    except OSError:
        pass


def do_restore(path: str, yes: bool) -> int:
    from companion import backup
    from companion.config import load_config

    cfg = load_config(str(ROOT / "config.yaml"))
    f = Path(path)
    if not f.is_file():
        print(f"找不到備份檔：{f}", file=sys.stderr)
        return 2
    dst = Path(backup.db_path(cfg)).resolve()
    if not yes:
        print(f"將用 {f} 取代目前的資料庫 {dst}。\n"
              f"現有資料庫會保留為 {dst.name}.before-restore-<時間>。請先確認 bot 已停止，然後加上 --yes 再執行。")
        return 1
    try:
        out = backup.restore_sync(cfg, str(f))
    except Exception as e:
        print(f"還原失敗：{e}", file=sys.stderr)
        return 1
    print(f"已還原到 {out}（舊資料庫已保留為 .before-restore-*）。")
    return 0


def main(argv=None) -> int:
    _load_dotenv(str(ROOT))
    _secure_env_file()
    ensure_deps()
    args = parse_args(argv)
    if args.restore:
        return do_restore(args.restore, args.yes)
    setup_dirs_and_logging(args.verbose)
    try:
        return asyncio.run(amain(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
