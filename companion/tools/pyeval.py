"""pyeval：在受限子程序中執行 Python（不審查程式碼）。

防護（盡力而為，非安全邊界）：清掉環境變數、逾時、audit hook 擋檔案/網路/子行程/ctypes、
資源上限（POSIX rlimit；Windows Job Object）、程式碼長度上限。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys

log = logging.getLogger(__name__)

PYEVAL_TOOL = {
    "type": "function",
    "function": {
        "name": "pyeval",
        "description": "執行一小段 Python 取得精確結果（日期計算、數學、字串處理）。用 print() 輸出結果。"
                       "只在需要精確答案時使用，回覆時用自己的話說結果，不要貼程式碼。",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "要執行的 Python 程式碼"}},
            "required": ["code"],
        },
    },
}

_KEEP_ENV = ("SYSTEMROOT", "PATH", "COMSPEC", "PATHEXT", "WINDIR")

# ---------------------------------------------------------------------------
# 重要：下面的 audit hook 只是「防意外與隨手濫用」的安全網，**不是安全邊界**。
# 刻意寫得夠狠的程式碼（例如利用直譯器內部、已載入的 C 擴充等）仍可能繞過。
# 真正的防線是：祕密不要放在專案檔案裡（VPS 上改用真正的環境變數）、
# OpenRouter 設花費上限、.env 權限 600、備份定期搬離主機。
# ---------------------------------------------------------------------------
_BOOTSTRAP = r'''
import sys, os, json


def _main():
    for st in (sys.stdout, sys.stderr):   # -I ignores PYTHONIOENCODING
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    code, pol = payload["code"], payload["policy"]
    sys.dont_write_bytecode = True
    import sysconfig, threading, traceback
    try:
        import zoneinfo
        tzp = [str(x) for x in zoneinfo.TZPATH]
    except Exception:
        tzp = []
    sep = os.sep

    def norm(p):
        return os.path.normcase(os.path.realpath(p)).rstrip("\\/") or sep

    def under(p, roots):
        for r in roots:
            if p == r or p.startswith(r + sep):
                return True
        return False

    sandbox = norm(pol["sandbox"])
    prefixes = {norm(x) for x in (sys.prefix, sys.base_prefix, sys.exec_prefix) if x}
    libroots = {norm(x) for x in tzp}
    for v in sysconfig.get_paths().values():
        libroots.add(norm(v))
    for e in sys.path:
        if e and os.path.exists(e):
            n = norm(e)
            if under(n, prefixes):
                libroots.add(n)
    libroots = sorted(libroots)
    # 專案敏感位置（資料庫/備份/使用者圖庫/.env）：就算剛好落在可讀範圍內也一律拒絕（沙盒本身除外）。
    # 若某個敏感根目錄是函式庫路徑的祖先（例如 venv 在 data/ 底下），就不能整個擋，退回只擋檔案本身。
    deny_roots, deny_prefixes = [], []
    for d in pol.get("deny_roots") or []:
        n = norm(d)
        if any(lr == n or lr.startswith(n + sep) for lr in libroots):
            continue
        deny_roots.append(n)
    for d in pol.get("deny_prefixes") or []:
        deny_prefixes.append(norm(d))

    def denied(p):
        if under(p, [sandbox]):
            return False
        return under(p, deny_roots) or any(p.startswith(x) for x in deny_prefixes)
    devnull = {os.path.normcase(os.devnull), os.path.normcase("/dev/null"), os.path.normcase("/dev/urandom"),
               os.path.normcase("/dev/random"), "nul", os.path.normcase("\\\\.\\nul")}
    allow_net, allow_sub = bool(pol.get("allow_network")), bool(pol.get("allow_subprocess"))
    wflags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
    local = threading.local()

    M = pol["msg"]

    def deny(key, extra=""):
        raise PermissionError(M["prefix"] + M.get(key, key) + extra + M["suffix"])

    def need(path, roots, what):
        if isinstance(path, int) or path is None:
            return
        try:
            p = norm(os.fsdecode(path))
        except Exception:
            deny(what)
        if p in devnull:
            return
        if denied(p) or not under(p, roots):
            deny(what, ": " + os.path.basename(p)[:40])

    def sqlite_target(db):
        """sqlite3.connect / ATTACH 的目標 → 檔案路徑；記憶體資料庫回 None。"""
        if isinstance(db, (bytes, bytearray)):
            db = os.fsdecode(bytes(db))
        elif not isinstance(db, str):
            db = os.fsdecode(db)
        if db in ("", ":memory:"):
            return None
        if db.lower().startswith("file:"):
            rest, _, query = db[5:].partition("?")
            q = query.lower().replace(" ", "")
            if "mode=memory" in q:
                return None
            if rest.startswith("//"):
                host, _, rest = rest[2:].partition("/")
                if host not in ("", "localhost"):
                    deny("sqlite")
                rest = "/" + rest
            from urllib.parse import unquote
            rest = unquote(rest)
            if os.name == "nt" and len(rest) >= 3 and rest[0] == "/" and rest[2] == ":":
                rest = rest[1:]
            if rest in ("", ":memory:"):
                return None
            return rest
        return db

    def need_sqlite(db):
        try:
            t = sqlite_target(db)
        except PermissionError:
            raise
        except Exception:
            deny("sqlite")
        if t is None:
            return
        try:
            p = norm(t)
        except Exception:
            deny("sqlite")
        if denied(p) or not under(p, [sandbox]):
            deny("sqlite", ": " + os.path.basename(p)[:40])

    SQLITE_ATTACH = 24

    def sqlite_auth(action, a1, a2, dbname, trig):
        if action == SQLITE_ATTACH:
            try:
                need_sqlite(a1 or "")
            except PermissionError:
                return 1          # SQLITE_DENY
        return 0                  # SQLITE_OK

    # ATTACH DATABASE 不會觸發任何 audit 事件，而且在 'sqlite3.connect/handle' 事件時連線還沒初始化完、
    # 不能設 authorizer。所以先載入 sqlite3、把 connect 包一層：連上後立刻裝 authorizer 擋沙盒外的 ATTACH。
    # （安全網：刻意用 _sqlite3 或 set_authorizer(None) 仍可繞過，但 connect 本身的路徑檢查在 audit hook 裡。）
    try:
        import sqlite3 as _sq, sqlite3.dbapi2 as _sqd
        _orig_connect = _sq.connect
        _set_auth = _sq.Connection.set_authorizer

        def _guarded_connect(*a, **kw):
            conn = _orig_connect(*a, **kw)
            try:
                _set_auth(conn, sqlite_auth)
            except Exception:
                conn.close()
                deny("sqlite")
            return conn

        _guarded_connect.__doc__ = _orig_connect.__doc__
        _sq.connect = _sqd.connect = _guarded_connect
    except ImportError:
        pass

    WRITE_EVENTS = {
        "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.rename": (0, 1), "os.link": (0, 1),
        "os.symlink": (0, 1), "os.chmod": (0,), "os.chown": (0,), "os.truncate": (0,), "os.utime": (0,),
        "os.mkfifo": (0,), "os.mknod": (0,), "os.chflags": (0,), "shutil.rmtree": (0,),
        "shutil.copyfile": (0, 1), "shutil.copymode": (0, 1), "shutil.copystat": (0, 1),
        "shutil.copytree": (0, 1), "shutil.move": (0, 1), "shutil.chown": (0,), "shutil.make_archive": (0, 1),
        "shutil.unpack_archive": (0, 1),
    }
    SUBPROC = ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
               "os.forkpty", "pty.spawn", "os.kill", "os.killpg", "webbrowser.open")
    NET_OK = ("socket.gethostname", "socket.__new__", "socket.getservbyname", "socket.getservbyport")

    def check(event, args):
        if event == "open":
            path, mode, flags = args[0], args[1], args[2]
            write = False
            if isinstance(mode, str) and any(c in mode for c in "wax+"):
                write = True
            if isinstance(flags, int) and flags & wflags:
                write = True
            if write:
                need(path, [sandbox], "write")
            else:
                need(path, libroots + [sandbox], "read")
        elif event in WRITE_EVENTS:
            for i in WRITE_EVENTS[event]:
                if i < len(args):
                    need(args[i], [sandbox], "modify")
        elif event in ("os.listdir", "os.scandir"):
            need(args[0] if args else None, libroots + [sandbox], "list")
        elif event == "sqlite3.connect":
            need_sqlite(args[0] if args else "")
        elif event in ("sqlite3.enable_load_extension", "sqlite3.load_extension"):
            if event == "sqlite3.load_extension" or (len(args) > 1 and args[1]):
                deny("sqlite")
        elif event in ("_winapi.CreateFile", "_winapi.OpenProcess", "_winapi.CreateFileMapping",
                       "_winapi.OpenFileMapping", "msvcrt.open_osfhandle"):
            # 這些不會觸發 open 事件（Windows 直接開檔/開其他行程）；子行程沒開放時也用不到
            if not allow_sub:
                deny("rawfile")
        elif event == "os.fork":
            deny("fork")
        elif event == "import":
            name = str(args[0])
            if name == "ctypes" or name.startswith("ctypes.") or name == "_ctypes":
                deny("ctypes")
        elif event.startswith("ctypes."):
            deny("ctypes")
        elif not allow_sub and (event in SUBPROC or event.startswith(("os.exec", "os.spawn", "os.posix_spawn"))):
            deny("subproc")
        elif not allow_net and (event.startswith(("socket.", "urllib.", "http.client.", "ftplib.", "smtplib.",
                                                  "telnetlib.", "poplib.", "imaplib.")) and event not in NET_OK):
            deny("net")

    def hook(event, args):
        if getattr(local, "busy", False):
            return
        local.busy = True
        try:
            check(event, args)
        finally:
            local.busy = False

    limits = pol.get("limits") or {}
    if limits and os.name == "posix":
        try:
            import resource
            for name, val in limits.items():
                try:
                    r = getattr(resource, name)
                    resource.setrlimit(r, (int(val), int(val)))
                except Exception:
                    pass
        except Exception:
            pass
    sys.addaudithook(hook)
    g = {"__name__": "__main__", "__builtins__": __builtins__}
    try:
        exec(compile(code, "<pyeval>", "exec"), g)
    except Exception:
        t, v, tb = sys.exc_info()
        traceback.print_exception(t, v, tb.tb_next if tb and tb.tb_next else tb)
        sys.stdout.flush()
        os._exit(1)


_main()
'''


_MSG = {"prefix": "pyeval 安全限制：", "suffix": "（這個環境只能做純計算，不能碰檔案、網路或外部程式）",
        "write": "禁止寫入沙盒外的檔案", "read": "禁止讀取沙盒外的檔案", "modify": "禁止修改沙盒外的檔案",
        "list": "禁止列出沙盒外的資料夾", "fork": "禁止 fork", "ctypes": "禁止使用 ctypes",
        "subproc": "禁止啟動外部程式", "net": "禁止網路連線",
        "sqlite": "只能用記憶體資料庫或沙盒內的 SQLite 檔案", "rawfile": "禁止直接開啟系統檔案代碼"}


def _sensitive_paths(cfg) -> tuple[list[str], list[str]]:
    """pyeval 永遠不能碰的地方：資料庫所在資料夾、資料庫檔（含 -wal/-shm）、備份、使用者圖庫、.env。"""
    roots: list[str] = []
    prefixes: list[str] = []
    paths = cfg.get("paths") if hasattr(cfg, "get") else None
    get = (lambda k, d: paths.get(k, d)) if paths is not None else (lambda k, d: d)
    db = str(get("db", "data/companion.db") or "")
    if db and db != ":memory:" and not db.startswith("file:"):
        dbp = os.path.abspath(db)
        prefixes.append(dbp)                  # companion.db、companion.db-wal、companion.db-shm…
        roots.append(os.path.dirname(dbp))    # 通常是 data/
    roots.append(os.path.abspath(str(get("media_store", "data/media_store") or "data/media_store")))
    try:
        b = cfg.get("backup") if hasattr(cfg, "get") else None
        bdir = (b.get("dir") if b is not None else None) or "data/backups"
    except Exception:
        bdir = "data/backups"
    roots.append(os.path.abspath(str(bdir)))
    roots.append(os.path.abspath("data"))
    prefixes.append(os.path.abspath(".env"))
    return roots, prefixes


def _clean_env(sandbox: str | None = None) -> dict:
    env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
    if sandbox:
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = sandbox
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _kill_tree(proc) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=5)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def _windows_job(proc, mem_mb: int, allow_subprocess: bool):
    """Windows：建立 Job Object 限制記憶體（與禁止再開子行程），並把子行程放進去。失敗回 None（只靠逾時）。"""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = EXT()
        flags = 0x100 | 0x2000          # PROCESS_MEMORY | KILL_ON_JOB_CLOSE
        info.ProcessMemoryLimit = int(mem_mb) * 1024 * 1024
        if not allow_subprocess:
            flags |= 0x8                # ACTIVE_PROCESS
            info.BasicLimitInformation.ActiveProcessLimit = 1
        info.BasicLimitInformation.LimitFlags = flags
        ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        sp = proc._transport.get_extra_info("subprocess")
        ok = ok and k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(sp._handle)))
        if not ok:
            k32.CloseHandle(job)
            return None
        return (k32, job)
    except Exception:
        log.debug("job object setup failed", exc_info=True)
        return None


def _close_job(job) -> None:
    if job:
        try:
            job[0].CloseHandle(job[1])
        except Exception:
            pass


def _posix_limits(timeout: float, mem_mb: int) -> dict:
    return {"RLIMIT_CPU": int(timeout) + 2, "RLIMIT_AS": int(mem_mb) * 1024 * 1024,
            "RLIMIT_FSIZE": 10 * 1024 * 1024, "RLIMIT_CORE": 0, "RLIMIT_NPROC": 256}


async def run_pyeval(code: str, cfg, db, clock, character_id: str, user_id: int) -> str:
    pc = cfg.pyeval
    timeout = float(pc.get("timeout_s", 5))
    max_chars = int(pc.get("max_output_chars", 1500))
    max_code = int(pc.get("max_code_chars", 4000))
    mem_mb = int(pc.get("memory_mb", 512))
    allow_net = bool(pc.get("allow_network", False))
    allow_sub = bool(pc.get("allow_subprocess", False))
    sandbox = os.path.abspath(str(cfg.paths.get("sandbox", "data/sandbox")))
    os.makedirs(sandbox, exist_ok=True)
    t0 = clock.now()
    import time
    r0 = time.monotonic()
    code = str(code)
    if len(code) > max_code:
        out = f"[程式碼太長（{len(code)} 字，上限 {max_code}），請縮短或拆開]"
        await _log(db, t0, character_id, user_id, code[:max_code], out, 0)
        return out
    deny_roots, deny_prefixes = _sensitive_paths(cfg)
    policy = {"msg": _MSG, "sandbox": sandbox, "allow_network": allow_net, "allow_subprocess": allow_sub,
              "deny_roots": deny_roots, "deny_prefixes": deny_prefixes,
              "limits": _posix_limits(timeout, mem_mb) if sys.platform != "win32" else {}}
    payload = json.dumps({"code": code, "policy": policy}).encode("utf-8")
    kwargs = {}
    if sys.platform != "win32":
        kwargs["start_new_session"] = True
    else:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    job = None
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-c", _BOOTSTRAP,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, cwd=sandbox, env=_clean_env(sandbox), **kwargs)
    except Exception as e:  # pragma: no cover
        out = f"[無法啟動執行環境：{e}]"
        await _log(db, t0, character_id, user_id, code, out, 0)
        return out
    # 子行程要等 stdin 收到程式碼才會動作，所以先套 Job Object 再送碼，沒有競態。
    job = _windows_job(proc, mem_mb, allow_sub)
    timed_out = False
    try:
        raw, _ = await asyncio.wait_for(proc.communicate(payload), timeout=timeout)
    except asyncio.TimeoutError:
        timed_out = True
        _kill_tree(proc)
        try:
            raw, _ = await asyncio.wait_for(proc.communicate(), timeout=2)
        except Exception:
            raw = b""
    finally:
        _close_job(job)
    text = (raw or b"").decode("utf-8", errors="replace").strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "…[輸出已截斷]"
    if timed_out:
        text = (text + "\n" if text else "") + f"[逾時：超過 {timeout:g} 秒，已終止]"
    elif not text:
        text = "[沒有輸出，記得用 print()]"
    await _log(db, t0, character_id, user_id, code, text, int((time.monotonic() - r0) * 1000))
    return text


async def _log(db, ts, character_id, user_id, code, output, ms) -> None:
    await db.execute(
        "INSERT INTO tool_log(ts,character_id,user_id,code,output,duration_ms) VALUES(?,?,?,?,?,?)",
        (ts, character_id, user_id, code, output, ms))
