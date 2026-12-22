"""pyeval 硬化（audit hook 安全網；非安全邊界）。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from companion.tools.pyeval import run_pyeval

pytestmark = pytest.mark.asyncio
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def pycfg(cfg, tmp_path):
    cfg.raw()["paths"]["sandbox"] = str(tmp_path / "sb")
    cfg.raw()["pyeval"]["timeout_s"] = 4
    return cfg


async def ev(code, pycfg, db, clock):
    return await run_pyeval(code, pycfg, db, clock, "x", 1)


async def test_read_project_file_denied(pycfg, db, clock):
    out = await ev(f"print(open(r'{ROOT / 'config.yaml'}').read()[:20])", pycfg, db, clock)
    assert "PermissionError" in out and "安全限制" in out and "models" not in out


async def test_read_env_file_denied(pycfg, db, clock, tmp_path):
    out = await ev(f"print(open(r'{ROOT / '.env'}').read())", pycfg, db, clock)
    assert "PermissionError" in out   # 不論檔案存不存在，都先被擋下


async def test_read_home_dir_denied(pycfg, db, clock):
    home = Path.home()
    out = await ev(f"import os\nprint(os.listdir(r'{home}'))", pycfg, db, clock)
    assert "PermissionError" in out
    out = await ev(f"print(open(r'{home / '.ssh' / 'id_rsa'}').read())", pycfg, db, clock)
    assert "PermissionError" in out


async def test_read_data_db_denied(pycfg, db, clock):
    out = await ev(f"print(open(r'{ROOT / 'data' / 'companion.db'}','rb').read(10))", pycfg, db, clock)
    assert "PermissionError" in out


async def test_write_outside_denied(pycfg, db, clock, tmp_path):
    target = tmp_path / "evil.txt"
    out = await ev(f"open(r'{target}','w').write('x')", pycfg, db, clock)
    assert "PermissionError" in out and not target.exists()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    out = await ev(f"import os\nos.remove(r'{victim}')", pycfg, db, clock)
    assert "PermissionError" in out and victim.exists()
    out = await ev(f"import os\nos.rename(r'{victim}', r'{victim}.x')", pycfg, db, clock)
    assert "PermissionError" in out and victim.exists()
    out = await ev(f"import os\nos.mkdir(r'{tmp_path / 'newdir'}')", pycfg, db, clock)
    assert "PermissionError" in out and not (tmp_path / "newdir").exists()
    out = await ev(f"import shutil\nshutil.rmtree(r'{tmp_path}')", pycfg, db, clock)
    assert "PermissionError" in out and victim.exists()


async def test_write_in_sandbox_allowed(pycfg, db, clock, tmp_path):
    code = ("open('a.txt','w').write('hello')\n"
            "import os\nos.mkdir('d')\nos.rename('a.txt','d/b.txt')\n"
            "print(open('d/b.txt').read(), os.listdir('.'))\nos.remove('d/b.txt')\nos.rmdir('d')")
    out = await ev(code, pycfg, db, clock)
    assert out.startswith("hello") and "Error" not in out


async def test_stdlib_imports_still_work(pycfg, db, clock):
    code = ("import math, datetime, json, statistics, fractions, decimal, itertools, re, zoneinfo, random, "
            "collections, string, textwrap\n"
            "from zoneinfo import ZoneInfo\n"
            "d = datetime.datetime(2026,5,1,12,tzinfo=ZoneInfo('Asia/Taipei'))\n"
            "print(math.sqrt(16), d.isoformat(), statistics.mean([1,2,3]), fractions.Fraction(1,3)+1, "
            "decimal.Decimal('0.1')*3, len(list(itertools.permutations(range(3)))), re.findall(r'\\d+','a12b3'), "
            "json.dumps({'a':1}))")
    out = await ev(code, pycfg, db, clock)
    assert out.startswith("4.0 2026-05-01T12:00:00+08:00 2 4/3 0.3 6 ['12', '3'] {\"a\": 1}"), out


async def test_normal_calc_unchanged(pycfg, db, clock):
    assert await ev("print(6*7)", pycfg, db, clock) == "42"
    out = await ev("raise ValueError('boom')", pycfg, db, clock)
    assert "ValueError" in out and "boom" in out
    out = await ev("print('你好')", pycfg, db, clock)
    assert out == "你好"
    out = await ev("x = (", pycfg, db, clock)
    assert "SyntaxError" in out


async def test_network_denied(pycfg, db, clock):
    code = "import socket\ns = socket.socket()\ns.connect(('127.0.0.1', 9))"
    out = await ev(code, pycfg, db, clock)
    assert "PermissionError" in out and "網路" in out
    out = await ev("import socket\nprint(socket.gethostbyname('example.com'))", pycfg, db, clock)
    assert "PermissionError" in out
    out = await ev("import urllib.request\nurllib.request.urlopen('http://example.com')", pycfg, db, clock)
    assert "PermissionError" in out


async def test_network_allowed_by_config(pycfg, db, clock):
    pycfg.raw()["pyeval"]["allow_network"] = True
    out = await ev("import socket\ns = socket.socket()\ns.settimeout(0.5)\n"
                   "try:\n    s.connect(('127.0.0.1', 9))\nexcept PermissionError as e:\n    print('DENIED')\n"
                   "except OSError:\n    print('allowed-but-refused')", pycfg, db, clock)
    assert "DENIED" not in out and "allowed-but-refused" in out


async def test_subprocess_denied(pycfg, db, clock):
    for code in ("import subprocess,sys\nsubprocess.run([sys.executable,'-c','print(1)'])",
                 "import os\nos.system('echo hi')",
                 "import os\nos.popen('echo hi')",
                 "import ctypes"):
        out = await ev(code, pycfg, db, clock)
        assert "PermissionError" in out, (code, out)
    if hasattr(os, "fork"):
        out = await ev("import os\nos.fork()", pycfg, db, clock)
        assert "PermissionError" in out


async def test_timeout_still_kills(pycfg, db, clock):
    pycfg.raw()["pyeval"]["timeout_s"] = 1
    t = time.monotonic()
    out = await ev("while True: pass", pycfg, db, clock)
    assert time.monotonic() - t < 8 and "逾時" in out


async def test_env_not_leaked(pycfg, db, clock, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-SECRET")
    out = await ev("import os; print(sorted(os.environ))", pycfg, db, clock)
    assert "SECRET" not in out and "OPENROUTER" not in out


async def test_code_too_long_refused(pycfg, db, clock):
    pycfg.raw()["pyeval"]["max_code_chars"] = 50
    out = await ev("print(1)\n" + "#" * 100, pycfg, db, clock)
    assert "太長" in out
    row = await db.fetchone("SELECT * FROM tool_log ORDER BY id DESC LIMIT 1")
    assert row and "太長" in row["output"]


@pytest.mark.skipif(sys.platform == "win32", reason="rlimit 僅 POSIX")
async def test_memory_limit_posix(pycfg, db, clock):
    pycfg.raw()["pyeval"]["memory_mb"] = 128
    out = await ev("x = bytearray(600*1024*1024)\nprint('allocated')", pycfg, db, clock)
    assert "allocated" not in out and "MemoryError" in out


@pytest.mark.skipif(sys.platform != "win32", reason="Job Object 僅 Windows")
async def test_memory_limit_windows(pycfg, db, clock):
    pycfg.raw()["pyeval"]["memory_mb"] = 128
    out = await ev("x = bytearray(600*1024*1024)\nprint('allocated')", pycfg, db, clock)
    assert "allocated" not in out
