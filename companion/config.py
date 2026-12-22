"""設定載入：極簡 .env 解析、config.yaml、characters/*.yaml。"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .types import Obj

REQUIRED_CHAR_KEYS = ("id", "token_env", "name", "aliases", "identity", "personality",
                      "texting_habits", "temperament", "schedule")


class ConfigError(Exception):
    pass


def load_dotenv(path: str = ".") -> None:
    """極簡 .env 解析（path 可為資料夾或檔案）。不覆蓋已存在的環境變數。"""
    p = Path(path)
    if p.is_dir():
        p = p / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].rstrip()
        if k and k not in os.environ:
            os.environ[k] = v


def load_config(path: str = "config.yaml") -> Obj:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"找不到設定檔：{path}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} 不是合法的 YAML：{e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path} 最上層必須是 mapping")
    owner = os.environ.get("OWNER_ID", "").strip()
    if owner:
        try:
            data["owner_id"] = int(owner)
        except ValueError as e:
            raise ConfigError(f"OWNER_ID 必須是數字，目前是 {owner!r}") from e
    else:
        data.setdefault("owner_id", 0)
    return Obj(data)


def load_characters(cfg: Obj) -> dict[str, Obj]:
    cdir = Path((cfg.raw().get("paths") or {}).get("characters", "characters"))
    if not cdir.is_dir():
        raise ConfigError(f"找不到角色資料夾：{cdir}")
    out: dict[str, Obj] = {}
    for f in sorted(cdir.glob("*.yaml")):
        if f.name.startswith("_"):
            continue
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            raise ConfigError(f"{f.name} 不是合法的 YAML：{e}") from e
        if not isinstance(data, dict):
            raise ConfigError(f"{f.name} 最上層必須是 mapping")
        missing = [k for k in REQUIRED_CHAR_KEYS if k not in data or data[k] in (None, "")]
        if missing:
            raise ConfigError(f"{f.name} 缺少必填欄位：{', '.join(missing)}")
        if not isinstance(data["aliases"], list):
            raise ConfigError(f"{f.name} 的 aliases 必須是清單")
        for k in ("temperament", "schedule", "texting_habits"):
            if not isinstance(data[k], dict):
                raise ConfigError(f"{f.name} 的 {k} 必須是 mapping")
        cid = str(data["id"])
        if cid in out:
            raise ConfigError(f"{f.name} 的角色 id 重複：{cid}")
        data["id"] = cid
        out[cid] = Obj(data)
    return out
