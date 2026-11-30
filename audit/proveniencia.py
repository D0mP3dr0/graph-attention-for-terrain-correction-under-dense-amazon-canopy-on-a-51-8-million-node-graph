"""Provenance stamp for audit records.

gravar() writes a JSON record with a `_proveniencia` block (script name and sha256, git commit, host, time,
library versions) and a `_fontes` list with the path, sha256, size and mtime of every file the script read.
carimbar_existente() adds a retroactive stamp to a record written before this module existed; its sha256 values
refer to the time of stamping.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def _git(*args) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(RAIZ), *args],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except Exception:
        return None


def _versoes() -> dict:
    v = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "scipy", "torch", "torch_geometric",
                "xgboost"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    return v


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def bloco(script: str | None = None) -> dict:
    sp = Path(script) if script else None
    return {
        "script": sp.name if sp else None,
        "sha256_script": sha256(sp) if (sp and sp.exists()) else None,
        "commit": _git("rev-parse", "--short", "HEAD"),
        "tag": _git("describe", "--tags", "--abbrev=0"),
        "arvore_suja": bool(_git("status", "--porcelain")),
        "host": platform.node(),
        "em": time.strftime("%Y-%m-%dT%H:%M"),
        "versoes": _versoes(),
    }


def fontes(caminhos) -> list:
    out = []
    for c in caminhos:
        p = Path(c)
        if not p.is_absolute():
            p = RAIZ / p
        if not p.exists():
            out.append({"caminho": str(c), "estado": "AUSENTE"})
            continue
        out.append({
            "caminho": str(p.relative_to(RAIZ)).replace("\\", "/")
            if str(p).startswith(str(RAIZ)) else str(p),
            "sha256": sha256(p), "bytes": p.stat().st_size,
            "mtime": time.strftime("%Y-%m-%d %H:%M",
                                   time.localtime(p.stat().st_mtime))})
    return out


def gravar(saida, dados: dict, fontes_lidas=(), script: str | None = None):
    p = Path(saida)
    corpo = {"_proveniencia": bloco(script), "_fontes": fontes(fontes_lidas),
             **dados}
    p.write_text(json.dumps(corpo, indent=2, ensure_ascii=False, default=float),
                 encoding="utf-8")
    return p


def carimbar_existente(alvo, fontes_lidas=(), script: str | None = None,
                       nota: str | None = None) -> bool:
    p = Path(alvo)
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(d, dict):
        return False
    b = bloco(script)
    b["retroativo"] = True
    b["sha256_script_no_momento_do_carimbo"] = b.pop("sha256_script")
    if nota:
        b["nota"] = nota
    anterior = d.pop("_proveniencia", None)
    d.pop("_fontes", None)
    if anterior:
        b["carimbo_anterior"] = {k: anterior.get(k)
                                 for k in ("script", "commit", "em")}
    d = {"_proveniencia": b, "_fontes": fontes(fontes_lidas), **d}
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=float),
                 encoding="utf-8")
    return True
