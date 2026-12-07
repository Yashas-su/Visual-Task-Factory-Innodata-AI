"""Canonical JSON, hashing, JSONL helpers and the SHA-256 artifact manifest."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator


def _round_floats(obj: Any, nd: int = 6) -> Any:
    if isinstance(obj, float):
        r = round(obj, nd)
        return 0.0 if r == 0 else r
    if isinstance(obj, dict):
        return {k: _round_floats(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, nd) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` to a canonical (sorted, compact, float-rounded) JSON string."""
    return json.dumps(_round_floats(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spec_hash(spec: dict) -> str:
    """Hash of the canonical JSON form of a spec."""
    return sha256_text(canonical_json(spec))


def write_json(path: str | Path, obj: Any, canonical: bool = False) -> None:
    """Atomically write JSON (canonical single-line, or indented for humans)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    text = canonical_json(obj) if canonical else json.dumps(_round_floats(obj), indent=2, sort_keys=True, ensure_ascii=False)
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, p)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> int:
    """Write rows as canonical JSON lines; returns the number written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(canonical_json(r) + "\n")
            n += 1
    return n


def append_jsonl(path: str | Path, row: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(canonical_json(row) + "\n")


def read_jsonl(path: str | Path) -> list[Any]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def iter_jsonl(path: str | Path) -> Iterator[Any]:
    yield from read_jsonl(path)


def environment_info() -> dict:
    """Library versions that can influence raster bytes (recorded in manifests)."""
    import matplotlib
    import numpy
    import PIL

    return {
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "numpy": numpy.__version__,
        "pillow": PIL.__version__,
        "matplotlib": matplotlib.__version__,
    }


def build_manifest(root: str | Path, patterns: Iterable[str] = ("*.json", "*.jsonl", "*.png", "*.jpg")) -> dict:
    """SHA-256 manifest of every artifact under ``root`` (relative paths, sorted)."""
    root = Path(root)
    files: dict[str, str] = {}
    for pat in patterns:
        for p in sorted(root.rglob(pat)):
            rel = p.relative_to(root).as_posix()
            if rel.startswith("manifest") or "/results/" in "/" + rel or rel.startswith(("results/", "reports/")):
                continue
            files[rel] = sha256_file(p)
    files = dict(sorted(files.items()))
    combined = sha256_text(canonical_json(files))
    return {"n_files": len(files), "combined_sha256": combined, "environment": environment_info(), "files": files}
