"""V10: SHA-256 manifests and the regeneration test."""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

from ..core.config import RunConfig
from ..core.io import build_manifest, write_json


def dataset_manifest(root: str | Path) -> dict:
    return build_manifest(root, ("*.json", "*.jsonl", "*.png"))


def write_manifest(root: str | Path) -> dict:
    m = dataset_manifest(root)
    write_json(Path(root) / "manifest.json", m, canonical=True)
    return m


def compare_manifests(a: dict, b: dict) -> dict:
    fa, fb = a["files"], b["files"]
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    return {"identical": not diff, "n_files_a": len(fa), "n_files_b": len(fb), "differing": diff[:20], "n_differing": len(diff)}


def regeneration_check(cfg: RunConfig, reference_dir: str | Path, build) -> dict:
    """Rebuild the dataset in a temp dir with ``build(cfg) -> None`` and compare file hashes to ``reference_dir``."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg2 = replace(cfg, out_dir=str(Path(tmp) / "regen"))
        build(cfg2)
        res = compare_manifests(dataset_manifest(reference_dir), dataset_manifest(cfg2.out_dir))
    return res
