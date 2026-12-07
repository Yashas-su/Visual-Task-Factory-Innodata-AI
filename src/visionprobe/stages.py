"""Pipeline stages shared by the CLI and tests: generate, perturb, verify, evaluate, analyze, audit."""
from __future__ import annotations

from pathlib import Path

from .core.config import RunConfig
from .core.io import read_jsonl, write_json, write_jsonl
from .core.schema import Task
from .factory import generate, load_tasks
from .perturb import build_perturbed
from .verify.determinism import write_manifest


def stage_generate(cfg: RunConfig, log=None) -> dict:
    s = generate(cfg, log)
    write_manifest(cfg.out_dir)
    return s


def stage_perturb(cfg: RunConfig, log=None) -> int:
    """Append deterministic perturbed copies of a base-task subset to ``tasks.jsonl`` (idempotent)."""
    root = Path(cfg.out_dir)
    tasks = [t for t in load_tasks(root) if t.variant != "perturbed"]
    new = build_perturbed(tasks, root, cfg.perturb_subset, cfg.seed, tuple(cfg.perturb_kinds), tuple(cfg.perturb_severities))
    write_jsonl(root / "tasks.jsonl", [t.to_dict() for t in tasks + new])
    write_manifest(root)
    if log:
        log(f"perturbed: {len(new)} tasks from {len({t.base_id for t in new})} base tasks")
    return len(new)


def build_all(cfg: RunConfig) -> None:
    """Generate + perturb (used by the regeneration determinism check)."""
    stage_generate(cfg)
    stage_perturb(cfg)


def stage_verify(cfg: RunConfig, results_dir=None, audit_dir=None, regen: bool = True) -> dict:
    from .verify.report import build_validation
    tasks = load_tasks(cfg.out_dir)
    return build_validation(cfg, cfg.out_dir, tasks, results_dir, audit_dir, regen, build=build_all if regen else None)
