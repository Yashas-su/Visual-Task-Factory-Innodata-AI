"""``vp`` command line: generate | perturb | verify | evaluate | analyze | audit | all."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core.config import ConfigError, load_config

MOCK_MODELS = [
    {"provider": "mock", "kind": "oracle", "name": "mock-oracle"},
    {"provider": "mock", "kind": "random", "name": "mock-random"},
    {"provider": "mock", "kind": "always_same", "name": "mock-always-same"},
    {"provider": "mock", "kind": "always_abstain", "name": "mock-always-abstain"},
    {"provider": "mock", "kind": "noisy", "name": "mock-noisy-strong", "base_acc": 0.9, "overconfidence": 0.5},
    {"provider": "mock", "kind": "noisy", "name": "mock-noisy-mid", "base_acc": 0.7, "overconfidence": 0.8},
    {"provider": "mock", "kind": "noisy", "name": "mock-noisy-weak", "base_acc": 0.5, "overconfidence": 0.9},
]


def _log(msg: str) -> None:
    print(msg, flush=True)


def _cfg(a):
    ov = {"out_dir": a.out, "max_tasks": getattr(a, "max_tasks", None), "seed": a.seed}
    cfg = load_config(a.config, ov)
    if getattr(a, "mock", False):
        cfg.models = MOCK_MODELS
    return cfg


def _results_dir(cfg) -> Path:
    return Path(cfg.out_dir) / "results"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vp", description="VisionProbe Factory: verified visual task generation and evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, evaluating=False):
        p.add_argument("--config", default="quick", help="quick | full | path/to.yaml")
        p.add_argument("--out", default=None, help="override output directory")
        p.add_argument("--seed", type=int, default=None)
        if evaluating:
            p.add_argument("--mock", action="store_true", help="use the offline mock models (no API keys)")
            p.add_argument("--max-tasks", type=int, default=None)

    for name in ("generate", "perturb"):
        common(sub.add_parser(name))
    pv = sub.add_parser("verify")
    common(pv)
    pv.add_argument("--regen", action="store_true", help="also run the regeneration determinism test")
    pv.add_argument("--audit-dir", default=None)
    pe = sub.add_parser("evaluate")
    common(pe, True)
    pe.add_argument("--dry-run", action="store_true", help="estimate requests, tokens and cost only")
    pa = sub.add_parser("analyze")
    common(pa, True)
    pu = sub.add_parser("audit", help="seed the human-audit app items")
    common(pu)
    pu.add_argument("--n", type=int, default=110)
    pu.add_argument("--audit-dir", default="audit")
    pl = sub.add_parser("all", help="generate -> perturb -> evaluate -> analyze -> verify")
    common(pl, True)
    pl.add_argument("--regen", action="store_true")
    a = ap.parse_args(argv)

    try:
        cfg = _cfg(a)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    from . import stages
    from .factory import load_tasks

    if a.cmd in ("evaluate", "all", "analyze") and not cfg.models:
        print("no models configured: pass --mock for the offline mock models, or list models in the config "
              "(see configs/models.example.yaml; API keys come from environment variables)", file=sys.stderr)
        return 2

    if a.cmd == "generate":
        s = stages.stage_generate(cfg, _log)
        _log(f"generated {s['n_tasks']} tasks, {s['n_rejections']} rejections logged -> {cfg.out_dir}")
    elif a.cmd == "perturb":
        stages.stage_perturb(cfg, _log)
    elif a.cmd == "verify":
        v = stages.stage_verify(cfg, _results_dir(cfg), a.audit_dir, a.regen)
        _log(f"verification failures: {v['reverify']['n_failures']}; report -> {cfg.out_dir}/reports/validation_report.md")
        return 1 if v["reverify"]["n_failures"] or v["mutation"]["n_failures"] else 0
    elif a.cmd == "evaluate":
        from .eval import evaluate
        r = evaluate(cfg, cfg.out_dir, _results_dir(cfg), load_tasks(cfg.out_dir), dry_run=a.dry_run, log=_log)
        _log(str(r))
    elif a.cmd == "analyze":
        from .analysis.pipeline import analyze
        analyze(cfg, cfg.out_dir, _results_dir(cfg), Path(cfg.out_dir) / "reports", load_tasks(cfg.out_dir))
        _log(f"report -> {cfg.out_dir}/reports/report.html")
    elif a.cmd == "audit":
        import json
        from .verify.audit import seed_audit
        items, key = seed_audit(load_tasks(cfg.out_dir), a.n, cfg.seed)
        d = Path(a.audit_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "items.json").write_text(json.dumps(items, indent=1))
        (d / "key.json").write_text(json.dumps(key, indent=1))
        _log(f"seeded {len(items)} audit items -> {d}/")
    elif a.cmd == "all":
        from .analysis.pipeline import analyze
        from .eval import evaluate
        stages.stage_generate(cfg, _log)
        stages.stage_perturb(cfg, _log)
        tasks = load_tasks(cfg.out_dir)
        evaluate(cfg, cfg.out_dir, _results_dir(cfg), tasks, log=_log)
        analyze(cfg, cfg.out_dir, _results_dir(cfg), Path(cfg.out_dir) / "reports", tasks)
        v = stages.stage_verify(cfg, _results_dir(cfg), None, a.regen)
        _log(f"done: report -> {cfg.out_dir}/reports/report.html ; validation -> {cfg.out_dir}/reports/validation_report.md")
        return 1 if v["reverify"]["n_failures"] or v["mutation"]["n_failures"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
