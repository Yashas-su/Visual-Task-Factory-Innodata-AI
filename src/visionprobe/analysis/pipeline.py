"""End-to-end analysis: metrics.json, findings.md, CSV tables and the single-file HTML report."""
from __future__ import annotations

import csv
from pathlib import Path

from ..core.config import RunConfig
from ..core.io import write_json
from ..core.schema import Task
from ..eval.runner import subquestion_tasks
from . import metrics as M
from .findings import make_findings
from .report import build_report


def calibration_models(cfg: RunConfig, names: list[str]) -> list[str]:
    real = [m.get("name", m.get("model")) for m in cfg.models if m.get("provider") != "mock"]
    if real:
        return [n for n in real if n in names]
    noisy = [m.get("name") for m in cfg.models if m.get("provider") == "mock" and m.get("kind") == "noisy"]
    return [n for n in noisy if n in names] or names


def analyze(cfg: RunConfig, data_dir: str | Path, results_dir: str | Path, out_dir: str | Path, tasks: list[Task]) -> dict:
    data_dir, results_dir, out_dir = Path(data_dir), Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resp = results_dir / "responses.jsonl"
    recs = M.build_records(tasks, resp, extra_tasks=subquestion_tasks(tasks))
    models = sorted({r["model"] for r in recs})
    cond = "direct" if "direct" in cfg.conditions else cfg.conditions[0]
    B, seed = cfg.bootstrap_samples, cfg.seed
    calib = M.calibrate_difficulty(recs, cond, calibration_models(cfg, models))
    for r in recs:
        r["tier"] = (calib.get(r["base_id"]) or calib.get(r["task_id"]) or {}).get("tier", "uncalibrated")
    c_core = M.core(recs, cond)
    tables = {
        "by_pack": M.acc_table(c_core, ("model", "pack"), B, seed),
        "by_capability": M.acc_table(c_core, ("model", "capability"), B, seed),
        "by_tier": M.acc_table(c_core, ("model", "tier"), B, seed),
        "by_condition": M.acc_table(M.core(recs), ("model", "condition"), B, seed),
        "by_variant": M.acc_table([r for r in recs if r["image_mode"] == "image" and r["repeat"] == 0 and r["condition"] == cond and r["variant"] != "subq"],
                                  ("model", "variant"), B, seed),
        "by_template": M.acc_table(c_core, ("model", "pack", "template"), 0, seed),
    }
    heat: dict[str, dict[str, float]] = {}
    for r in tables["by_pack"]:
        heat.setdefault(r["model"], {})[r["pack"]] = r["acc"]
    result = {
        "run_name": cfg.name, "models": models, "headline_condition": cond, "n_tasks": len(tasks), "n_responses": len(recs),
        "headline": M.risk_weighted_summary(recs, cond, B, seed), "tables": tables, "heatmap_pack_capability": heat,
        "pairs": M.pair_metrics(recs, cond, B, seed), "abstention": M.abstention_metrics(recs, cond, B, seed),
        "robustness": M.robustness_curves(recs, cond, min(B, 500), seed), "honest": M.honest_vs_distorted(recs, cond, B, seed),
        "decomposition": M.decomposition(recs, cond), "errors": M.error_taxonomy(recs, cond), "controls": M.control_metrics(recs),
        "repeats": M.repeat_consistency(recs, cond), "condition_delta": M.condition_delta(recs, min(B, 500), seed), "cost": M.cost_summary(recs),
        "calibration_models": calibration_models(cfg, models),
        "difficulty_tier_counts": {t: sum(1 for v in calib.values() if v["tier"] == t) for t in ("easy", "medium", "hard")},
    }
    result["findings"] = make_findings(result)
    write_json(out_dir / "metrics.json", result)
    write_json(out_dir / "difficulty_tiers.json", calib)
    (out_dir / "findings.md").write_text("# Findings\n\n" + "\n".join(f"- {f}" for f in result["findings"]) + "\n", encoding="utf-8")
    for name, rows in tables.items():
        if rows:
            with open(out_dir / f"table_{name}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    mock_models = [m.get("name", "") for m in cfg.models if m.get("provider") == "mock"]
    build_report(result, data_dir, recs, calib, out_dir / "report.html", f"VisionProbe Factory: {cfg.name} evaluation", mock_models)
    return result
