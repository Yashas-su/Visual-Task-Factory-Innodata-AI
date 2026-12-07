"""Build ``validation_report.md`` (+ ``validation.json``) with real numbers from the generated dataset."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..core.config import RunConfig
from ..core.io import read_json, read_jsonl, write_json
from ..core.schema import Task
from .audit import audit_stats
from .dataset import reverify_dataset
from .determinism import dataset_manifest, regeneration_check
from .mutation import run_mutation_tests
from .shortcuts import audit as shortcut_audit
from .triage import triage


def _frac(pair) -> str:
    ok, n = pair
    return f"{ok}/{n} ({100 * ok / n:.1f}%)" if n else "n/a"


def build_validation(cfg: RunConfig, data_dir: str | Path, tasks: list[Task], results_dir: str | Path | None = None,
                     audit_dir: str | Path | None = None, regen: bool = True, build=None) -> dict:
    data_dir = Path(data_dir)
    stats = read_json(data_dir / "generation_stats.json") if (data_dir / "generation_stats.json").exists() else {}
    rej = read_jsonl(data_dir / "rejections.jsonl") if (data_dir / "rejections.jsonl").exists() else []
    v: dict = {"run": cfg.name, "n_tasks": len(tasks), "variants": dict(Counter(t.variant for t in tasks)),
               "per_pack": dict(Counter(t.pack for t in tasks if t.variant == "base")),
               "generation": {k: stats.get(k) for k in ("attempts", "accepted", "v2", "v3", "v5", "rejected_by_stage", "per_pack")},
               "rejections_total": len(rej), "rejections_by_stage": dict(Counter(r["stage"] for r in rej))}
    v["reverify"] = reverify_dataset(data_dir, tasks)
    v["shortcuts"] = shortcut_audit(tasks)
    v["mutation"] = run_mutation_tests(tasks, cfg.mutation_trials, cfg.seed)
    v["manifest"] = {k: dataset_manifest(data_dir)[k] for k in ("n_files", "combined_sha256")}
    if regen and build is not None:
        v["regeneration"] = regeneration_check(cfg, data_dir, build)
    if results_dir and (Path(results_dir) / "responses.jsonl").exists():
        v["triage"] = triage(Path(results_dir) / "responses.jsonl")
        mp = Path(results_dir).parent / "reports" / "metrics.json"
        if mp.exists():
            v["controls"] = read_json(mp).get("controls", {})
    if audit_dir and (Path(audit_dir) / "key.json").exists():
        key = read_json(Path(audit_dir) / "key.json")
        audits = {p.stem: read_json(p) for p in Path(audit_dir).glob("*.json") if p.stem not in ("items", "key")}
        if audits:
            v["human_audit"] = audit_stats(key, audits)
    out = data_dir / "reports"
    out.mkdir(exist_ok=True)
    write_json(out / "validation.json", v)
    (out / "validation_report.md").write_text(render_markdown(v), encoding="utf-8")
    return v


def render_markdown(v: dict) -> str:
    g, rv = v["generation"], v["reverify"]
    L = [f"# Validation report: `{v['run']}`", "",
         "Generated automatically by `vp verify`; every number below is computed from the dataset on disk.", "",
         "## Dataset", "", f"- Tasks: **{v['n_tasks']}** ({', '.join(f'{k}: {n}' for k, n in sorted(v['variants'].items()))})",
         f"- Base tasks per domain: {', '.join(f'{k}: {n}' for k, n in sorted(v['per_pack'].items()))}",
         f"- Manifest: {v['manifest']['n_files']} files, combined SHA-256 `{v['manifest']['combined_sha256'][:16]}...`", "",
         "## V1-V6: generation gate", "",
         f"- Candidates attempted per domain: {g.get('attempts')}", f"- Accepted base tasks per domain: {g.get('accepted')}",
         f"- **Total rejections logged: {v['rejections_total']}** (nothing is dropped silently; see `rejections.jsonl`)", "",
         "| Rejection stage | Count |", "|---|---:|"]
    L += [f"| {k} | {n} |" for k, n in sorted(v["rejections_by_stage"].items(), key=lambda kv: -kv[1])]
    L += ["", "### Solver / geometry / CV agreement during generation (kept + rejected-at-that-stage candidates)", "",
          f"- V3 second solver: {g.get('v3')}", f"- V2 render-geometry recompute: {g.get('v2')}", f"- V5 classical-CV cross-check: {g.get('v5')} (`inconclusive` = no CV check defined for that template)", "",
          "## Independent re-verification of the stored dataset", "",
          f"Every stored base/twin/abstain/honest task ({rv['n_checked']}) was re-rendered from its spec, re-solved by both solvers and by the geometry solver.", "",
          "| Check | Pass |", "|---|---:|"]
    names = {"image_reproduces": "Re-rendered image is pixel-identical to the stored PNG", "primary_matches_stored": "Primary solver matches stored answer",
             "second_solver_agrees": "Independent second solver agrees", "geometry_agrees": "Answer recomputed from drawn geometry agrees (V2)",
             "evidence_absent": "Abstention variants: evidence verifiably absent", "answer_underivable": "Abstention variants: answer not derivable from remaining geometry"}
    for k, lab in names.items():
        L.append(f"| {lab} | {_frac(rv['agreement'][k])} |")
    L += ["", f"- V5 classical CV cross-check on stored tasks: {rv['cv']}", f"- Re-verification failures: **{rv['n_failures']}**", ""]
    m = v["mutation"]
    L += ["## V9: grader mutation tests", "",
          f"- Tasks sampled: {m['n_tasks']}", f"- Right answers in many surface forms accepted: {_frac(m['right_forms'])}",
          f"- Wrong / over-confident / needlessly-abstaining mutants rejected: {_frac(m['wrong_forms_rejected'])}", f"- Failures: **{m['n_failures']}**", ""]
    s = v["shortcuts"]["overall"]
    L += ["## Shortcut audit", "",
          f"- Templates audited: {s['n_templates_audited']}; highest single-answer (majority) share in any template: {s['max_majority_share']}",
          f"- Largest question-text leakage lift over the majority baseline (leave-one-out naive Bayes): {s['max_text_lift_over_majority']} "
          "(small groups are noisy; see `validation.json` for every template)",
          f"- Abstention questions textually identical to their base question: {_frac(s['abstain_questions_identical_to_base'])}",
          f"- Share of unanswerable items: {s['unanswerable_share']}", "",
          "Templates with the largest text lift:", ""]
    top = sorted(((k, t) for k, t in v["shortcuts"]["templates"].items() if "text_lift_over_majority" in t), key=lambda kv: -kv[1]["text_lift_over_majority"])[:5]
    L += ["| Template | n | Majority share | Text-only accuracy | Lift |", "|---|---:|---:|---:|---:|"]
    L += [f"| {k} | {t['n']} | {t['majority_share']} | {t['text_nb_accuracy']} | {t['text_lift_over_majority']} |" for k, t in top]
    L += ["", "## V10: determinism", ""]
    if "regeneration" in v:
        r = v["regeneration"]
        L.append(f"- Regenerated the dataset from the same config in a temp directory: **{'IDENTICAL' if r['identical'] else 'DIFFERENT'}** "
                 f"({r['n_files_a']} vs {r['n_files_b']} files, {r['n_differing']} differing)")
    else:
        L.append("- Regeneration check not run in this invocation (`vp verify --regen` runs it).")
    if "controls" in v and v["controls"]:
        L += ["", "## V4: model controls (no-image / blank-image)", "", "| Model | with image | no image | blank image |", "|---|---:|---:|---:|"]
        for mdl, c in v["controls"].items():
            L.append(f"| {mdl} | {c.get('image', {}).get('acc', float('nan')):.3f} | {c.get('none', {}).get('acc', float('nan')):.3f} | {c.get('blank', {}).get('acc', float('nan')):.3f} |")
    if "triage" in v:
        t = v["triage"]
        L += ["", "## V8: model-disagreement triage", "", f"- Tasks considered: {t['n_tasks_considered']}; flagged for human review: **{t['n_flagged']}** (labels are never changed by model output)"]
    if "human_audit" in v:
        L += ["", "## V7: human audit", ""]
        for who, p in v["human_audit"]["per_auditor"].items():
            L.append(f"- {who}: reviewed {p['n_reviewed']}, agree on true labels {p['agree_rate_on_true_labels']}, flagged seeded wrong labels {p['disagree_rate_on_decoys']} ({p['n_decoys_reviewed']} decoys)")
        for k, kp in v["human_audit"]["pairwise_kappa"].items():
            L.append(f"- Cohen's kappa {k}: {kp['kappa']} (n={kp['n']})")
    else:
        L += ["", "## V7: human audit", "", "- No auditor files found. Seed with `python scripts/seed_human_audit.py`, run `tools/human_audit_app/server.py`, "
              "then re-run `vp verify`. **No human audit has been performed for this dataset yet.**"]
    return "\n".join(L) + "\n"
