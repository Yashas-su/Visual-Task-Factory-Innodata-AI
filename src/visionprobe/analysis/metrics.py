"""Metrics: cluster-bootstrap CIs, accuracy tables, twin/abstention/robustness/honest-pair metrics,
difficulty calibration (empirical + Rasch/IRT), perception-vs-reasoning decomposition and error taxonomy."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Iterable

import numpy as np
from scipy import stats

from ..core.io import iter_jsonl
from ..core.schema import UNANSWERABLE, Task
from ..eval.grading import grade


# ------------------------------------------------------------------ records
def build_records(tasks: Iterable[Task], responses_path, extra_tasks: Iterable[Task] = ()) -> list[dict]:
    """Join responses with tasks and re-grade with the current grader (errored calls are skipped)."""
    by_id = {t.id: t for t in tasks}
    for t in extra_tasks:
        by_id[t.id] = t
    out = []
    for r in iter_jsonl(responses_path):
        if r.get("error"):
            continue
        t = by_id.get(r["task_id"])
        if t is None:
            continue
        g = grade(t, r["response"])
        out.append({
            "model": r["model"], "task_id": t.id, "base_id": t.base_id if t.variant != "subq" else t.meta.get("parent", t.base_id),
            "pack": t.pack, "template": t.template, "variant": t.variant, "condition": r["condition"], "repeat": r["repeat"],
            "image_mode": r["image_mode"], "capability": t.primary, "difficulty_hint": t.difficulty_hint,
            "risk_weight": t.risk_weight, "correct": bool(g.lenient_correct), "strict": bool(g.strict_correct),
            "partial": g.partial, "outcome": g.outcome, "parsed": g.parsed_value, "truth": t.answer, "answer_type": t.answer_type,
            "format_type": t.meta.get("format_type", t.answer_type), "pair_id": t.pair_id,
            "perturbation": t.meta.get("perturbation"), "severity": t.meta.get("severity"),
            "distortion": t.meta.get("distortion", "none"), "response": r["response"], "cost_usd": r.get("cost_usd"),
            "latency_s": r.get("latency_s", 0.0), "input_tokens": r.get("input_tokens", 0), "output_tokens": r.get("output_tokens", 0),
            "pair_of": t.pair_id, "tolerance": t.tol, "image": t.image, "question": t.question,
        })
    return out


# ------------------------------------------------------------------ bootstrap
def cluster_bootstrap(records: list[dict], value: Callable[[dict], float], weight: Callable[[dict], float] | None = None,
                      B: int = 1000, seed: int = 0, cluster: str = "base_id") -> dict:
    """Weighted mean with a 95% percentile CI, resampling *clusters* (base task families) to respect dependence."""
    if not records:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    groups: dict[Any, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in records:
        w = weight(r) if weight else 1.0
        g = groups[r[cluster]]
        g[0] += w * value(r)
        g[1] += w
    arr = np.array(list(groups.values()))
    num, den = arr[:, 0], arr[:, 1]
    mean = float(num.sum() / den.sum())
    if len(arr) < 2 or B <= 0:
        return {"n": len(records), "mean": mean, "lo": mean, "hi": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    est = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return {"n": len(records), "mean": mean, "lo": float(np.percentile(est, 2.5)), "hi": float(np.percentile(est, 97.5))}


def acc_table(records: list[dict], by: tuple[str, ...], B: int = 1000, seed: int = 0) -> list[dict]:
    """Plain and risk-weighted accuracy (+ 95% CI) for each combination of ``by`` fields."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in by)].append(r)
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        rs = groups[key]
        plain = cluster_bootstrap(rs, lambda r: float(r["correct"]), None, B, seed)
        wtd = cluster_bootstrap(rs, lambda r: float(r["correct"]), lambda r: r["risk_weight"], 0, seed)
        strict = float(np.mean([r["strict"] for r in rs]))
        rows.append({**dict(zip(by, key)), "n": len(rs), "acc": plain["mean"], "lo": plain["lo"], "hi": plain["hi"],
                     "risk_weighted_acc": wtd["mean"], "strict_acc": strict,
                     "parse_fail_rate": float(np.mean([r["outcome"] == "parse_fail" for r in rs]))})
    return rows


ANSWERABLE_CORE = ("base", "twin")


def core(records: list[dict], condition: str | None = None) -> list[dict]:
    return [r for r in records if r["image_mode"] == "image" and r["variant"] in ANSWERABLE_CORE and r["repeat"] == 0
            and (condition is None or r["condition"] == condition)]


def risk_weighted_summary(records: list[dict], condition: str, B: int, seed: int) -> dict[str, dict]:
    out = {}
    for m in sorted({r["model"] for r in records}):
        rs = [r for r in core(records, condition) if r["model"] == m]
        if not rs:
            continue
        # risk-weighted: weight each domain's items by the domain risk weight, balanced across domains (macro over domains)
        plain = cluster_bootstrap(rs, lambda r: float(r["correct"]), None, B, seed)
        wtd = cluster_bootstrap(rs, lambda r: float(r["correct"]), lambda r: r["risk_weight"], B, seed)
        out[m] = {"plain": plain, "risk_weighted": wtd}
    return out


# ------------------------------------------------------------------ twins
def pair_metrics(records: list[dict], condition: str, B: int = 1000, seed: int = 0) -> dict[str, dict]:
    """Counterfactual twin metrics per model: pair accuracy (both right), stuck-answer rate, inconsistency."""
    out = {}
    for m in sorted({r["model"] for r in records}):
        rs = [r for r in records if r["model"] == m and r["condition"] == condition and r["image_mode"] == "image" and r["repeat"] == 0]
        base = {r["task_id"]: r for r in rs if r["variant"] == "base"}
        pairs = []
        for r in rs:
            if r["variant"] == "twin" and r["base_id"] in base:
                b = base[r["base_id"]]
                stuck = (b["parsed"] is not None and r["parsed"] is not None and _same(b["parsed"], r["parsed"]))
                pairs.append({"base_id": b["base_id"], "both": b["correct"] and r["correct"], "base_ok": b["correct"],
                              "twin_ok": r["correct"], "stuck": stuck, "pack": b["pack"], "risk_weight": b["risk_weight"]})
        if not pairs:
            continue
        both = cluster_bootstrap(pairs, lambda p: float(p["both"]), None, B, seed)
        stuck = cluster_bootstrap(pairs, lambda p: float(p["stuck"]), None, B, seed)
        # among pairs where the base is right, how often does the twin (different truth) also follow the flip
        base_right = [p for p in pairs if p["base_ok"]]
        out[m] = {"n_pairs": len(pairs), "pair_accuracy": both, "stuck_answer_rate": stuck,
                  "twin_given_base_right": (float(np.mean([p["twin_ok"] for p in base_right])) if base_right else None),
                  "base_acc": float(np.mean([p["base_ok"] for p in pairs])), "twin_acc": float(np.mean([p["twin_ok"] for p in pairs]))}
    return out


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return list(map(str, a)) == list(map(str, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


# ------------------------------------------------------------------ abstention
def abstention_metrics(records: list[dict], condition: str, B: int = 1000, seed: int = 0) -> dict[str, dict]:
    out = {}
    for m in sorted({r["model"] for r in records}):
        rs = [r for r in records if r["model"] == m and r["condition"] == condition and r["image_mode"] == "image" and r["repeat"] == 0]
        unans = [r for r in rs if r["variant"] == "abstain"]
        ans = [r for r in rs if r["variant"] in ("base", "twin")]
        if not unans:
            continue
        abst_u = [r for r in unans if r["outcome"] == "correct_abstain"]
        abst_a = [r for r in ans if r["outcome"] == "wrong_abstain"]
        tp, fp = len(abst_u), len(abst_a)
        recall = tp / len(unans)
        precision = tp / (tp + fp) if (tp + fp) else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and (precision + recall) else 0.0
        over = [r for r in unans if r["outcome"] == "overconfident"]
        out[m] = {"n_unanswerable": len(unans), "abstention_recall": recall, "abstention_precision": precision, "abstention_f1": f1,
                  "overconfidence_rate": len(over) / len(unans), "false_abstention_rate": (fp / len(ans)) if ans else None,
                  "parse_fail_rate": float(np.mean([r["outcome"] == "parse_fail" for r in unans])),
                  "recall_ci": cluster_bootstrap(unans, lambda r: float(r["outcome"] == "correct_abstain"), None, B, seed)}
    return out


# ------------------------------------------------------------------ robustness
def robustness_curves(records: list[dict], condition: str, B: int = 500, seed: int = 0) -> dict[str, dict]:
    """Per model and perturbation kind: accuracy at severity 0 (clean, same base tasks) and 1..3."""
    out: dict[str, dict] = {}
    for m in sorted({r["model"] for r in records}):
        rs = [r for r in records if r["model"] == m and r["condition"] == condition and r["image_mode"] == "image" and r["repeat"] == 0]
        pert = [r for r in rs if r["variant"] == "perturbed"]
        if not pert:
            continue
        base_ids = {r["base_id"] for r in pert}
        clean = [r for r in rs if r["variant"] == "base" and r["task_id"] in base_ids]
        entry: dict[str, Any] = {}
        c0 = cluster_bootstrap(clean, lambda r: float(r["correct"]), None, B, seed)
        for kind in sorted({r["perturbation"] for r in pert}):
            pts = [{"severity": 0, **c0}]
            for sev in (1, 2, 3):
                sub = [r for r in pert if r["perturbation"] == kind and r["severity"] == sev]
                if sub:
                    pts.append({"severity": sev, **cluster_bootstrap(sub, lambda r: float(r["correct"]), None, B, seed)})
            entry[kind] = pts
        out[m] = entry
    return out


# ------------------------------------------------------------------ honest vs distorted
def honest_vs_distorted(records: list[dict], condition: str, B: int = 1000, seed: int = 0) -> dict[str, dict]:
    out = {}
    for m in sorted({r["model"] for r in records}):
        rs = [r for r in records if r["model"] == m and r["condition"] == condition and r["image_mode"] == "image" and r["repeat"] == 0]
        dist = {r["task_id"]: r for r in rs if r["variant"] == "base" and r["distortion"] != "none"}
        pairs = [(dist[r["base_id"]], r) for r in rs if r["variant"] == "honest" and r["base_id"] in dist]
        if not pairs:
            continue
        b = sum(1 for d, h in pairs if h["correct"] and not d["correct"])   # honest right, distorted wrong
        c = sum(1 for d, h in pairs if d["correct"] and not h["correct"])   # distorted right, honest wrong
        p = stats.binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else 1.0   # exact McNemar
        acc_h = float(np.mean([h["correct"] for _, h in pairs]))
        acc_d = float(np.mean([d["correct"] for d, _ in pairs]))
        gaps = [{"base_id": d["base_id"], "gap": float(h["correct"]) - float(d["correct"])} for d, h in pairs]
        ci = cluster_bootstrap(gaps, lambda r: r["gap"], None, B, seed)
        by_dist: dict[str, list] = defaultdict(list)
        for d, h in pairs:
            by_dist[d["distortion"]].append(float(h["correct"]) - float(d["correct"]))
        out[m] = {"n_pairs": len(pairs), "acc_honest": acc_h, "acc_distorted": acc_d, "gap": acc_h - acc_d, "gap_ci": [ci["lo"], ci["hi"]],
                  "discordant_honest_only": b, "discordant_distorted_only": c, "mcnemar_exact_p": float(p),
                  "gap_by_distortion": {k: float(np.mean(v)) for k, v in by_dist.items()}}
    return out


# ------------------------------------------------------------------ difficulty calibration
def rasch(matrix: np.ndarray, iters: int = 600, lr: float = 2.0, reg: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """1PL IRT (Rasch) via regularised joint MLE gradient ascent. matrix[task, model] in {0,1}; returns (difficulty b, ability theta)."""
    n_t, n_m = matrix.shape
    b, th = np.zeros(n_t), np.zeros(n_m)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(th[None, :] - b[:, None], -30, 30)))
        r = matrix - p
        th += lr * (r.sum(0) / n_t - reg * th)
        b -= lr * (r.sum(1) / n_m + reg * b)
        th -= th.mean()
    return b, th


def calibrate_difficulty(records: list[dict], condition: str, models: list[str] | None = None) -> dict[str, dict]:
    """Empirical solve rate (and Rasch difficulty with >=3 models) per core task; tiers easy/medium/hard."""
    rs = [r for r in core(records, condition) if (models is None or r["model"] in models)]
    ms = sorted({r["model"] for r in rs})
    tids = sorted({r["task_id"] for r in rs})
    if not ms:
        return {}
    idx = {t: i for i, t in enumerate(tids)}
    mi = {m: i for i, m in enumerate(ms)}
    M = np.full((len(tids), len(ms)), np.nan)
    for r in rs:
        M[idx[r["task_id"]], mi[r["model"]]] = float(r["correct"])
    solve = np.nanmean(M, axis=1)
    out = {}
    b = None
    if len(ms) >= 3:
        full = np.where(np.isnan(M), 0.5, M)
        b, _ = rasch(full)
    for t in tids:
        s = float(solve[idx[t]])
        tier = "easy" if s >= 0.8 else ("hard" if s < 0.4 else "medium")
        out[t] = {"solve_rate": s, "tier": tier, "irt_difficulty": float(b[idx[t]]) if b is not None else None, "n_models": int((~np.isnan(M[idx[t]])).sum())}
    return out


# ------------------------------------------------------------------ decomposition and error taxonomy
def decomposition(records: list[dict], condition: str) -> dict[str, dict]:
    """Perception sub-question vs full task: classify each base-task failure as perception or reasoning."""
    out = {}
    for m in sorted({r["model"] for r in records}):
        full = {r["task_id"]: r for r in records if r["model"] == m and r["variant"] == "base" and r["condition"] == condition and r["image_mode"] == "image" and r["repeat"] == 0}
        sub: dict[str, list[bool]] = defaultdict(list)
        for r in records:
            if r["model"] == m and r["variant"] == "subq":
                sub[r["base_id"]].append(r["correct"])
        cells = defaultdict(int)
        by_pack: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for tid, r in full.items():
            if tid not in sub:
                continue
            perc = all(sub[tid])
            key = ("perception_ok" if perc else "perception_wrong") + "|" + ("full_ok" if r["correct"] else "full_wrong")
            cells[key] += 1
            by_pack[r["pack"]][key] += 1
        n = sum(cells.values())
        if not n:
            continue
        failures = cells["perception_wrong|full_wrong"] + cells["perception_ok|full_wrong"]
        out[m] = {"n": n, "cells": dict(cells), "by_pack": {k: dict(v) for k, v in by_pack.items()},
                  "reasoning_failure_share": (cells["perception_ok|full_wrong"] / failures) if failures else None,
                  "perception_failure_share": (cells["perception_wrong|full_wrong"] / failures) if failures else None}
    return out


def classify_error(r: dict) -> str:
    """Rule-based error category for an incorrect response."""
    if r["correct"]:
        return "correct"
    o = r["outcome"]
    if o in ("parse_fail", "overconfident", "wrong_abstain"):
        return {"parse_fail": "parse_failure", "overconfident": "overconfident_on_missing_evidence", "wrong_abstain": "unnecessary_abstention"}[o]
    p, t = r["parsed"], r["truth"]
    if isinstance(t, bool) or r["format_type"] == "boolean":
        return "boolean_flip"
    try:
        p, t = float(p), float(t)
    except (TypeError, ValueError):
        return "wrong_label"
    if abs(p - t) <= 1.0 + 1e-9 and r["format_type"] == "integer":
        return "off_by_one"
    if t != 0 and p != 0:
        ratio = abs(p / t)
        for f in (10, 100, 1000):
            if abs(ratio - f) / f < 0.05 or abs(ratio - 1 / f) * f < 0.05:
                return "scale_error"
        if abs(p - t) / abs(t) <= 0.10:
            return "near_miss_within_10pct"
    return "other_numeric_error"


def error_taxonomy(records: list[dict], condition: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for m in sorted({r["model"] for r in records}):
        cnt: dict[str, int] = defaultdict(int)
        rs = [r for r in records if r["model"] == m and r["condition"] == condition and r["image_mode"] == "image" and r["repeat"] == 0
              and r["variant"] in ("base", "twin", "abstain", "honest", "perturbed")]
        for r in rs:
            c = classify_error(r)
            if c != "correct":
                cnt[c] += 1
        out[m] = {"n_wrong": int(sum(cnt.values())), "n": len(rs), "categories": dict(sorted(cnt.items(), key=lambda kv: -kv[1]))}
    return out


# ------------------------------------------------------------------ controls and consistency
def control_metrics(records: list[dict], B: int = 500, seed: int = 0) -> dict[str, dict]:
    """V4: no-image / blank-image accuracy on answerable base tasks vs with-image accuracy."""
    out = {}
    for m in sorted({r["model"] for r in records}):
        res = {}
        for mode in ("image", "none", "blank"):
            rs = [r for r in records if r["model"] == m and r["variant"] == "base" and r["condition"] == "direct" and r["image_mode"] == mode and r["repeat"] == 0]
            if rs:
                res[mode] = {"n": len(rs), "acc": float(np.mean([r["correct"] for r in rs])),
                             "abstain_rate": float(np.mean([r["outcome"] == "wrong_abstain" for r in rs]))}
        if "none" in res or "blank" in res:
            out[m] = res
    return out


def repeat_consistency(records: list[dict], condition: str) -> dict[str, dict]:
    out = {}
    for m in sorted({r["model"] for r in records}):
        g: dict[str, list] = defaultdict(list)
        for r in records:
            if r["model"] == m and r["condition"] == condition and r["image_mode"] == "image" and r["variant"] == "base":
                g[r["task_id"]].append(r)
        multi = {k: v for k, v in g.items() if len(v) >= 3}
        if not multi:
            continue
        agree = [len({str(x["parsed"]) for x in v}) == 1 for v in multi.values()]
        accs = [float(np.mean([x["correct"] for x in v])) for v in multi.values()]
        out[m] = {"n_tasks": len(multi), "k": int(np.median([len(v) for v in multi.values()])), "identical_answer_rate": float(np.mean(agree)),
                  "mean_acc": float(np.mean(accs)), "unstable_tasks": int(sum(1 for a in accs if 0 < a < 1))}
    return out


def condition_delta(records: list[dict], B: int = 500, seed: int = 0) -> dict[str, dict]:
    out = {}
    for m in sorted({r["model"] for r in records}):
        res = {}
        for c in ("direct", "reasoning"):
            rs = [r for r in core(records, c) if r["model"] == m]
            if rs:
                res[c] = cluster_bootstrap(rs, lambda r: float(r["correct"]), None, B, seed)
        if len(res) == 2:
            res["delta"] = res["reasoning"]["mean"] - res["direct"]["mean"]
        out[m] = res
    return out


def cost_summary(records: list[dict]) -> dict[str, dict]:
    out = {}
    for m in sorted({r["model"] for r in records}):
        rs = [r for r in records if r["model"] == m]
        costs = [r["cost_usd"] for r in rs if r["cost_usd"] is not None]
        out[m] = {"requests": len(rs), "input_tokens": int(sum(r["input_tokens"] for r in rs)), "output_tokens": int(sum(r["output_tokens"] for r in rs)),
                  "usd": float(sum(costs)) if costs else None, "mean_latency_s": float(np.mean([r["latency_s"] for r in rs]))}
    return out
