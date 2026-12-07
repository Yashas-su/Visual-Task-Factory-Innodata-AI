"""Auto-generated Findings: every sentence is computed from the metrics (no hand-written conclusions)."""
from __future__ import annotations


def pct(x: float | None, nd: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def make_findings(m: dict) -> list[str]:
    out: list[str] = []
    cond = m["headline_condition"]
    by_dom = m["tables"]["by_pack"]
    for model, d in m["headline"].items():
        rows = [r for r in by_dom if r["model"] == model]
        if rows:
            best, worst = max(rows, key=lambda r: r["acc"]), min(rows, key=lambda r: r["acc"])
            out.append(f"**{model}**: plain accuracy {pct(d['plain']['mean'])} (95% CI {pct(d['plain']['lo'])} to {pct(d['plain']['hi'])}), "
                       f"risk-weighted {pct(d['risk_weighted']['mean'])}. Strongest domain {best['pack']} ({pct(best['acc'])}), "
                       f"weakest {worst['pack']} ({pct(worst['acc'])}).")
    for model, a in m["abstention"].items():
        out.append(f"**{model}** abstains on {pct(a['abstention_recall'])} of items whose evidence was removed "
                   f"(over-confident answers on {pct(a['overconfidence_rate'])}); it also abstains on {pct(a['false_abstention_rate'])} of answerable items.")
    for model, p in m["pairs"].items():
        out.append(f"**{model}** answers both members of a counterfactual twin correctly in {pct(p['pair_accuracy']['mean'])} of {p['n_pairs']} pairs; "
                   f"it gives the same answer to both (stuck) in {pct(p['stuck_answer_rate']['mean'])}.")
    for model, curves in m["robustness"].items():
        worst = None
        for kind, pts in curves.items():
            p0 = next((p for p in pts if p["severity"] == 0), None)
            p3 = next((p for p in pts if p["severity"] == 3), None)
            if p0 and p3 and p0["mean"] is not None and p3["mean"] is not None:
                drop = p0["mean"] - p3["mean"]
                if worst is None or drop > worst[1]:
                    worst = (kind, drop, p0["mean"], p3["mean"])
        if worst:
            out.append(f"**{model}**: the most damaging perturbation at severity 3 is {worst[0]} "
                       f"({pct(worst[2])} clean to {pct(worst[3])}, a drop of {100 * worst[1]:.0f} points).")
    for model, h in m["honest"].items():
        out.append(f"**{model}** on the same chart data: {pct(h['acc_honest'])} when drawn honestly vs {pct(h['acc_distorted'])} when distorted "
                   f"(gap {100 * h['gap']:.0f} points, {h['n_pairs']} pairs, exact McNemar p={h['mcnemar_exact_p']:.3f}).")
    for model, c in m["condition_delta"].items():
        if "delta" in c:
            out.append(f"**{model}**: brief reasoning changes accuracy by {100 * c['delta']:+.0f} points relative to direct answering.")
    for model, d in m["decomposition"].items():
        if d.get("reasoning_failure_share") is not None:
            out.append(f"**{model}**: of its failures on base tasks, {pct(d['perception_failure_share'])} involve a wrong atomic reading "
                       f"and {pct(d['reasoning_failure_share'])} occur although the atomic reading was right.")
    for model, c in m["controls"].items():
        parts = [f"{k}-image accuracy {pct(v['acc'])}" for k, v in c.items() if k != "image"]
        if parts and "image" in c:
            out.append(f"**{model}** controls: with image {pct(c['image']['acc'])}; " + ", ".join(parts) + " (should sit near the answer prior).")
    if not out:
        out.append("No findings could be computed from this run.")
    return out
