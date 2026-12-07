"""Matplotlib plots (Agg) returned as base64 PNG strings for the single-file HTML report."""
from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#555555"]


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def grouped_bars(rows: list[dict], group_key: str, title: str, ylabel: str = "Accuracy") -> str | None:
    """rows: {model, <group_key>, acc, lo, hi}."""
    if not rows:
        return None
    models = sorted({r["model"] for r in rows})
    groups = sorted({str(r[group_key]) for r in rows})
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(groups) + 2), 3.6))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        vals, err = [], [[], []]
        for g in groups:
            r = next((x for x in rows if x["model"] == m and str(x[group_key]) == g), None)
            v = r["acc"] if r else np.nan
            vals.append(v)
            err[0].append(0 if r is None or r["lo"] is None else max(0, v - r["lo"]))
            err[1].append(0 if r is None or r["hi"] is None else max(0, r["hi"] - v))
        ax.bar(np.arange(len(groups)) + i * w, vals, w, yerr=err, capsize=2, label=m, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(np.arange(len(groups)) + w * (len(models) - 1) / 2)
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False, ncol=min(4, len(models)))
    _style(ax)
    return _b64(fig)


def heatmap(matrix: dict[str, dict[str, float]], title: str) -> str | None:
    """matrix[row][col] -> accuracy."""
    if not matrix:
        return None
    rows = sorted(matrix)
    cols = sorted({c for r in matrix.values() for c in r})
    a = np.array([[matrix[r].get(c, np.nan) for c in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(max(5, 1.0 * len(cols) + 2), 0.5 * len(rows) + 1.8))
    im = ax.imshow(a, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=25, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(a[i, j]):
                ax.text(j, i, f"{a[i, j]:.2f}", ha="center", va="center", color="white" if a[i, j] < 0.6 else "black", fontsize=8)
    ax.set_title(title, loc="left", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03)
    return _b64(fig)


def robustness_plot(curves: dict[str, dict]) -> str | None:
    if not curves:
        return None
    kinds = sorted({k for m in curves.values() for k in m})
    ncol = min(4, len(kinds))
    nrow = int(np.ceil(len(kinds) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.7 * nrow), sharey=True, squeeze=False)
    for ax, kind in zip(axes.flat, kinds):
        for i, (m, d) in enumerate(sorted(curves.items())):
            pts = d.get(kind)
            if not pts:
                continue
            x = [p["severity"] for p in pts]
            y = [p["mean"] for p in pts]
            lo = [p["lo"] for p in pts]
            hi = [p["hi"] for p in pts]
            ax.plot(x, y, marker="o", color=PALETTE[i % len(PALETTE)], label=m, lw=1.6)
            ax.fill_between(x, lo, hi, color=PALETTE[i % len(PALETTE)], alpha=0.15)
        ax.set_title(kind, fontsize=10)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_ylim(0, 1.02)
        _style(ax)
    for ax in list(axes.flat)[len(kinds):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.supxlabel("Severity (0 = clean)", fontsize=9)
    fig.supylabel("Accuracy", fontsize=9)
    return _b64(fig)


def abstention_plot(metrics: dict[str, dict]) -> str | None:
    if not metrics:
        return None
    models = sorted(metrics)
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(models) + 2), 3.4))
    x = np.arange(len(models))
    for j, (key, lab) in enumerate([("abstention_recall", "Abstains when evidence missing"), ("false_abstention_rate", "Abstains when answerable"),
                                    ("overconfidence_rate", "Over-confident answer")]):
        ax.bar(x + (j - 1) * 0.27, [metrics[m][key] or 0 for m in models], 0.27, label=lab, color=PALETTE[j])
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_title("Epistemic behaviour", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    return _b64(fig)


def honest_plot(h: dict[str, dict]) -> str | None:
    if not h:
        return None
    models = sorted(h)
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(models) + 2), 3.4))
    x = np.arange(len(models))
    ax.bar(x - 0.2, [h[m]["acc_honest"] for m in models], 0.4, label="Honest chart", color=PALETTE[2])
    ax.bar(x + 0.2, [h[m]["acc_distorted"] for m in models], 0.4, label="Distorted chart", color=PALETTE[3])
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_title("Same data, honest vs distorted presentation", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    return _b64(fig)


def difficulty_plot(calib: dict[str, dict]) -> str | None:
    if not calib:
        return None
    s = [v["solve_rate"] for v in calib.values()]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.hist(s, bins=np.linspace(0, 1, 11), color=PALETTE[0], edgecolor="white")
    ax.axvline(0.4, color="#555", ls="--", lw=1)
    ax.axvline(0.8, color="#555", ls="--", lw=1)
    ax.set_xlabel("Empirical solve rate across calibration models")
    ax.set_ylabel("Tasks")
    ax.set_title("Evidence-based difficulty tiers (hard < 0.4 <= medium < 0.8 <= easy)", loc="left", fontsize=10)
    _style(ax)
    return _b64(fig)


def decomposition_plot(d: dict[str, dict]) -> str | None:
    if not d:
        return None
    models = sorted(d)
    keys = [("perception_ok|full_ok", "Both right", PALETTE[2]), ("perception_wrong|full_ok", "Right despite misreading", PALETTE[5]),
            ("perception_ok|full_wrong", "Read right, reasoned wrong", PALETTE[1]), ("perception_wrong|full_wrong", "Misread (perception)", PALETTE[3])]
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(models) + 2), 3.4))
    bottom = np.zeros(len(models))
    for k, lab, col in keys:
        v = np.array([d[m]["cells"].get(k, 0) / d[m]["n"] for m in models])
        ax.bar(models, v, bottom=bottom, label=lab, color=col)
        bottom += v
    ax.set_ylim(0, 1.02)
    ax.set_title("Perception vs reasoning (atomic sub-question + full task)", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _style(ax)
    return _b64(fig)
