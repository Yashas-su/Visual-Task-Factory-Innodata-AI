"""Matplotlib renderer for the charts pack (pure function of the spec; records drawn geometry)."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator
from PIL import Image

from ...core.pack import Rendered, text_record
from .data import PALETTE, axis_ticks, fmt_num

W, H, DPI = 880, 560, 100
GRID_COLOR = "#d0d0d0"
LAYOUT = {"left": 0.10, "right": 0.96, "right_dual": 0.90, "top": 0.80, "bottom": 0.14, "bottom_legend": 0.30}


def series_color(spec: dict, i: int) -> str:
    off = spec.get("style", {}).get("color_offset", 0)
    return PALETTE[(i + off) % len(PALETTE)]


def shown_categories(spec: dict) -> list[str]:
    cats = spec["categories"]
    sr = spec.get("shown_range")
    return cats[sr[0]:sr[1]] if sr else list(cats)


def shown_values(spec: dict, s: dict) -> list[float]:
    sr = spec.get("shown_range")
    return s["values"][sr[0]:sr[1]] if sr else list(s["values"])


def _ylabel(spec: dict, s: dict | None = None) -> str:
    if len(spec["series"]) == 1 and s is not None:
        return f"{s['name']} ({spec['unit']})"
    return f"Value ({spec['unit']})"


def render_chart(spec: dict, seed: int) -> Rendered:
    fig = Figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    hide = set(spec.get("hide", []))
    ct = spec["chart_type"]
    cats = shown_categories(spec)
    n = len(cats)
    series = spec["series"]
    multi = len(series) > 1
    dual = ct == "dual_axis"
    show_legend = (multi or ct == "pie") and "legend" not in hide
    lay = LAYOUT
    if ct == "pie":
        fig.subplots_adjust(left=0.04, right=0.66, top=0.82, bottom=0.08)
    else:
        fig.subplots_adjust(left=lay["left"], right=lay["right_dual"] if dual else lay["right"], top=lay["top"],
                            bottom=lay["bottom_legend"] if multi else lay["bottom"])
    fig.text(0.04, 0.945, spec["title"], fontsize=14, fontweight="bold", ha="left", va="center")
    fig.text(0.04, 0.895, spec["subtitle"], fontsize=10, color="#555555", ha="left", va="center")
    ax = fig.add_subplot(111)
    ax2 = None
    handles: list = []
    labels: list[str] = []
    bars: list = []
    lines: list = []
    wedges_rec: list = []
    x = np.arange(n)

    if ct == "pie":
        vals = series[0]["values"]  # pie: one series, one value per category (slice)
        wedges, _ = ax.pie(vals, colors=[series_color(spec, i) for i in range(len(cats))], startangle=90,
                           counterclock=False, wedgeprops={"edgecolor": "white", "linewidth": 1.0})
        ax.set_aspect("equal")
        for i, w in enumerate(wedges):
            d = abs(w.theta2 - w.theta1)
            wedges_rec.append({"color": to_hex(w.get_facecolor()), "frac": round(min(d, 360.0) / 360.0, 6)})
            handles.append(Patch(facecolor=series_color(spec, i), edgecolor="none"))
            labels.append(cats[i])
    else:
        axis = spec["axis"]
        ticks = axis_ticks(axis)
        if axis["log"]:
            ax.set_yscale("log")
            ax.yaxis.set_minor_locator(NullLocator())
        lo, hi = axis["ymin"], axis["ymax"]
        ax.set_ylim(hi, lo) if axis.get("inverted") else ax.set_ylim(lo, hi)
        ax.set_yticks(ticks)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_xticks(x)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(axis="both", length=0)
        ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.72)
        ax.set_axisbelow(True)
        for gl in ax.yaxis.get_gridlines():
            gl.set_clip_on(False)  # draw the grid line that sits exactly on the axes edge in full
        right_series = [s for s in series if s.get("axis") == "right"]
        if dual and right_series:
            ax2 = ax.twinx()
            a2 = spec["ax2"]
            ax2.set_ylim(a2["ymin"], a2["ymax"])
            ax2.set_yticks(axis_ticks(a2))
            for sp in ax2.spines.values():
                sp.set_visible(False)
            ax2.tick_params(axis="both", length=0)
        if ct in ("bar", "grouped", "stacked"):
            k = len(series)
            bottoms = np.zeros(n)
            width = 0.6 if ct in ("bar", "stacked") else 0.8 / k
            for si, s in enumerate(series):
                vals = np.array(shown_values(spec, s), dtype=float)
                col = series_color(spec, si)
                if ct == "grouped":
                    xs = x - 0.4 + width * (si + 0.5)
                else:
                    xs = x
                if ct == "stacked":
                    cont = ax.bar(xs, vals, width=width, bottom=bottoms.copy(), color=col, edgecolor="none", zorder=3)
                    bottoms = bottoms + vals
                elif axis["log"]:
                    cont = ax.bar(xs, vals - lo, width=width, bottom=lo, color=col, edgecolor="none", zorder=3)
                else:
                    cont = ax.bar(xs, vals, width=width, color=col, edgecolor="none", zorder=3)
                bars.append((col, cont))
                handles.append(Patch(facecolor=col, edgecolor="none"))
                labels.append(s["name"])
        else:  # line or dual_axis (lines)
            for si, s in enumerate(series):
                col = series_color(spec, si)
                target = ax2 if (ax2 is not None and s.get("axis") == "right") else ax
                (ln,) = target.plot(x, shown_values(spec, s), color=col, marker="o", markersize=8, linewidth=2.5, zorder=3)
                lines.append((col, "right" if target is ax2 else "left", ln))
                handles.append(Line2D([0], [0], color=col, marker="o", linewidth=2.5, markersize=8))
                labels.append(s["name"])
        ax.set_xticklabels(cats, fontsize=10)
        if "xticks" in hide:
            ax.set_xticklabels([])
        ax.set_xlabel(spec.get("dim", ""), fontsize=10.5)
        yl = _ylabel(spec, series[0]) if not dual else f"{series[0]['name']} ({spec['unit']})"
        if axis["log"] and axis.get("labeled_log"):
            yl += ", log scale"
        ax.set_ylabel(yl, fontsize=10.5, color=series_color(spec, 0) if dual else "black")
        ax.set_yticklabels([fmt_num(t) for t in ticks], fontsize=10, color=series_color(spec, 0) if dual else "black")
        if "yaxis_ticks" in hide:
            ax.set_yticklabels([])
        if ax2 is not None:
            ridx = next(i for i, s in enumerate(series) if s.get("axis") == "right")
            ax2.set_ylabel(f"{series[ridx]['name']} ({spec['unit']})", fontsize=10.5, color=series_color(spec, ridx))
            ax2.set_yticklabels([fmt_num(t) for t in axis_ticks(spec["ax2"])], fontsize=10, color=series_color(spec, ridx))
            if "ax2_ticks" in hide:
                ax2.set_yticklabels([])

    occluders: list = []
    for key in sorted(hide):
        if key.startswith("occlude:") and ct != "pie":
            cat = key.split(":", 1)[1]
            if cat in cats:
                i = cats.index(cat)
                rect = Rectangle((i - 0.5, 0), 1.0, 1.0, transform=ax.get_xaxis_transform(), facecolor="#4a4a4a",
                                 edgecolor="none", zorder=10)
                ax.add_patch(rect)
                occluders.append((cat, rect))

    leg = None
    if show_legend:
        if ct == "pie":
            leg = fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.97, 0.47), frameon=False, fontsize=11)
        else:
            leg = fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10.5,
                             bbox_to_anchor=(0.5, 0.012))

    canvas.draw()
    r = canvas.get_renderer()

    def bb(artist) -> list[float]:
        e = artist.get_window_extent(r)
        return [float(e.x0), float(H - e.y1), float(e.x1), float(H - e.y0)]

    texts: list[dict] = []

    def rec(a, role: str, **meta) -> None:
        t = a.get_text()
        if t and t.strip() and a.get_visible():
            texts.append(text_record(t, tuple(bb(a)), a.get_fontsize() * DPI / 72.0, role, **meta))

    for t in fig.texts:
        rec(t, "title" if t.get_fontweight() == "bold" else "subtitle")
    geom: dict = {"canvas": [W, H], "chart_type": ct, "texts": texts, "bars": [], "lines": [], "wedges": wedges_rec,
                  "legend": [], "yticks": [], "yticks2": [], "xticks": [], "ylabel": "", "occluders": [],
                  "yscale": "linear"}
    if ct != "pie":
        for lab in ax.get_yticklabels():
            rec(lab, "ytick")
        for lab in ax.get_xticklabels():
            rec(lab, "xtick")
        rec(ax.xaxis.label, "xlabel")
        rec(ax.yaxis.label, "ylabel")
        geom["ylabel"] = ax.get_ylabel()
        geom["yscale"] = ax.get_yscale()
        geom["axes_bbox"] = bb(ax)
        for tv, lab in zip(ax.get_yticks(), ax.get_yticklabels()):
            if lab.get_text():
                geom["yticks"].append({"value": float(tv), "text": lab.get_text(), "y": float(H - ax.transData.transform((0, tv))[1])})
        for xv, lab in zip(ax.get_xticks(), ax.get_xticklabels()):
            if lab.get_text():
                geom["xticks"].append({"text": lab.get_text(), "x": float(ax.transData.transform((xv, 0))[0])})
        if ax2 is not None:
            for lab in ax2.get_yticklabels():
                rec(lab, "ytick2")
            rec(ax2.yaxis.label, "ylabel2")
            for tv, lab in zip(ax2.get_yticks(), ax2.get_yticklabels()):
                if lab.get_text():
                    geom["yticks2"].append({"value": float(tv), "text": lab.get_text(), "y": float(H - ax2.transData.transform((0, tv))[1])})
        for col, cont in bars:
            for rect in cont:
                geom["bars"].append({"color": to_hex(rect.get_facecolor()), "bbox": bb(rect)})
        for col, which, ln in lines:
            tgt = ax2 if which == "right" else ax
            pts = tgt.transData.transform(np.asarray(ln.get_xydata()))
            geom["lines"].append({"color": to_hex(ln.get_color()), "axis": which,
                                  "points": [[float(p[0]), float(H - p[1])] for p in pts]})
        for cat, rect in occluders:
            geom["occluders"].append({"cat": cat, "bbox": bb(rect)})
    if leg is not None:
        for t, h in zip(leg.get_texts(), leg.legend_handles):
            rec(t, "legend")
            col = h.get_facecolor() if isinstance(h, Patch) else h.get_color()
            geom["legend"].append({"name": t.get_text(), "color": to_hex(col)})

    buf = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    return Rendered(Image.fromarray(buf, "RGB"), geom)
