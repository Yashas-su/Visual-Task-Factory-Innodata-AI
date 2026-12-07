"""Single-file HTML report with embedded plots, an interactive explorer, a failure gallery and Findings."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

from . import plots
from .findings import make_findings, pct

CSS = """
:root{--bg:#fff;--fg:#1d2125;--mut:#5b6670;--line:#d9dee3;--acc:#0072B2;--card:#f6f8fa}
@media (prefers-color-scheme:dark){:root{--bg:#14181c;--fg:#e6e9ec;--mut:#9aa5af;--line:#2d343b;--acc:#56B4E9;--card:#1b2127}}
body{font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg);margin:0}
main{max-width:1080px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:26px;margin:0 0 4px}h2{margin:36px 0 8px;font-size:20px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{margin:18px 0 6px;font-size:16px}.mut{color:var(--mut)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left}
th{background:var(--card);position:sticky;top:0}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
img.plot{max-width:100%;height:auto;margin:6px 0;background:#fff;border-radius:6px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin:10px 0}
.banner{background:#fff4d6;color:#5a4300;border:1px solid #e6c36a;border-radius:8px;padding:8px 12px;margin:10px 0}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.gal .card img{width:100%;border-radius:4px;background:#fff}
input,select{font:inherit;padding:3px 6px;margin:2px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px}
.ok{color:#009E73}.bad{color:#D55E00}code{background:var(--card);padding:1px 4px;border-radius:3px}
.scroll{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:6px}
"""


def _img(b64: str | None, alt: str) -> str:
    return f'<img class="plot" alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">' if b64 else '<p class="mut">(no data for this plot)</p>'


def _table(rows: list[dict], cols: list[tuple[str, str]], numeric: set[str] = frozenset()) -> str:
    if not rows:
        return '<p class="mut">(no data)</p>'
    head = "".join(f'<th class="{"n" if k in numeric else ""}">{html.escape(lab)}</th>' for k, lab in cols)
    body = ""
    for r in rows:
        tds = ""
        for k, _ in cols:
            v = r.get(k)
            if isinstance(v, float):
                v = pct(v, 1) if k in numeric else f"{v:.3f}"
            tds += f'<td class="{"n" if k in numeric else ""}">{html.escape("" if v is None else str(v))}</td>'
        body += f"<tr>{tds}</tr>"
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _thumb(path: Path, w: int = 360) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((w, w * 2))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()


def failure_gallery(data_dir: Path, records: list[dict], calib: dict, n: int = 12) -> list[dict]:
    wrong: dict[str, list[dict]] = {}
    for r in records:
        if r["image_mode"] == "image" and r["variant"] in ("base", "twin", "abstain", "honest") and not r["correct"] and r["condition"] == "direct":
            wrong.setdefault(r["task_id"], []).append(r)
    ranked = sorted(wrong, key=lambda t: (-len(wrong[t]), calib.get(t, {}).get("solve_rate", 1.0), t))[:n]
    out = []
    for t in ranked:
        rs = wrong[t]
        out.append({"task_id": t, "question": rs[0]["question"], "truth": rs[0]["truth"], "image": rs[0]["image"],
                    "answers": {r["model"]: (r["parsed"] if r["parsed"] is not None else "(unparsed)") for r in rs}, "n_wrong": len(rs)})
    return out


def build_report(m: dict, data_dir: str | Path, records: list[dict], calib: dict, out_path: str | Path, title: str,
                 mock_models: list[str]) -> Path:
    data_dir = Path(data_dir)
    cond = m["headline_condition"]
    parts: list[str] = []
    add = parts.append
    add(f"<h1>{html.escape(title)}</h1>")
    add(f'<p class="mut">Run <code>{html.escape(m["run_name"])}</code> &middot; {m["n_tasks"]} tasks &middot; {m["n_responses"]} graded responses &middot; '
        f'models: {html.escape(", ".join(m["models"]))} &middot; headline condition: <code>{cond}</code></p>')
    if mock_models:
        add('<div class="banner"><b>Synthetic mock models.</b> '
            + html.escape(", ".join(mock_models))
            + " are deterministic offline stand-ins used to exercise the pipeline. Their scores are <b>not</b> measurements of any real model.</div>")
    # headline
    add("<h2>Headline</h2>")
    rows = []
    for model, d in m["headline"].items():
        a = m["abstention"].get(model, {})
        p = m["pairs"].get(model, {})
        h = m["honest"].get(model, {})
        rows.append({"model": model, "plain": d["plain"]["mean"], "ci": f"{pct(d['plain']['lo'])} to {pct(d['plain']['hi'])}",
                     "weighted": d["risk_weighted"]["mean"], "recall": a.get("abstention_recall"), "overconf": a.get("overconfidence_rate"),
                     "pair": (p.get("pair_accuracy") or {}).get("mean"), "stuck": (p.get("stuck_answer_rate") or {}).get("mean"),
                     "gap": h.get("gap")})
    add(_table(rows, [("model", "Model"), ("plain", "Accuracy"), ("ci", "95% CI"), ("weighted", "Risk-weighted"), ("recall", "Abstains when missing"),
                      ("overconf", "Over-confident"), ("pair", "Twin pair acc."), ("stuck", "Stuck answers"), ("gap", "Honest minus distorted")],
               {"plain", "weighted", "recall", "overconf", "pair", "stuck", "gap"}))
    add("<h2>Findings</h2><div class='card'><ul>" + "".join(f"<li>{_md(f)}</li>" for f in m["findings"]) + "</ul></div>")
    add("<h2>What this means for deployment</h2><div class='card'><p class='mut'>[Placeholder for the authors: translate the findings above into "
        "deployment guidance for each domain (which failure modes need a human in the loop, which input-quality floors to enforce, "
        "and what abstention behaviour to require). This section is intentionally left for human judgement and is not auto-generated.]</p></div>")
    # accuracy
    add("<h2>Accuracy by domain, capability and difficulty</h2>")
    add(_img(plots.grouped_bars(m["tables"]["by_pack"], "pack", "Accuracy by domain (95% cluster-bootstrap CI)"), "accuracy by domain"))
    add(_img(plots.grouped_bars(m["tables"]["by_capability"], "capability", "Accuracy by capability"), "accuracy by capability"))
    add(_img(plots.heatmap(m["heatmap_pack_capability"], "Accuracy by model/domain"), "heatmap"))
    cols = [("n", "n"), ("acc", "Acc"), ("lo", "CI lo"), ("hi", "CI hi"), ("risk_weighted_acc", "Risk-wtd"), ("strict_acc", "Strict"), ("parse_fail_rate", "Parse fail")]
    num = {"acc", "lo", "hi", "risk_weighted_acc", "strict_acc", "parse_fail_rate"}
    for key, lab in (("by_pack", "Domain"), ("by_capability", "Capability"), ("by_tier", "Empirical difficulty tier"), ("by_condition", "Condition")):
        add(f"<h3>By {lab.lower()}</h3>")
        k = key[3:] if key != "by_condition" else "condition"
        k = {"pack": "pack", "capability": "capability", "tier": "tier", "condition": "condition"}[k]
        add(_table(m["tables"][key], [("model", "Model"), (k, lab)] + cols, num))
    # twins, abstention
    add("<h2>Counterfactual twins</h2><p class='mut'>Each twin differs from its base task by one minimal edit that flips the verified answer. "
        "Stuck = the model gave the same answer to both.</p>")
    add(_table([{"model": k, "pairs": v["n_pairs"], "pair": v["pair_accuracy"]["mean"], "stuck": v["stuck_answer_rate"]["mean"], "b": v["base_acc"], "t": v["twin_acc"],
                 "cond": v["twin_given_base_right"]} for k, v in m["pairs"].items()],
               [("model", "Model"), ("pairs", "Pairs"), ("pair", "Both right"), ("stuck", "Stuck"), ("b", "Base acc"), ("t", "Twin acc"), ("cond", "Twin right | base right")],
               {"pair", "stuck", "b", "t", "cond"}))
    add("<h2>Abstention and over-confidence</h2>")
    add(_img(plots.abstention_plot(m["abstention"]), "abstention"))
    add(_table([{"model": k, **{kk: vv for kk, vv in v.items() if kk != "recall_ci"}} for k, v in m["abstention"].items()],
               [("model", "Model"), ("n_unanswerable", "n"), ("abstention_recall", "Recall"), ("abstention_precision", "Precision"), ("abstention_f1", "F1"),
                ("overconfidence_rate", "Over-confidence"), ("false_abstention_rate", "False abstention"), ("parse_fail_rate", "Parse fail")],
               {"abstention_recall", "abstention_precision", "abstention_f1", "overconfidence_rate", "false_abstention_rate", "parse_fail_rate"}))
    add("<h2>Image-quality robustness</h2>")
    add(_img(plots.robustness_plot(m["robustness"]), "robustness curves"))
    add("<h2>Honest vs distorted charts</h2>")
    add(_img(plots.honest_plot(m["honest"]), "honest vs distorted"))
    add(_table([{"model": k, "n": v["n_pairs"], "h": v["acc_honest"], "d": v["acc_distorted"], "gap": v["gap"], "ci": f"{pct(v['gap_ci'][0])} to {pct(v['gap_ci'][1])}",
                 "b": v["discordant_honest_only"], "c": v["discordant_distorted_only"], "p": v["mcnemar_exact_p"]} for k, v in m["honest"].items()],
               [("model", "Model"), ("n", "Pairs"), ("h", "Honest"), ("d", "Distorted"), ("gap", "Gap"), ("ci", "Gap 95% CI"), ("b", "Honest-only right"),
                ("c", "Distorted-only right"), ("p", "McNemar exact p")], {"h", "d", "gap"}))
    add("<h2>Difficulty calibration</h2><p class='mut'>Tiers come from empirical solve rates across the calibration models "
        "(with a Rasch/IRT difficulty when at least three models are available), not from the generator's own guess.</p>")
    add(_img(plots.difficulty_plot(calib), "difficulty"))
    add("<h2>Perception vs reasoning</h2>")
    add(_img(plots.decomposition_plot(m["decomposition"]), "decomposition"))
    add("<h2>Error taxonomy</h2>")
    for model, e in m["errors"].items():
        add(f"<h3>{html.escape(model)} <span class='mut'>({e['n_wrong']} wrong of {e['n']})</span></h3>")
        add(_table([{"category": k, "n": v} for k, v in e["categories"].items()], [("category", "Category"), ("n", "Count")]))
    add("<h2>Validity controls (no-image / blank-image)</h2>")
    add(_table([{"model": k, "mode": mode, **v} for k, c in m["controls"].items() for mode, v in c.items()],
               [("model", "Model"), ("mode", "Image mode"), ("n", "n"), ("acc", "Accuracy"), ("abstain_rate", "Abstain rate")], {"acc", "abstain_rate"}))
    add("<h2>Cost and latency</h2>")
    add(_table([{"model": k, **v} for k, v in m["cost"].items()],
               [("model", "Model"), ("requests", "Requests"), ("input_tokens", "In tokens"), ("output_tokens", "Out tokens"), ("usd", "USD"), ("mean_latency_s", "Mean latency s")]))
    # gallery
    gal = failure_gallery(data_dir, records, calib)
    add("<h2>Failure gallery</h2><p class='mut'>Tasks that most models got wrong (direct condition).</p><div class='gal'>")
    for g in gal:
        try:
            th = _thumb(data_dir / g["image"])
        except OSError:
            continue
        ans = "<br>".join(f"{html.escape(k)}: <span class='bad'>{html.escape(str(v))}</span>" for k, v in g["answers"].items())
        add(f"<div class='card'><img alt='' src='data:image/jpeg;base64,{th}'><div><code>{html.escape(g['task_id'])}</code></div>"
            f"<div>{html.escape(g['question'])}</div><div>Truth: <b class='ok'>{html.escape(str(g['truth']))}</b></div><div>{ans}</div></div>")
    add("</div>")
    # explorer
    ex = [{"m": r["model"], "t": r["task_id"], "p": r["pack"], "tpl": r["template"], "v": r["variant"], "c": r["condition"], "ok": int(r["correct"]),
           "o": r["outcome"], "truth": str(r["truth"]), "a": "" if r["parsed"] is None else str(r["parsed"]), "q": r["question"]}
          for r in records if r["image_mode"] == "image" and r["variant"] != "subq" and r["repeat"] == 0][:8000]
    add("<h2>Explorer</h2><div><input id='q' placeholder='search task / question / answer'> <select id='fm'></select> <select id='fp'></select> "
        "<select id='fv'></select> <select id='fo'><option value=''>any outcome</option><option value='1'>correct</option><option value='0'>wrong</option></select> "
        "<span id='cnt' class='mut'></span></div><div class='scroll'><table id='ex'><thead><tr><th>Model</th><th>Task</th><th>Variant</th><th>Cond.</th><th>Outcome</th>"
        "<th>Truth</th><th>Model answer</th></tr></thead><tbody></tbody></table></div>")
    add("<script>const D=" + json.dumps(ex).replace("</", "<\\/") + ";" + EXPLORER_JS + "</script>")
    doc = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def _md(s: str) -> str:
    s = html.escape(s)
    while "**" in s:
        s = s.replace("**", "<b>", 1).replace("**", "</b>", 1)
    return s


EXPLORER_JS = """
(function(){
const uniq=k=>[...new Set(D.map(r=>r[k]))].sort();
const fill=(id,k,lab)=>{const s=document.getElementById(id);s.innerHTML='<option value="">any '+lab+'</option>'+uniq(k).map(x=>'<option>'+x+'</option>').join('')};
fill('fm','m','model');fill('fp','p','domain');fill('fv','v','variant');
const tb=document.querySelector('#ex tbody');
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function draw(){
 const q=document.getElementById('q').value.toLowerCase(),m=fm.value,p=fp.value,v=fv.value,o=fo.value;
 let n=0,h='';
 for(const r of D){
  if(m&&r.m!==m||p&&r.p!==p||v&&r.v!==v||o!==''&&String(r.ok)!==o)continue;
  if(q&&!(r.t+' '+r.q+' '+r.a+' '+r.truth).toLowerCase().includes(q))continue;
  n++; if(n<=400)h+='<tr><td>'+esc(r.m)+'</td><td>'+esc(r.t)+'</td><td>'+r.v+'</td><td>'+r.c+'</td><td class="'+(r.ok?'ok':'bad')+'">'+r.o+'</td><td>'+esc(r.truth)+'</td><td>'+esc(r.a)+'</td></tr>';
 }
 tb.innerHTML=h;document.getElementById('cnt').textContent=n+' rows (showing up to 400)';
}
['q','fm','fp','fv','fo'].forEach(id=>document.getElementById(id).addEventListener('input',draw));draw();
})();
"""
