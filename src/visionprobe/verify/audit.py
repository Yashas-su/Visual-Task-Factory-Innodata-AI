"""V7 support: human-audit seeding, Cohen's kappa and audit statistics.

The audit app shows an image, the question and a *claimed* answer; the auditor marks agree / disagree / unsure.
About 10% of claimed answers are deliberately wrong "decoys" (kept in a separate key file, never served) so we
can measure whether auditors would notice a wrong label at all.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

from ..core.rng import make_rng
from ..core.schema import UNANSWERABLE, Task

VERDICTS = ("agree", "disagree", "unsure")


def corrupt_answer(t: Task, rng) -> Any:
    """A plausible but wrong claimed answer for a decoy item."""
    a, ft = t.answer, (t.meta.get("format_type") or t.answer_type)
    if ft == "boolean":
        return not a
    if ft == "integer":
        return int(a) + rng.choice([-2, -1, 1, 2, 3])
    if ft == "numeric":
        return round(float(a) * rng.choice([0.8, 0.9, 1.15, 1.3]) + rng.choice([0.5, 1.0, -0.5]), 2)
    others = [c for c in (t.choices or []) if str(c) != str(a)]
    return rng.choice(others) if others else "none of the above"


def _display(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def seed_audit(tasks: list[Task], n: int = 110, seed: int = 0, decoy_frac: float = 0.1) -> tuple[list[dict], dict]:
    """Stratified sample (round-robin over pack x variant) -> (public items, answer key)."""
    rng = make_rng("audit-seed", seed)
    pool = [t for t in tasks if t.variant in ("base", "twin", "abstain", "honest")]
    strata: dict[tuple, list[Task]] = defaultdict(list)
    for t in sorted(pool, key=lambda t: t.id):
        strata[(t.pack, t.variant)].append(t)
    for v in strata.values():
        rng.shuffle(v)
    keys = sorted(strata)
    picked: list[Task] = []
    i = 0
    while len(picked) < min(n, len(pool)) and any(strata.values()):
        k = keys[i % len(keys)]
        if strata[k]:
            picked.append(strata[k].pop())
        i += 1
    rng.shuffle(picked)
    answerable = [t for t in picked if t.answer_type != "unanswerable"]
    decoys = {t.id for t in rng.sample(answerable, int(round(decoy_frac * len(picked))))} if answerable else set()
    items, key = [], {}
    for t in picked:
        claimed = UNANSWERABLE if t.answer_type == "unanswerable" else (corrupt_answer(t, rng) if t.id in decoys else t.answer)
        items.append({"task_id": t.id, "image": t.image, "question": t.question, "claimed": _display(claimed), "choices": t.choices})
        key[t.id] = {"is_decoy": t.id in decoys, "true_answer": _display(t.answer), "variant": t.variant, "pack": t.pack}
    return items, key


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa for two raters over the same items (None if undefined)."""
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else None
    return (po - pe) / (1 - pe)


def audit_stats(key: dict, audits: dict[str, dict[str, dict]]) -> dict:
    """``audits[auditor][task_id] = {verdict, note}``."""
    per = {}
    for who, rows in audits.items():
        genuine = [(t, r["verdict"]) for t, r in rows.items() if t in key and not key[t]["is_decoy"]]
        decoy = [(t, r["verdict"]) for t, r in rows.items() if t in key and key[t]["is_decoy"]]
        per[who] = {
            "n_reviewed": len(rows),
            "agree_rate_on_true_labels": (sum(v == "agree" for _, v in genuine) / len(genuine)) if genuine else None,
            "disagree_rate_on_decoys": (sum(v == "disagree" for _, v in decoy) / len(decoy)) if decoy else None,
            "n_decoys_reviewed": len(decoy),
            "disagreements_on_true_labels": [t for t, v in genuine if v == "disagree"],
        }
    kappas = {}
    for a, b in combinations(sorted(audits), 2):
        common = sorted(set(audits[a]) & set(audits[b]))
        if common:
            kappas[f"{a}~{b}"] = {"n": len(common), "kappa": cohen_kappa([audits[a][t]["verdict"] for t in common], [audits[b][t]["verdict"] for t in common])}
    return {"per_auditor": per, "pairwise_kappa": kappas}
