"""Shortcut audit: can the answer be guessed without looking? Checks priors, answer-position balance and
question-text leakage (leave-one-out naive Bayes over question tokens vs the majority-class baseline)."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from ..core.schema import Task

TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def _label(t: Task) -> str:
    a = t.answer
    return "UNANSWERABLE" if t.answer_type == "unanswerable" else str(a)


def _features(t: Task) -> list[str]:
    toks = TOKEN.findall(t.question.lower())
    feats = [f"w:{w}" for w in toks]
    feats.append(f"diff:{t.difficulty_hint}")
    if t.choices:
        feats.append(f"nchoices:{len(t.choices)}")
    return feats


def _loo_nb(rows: list[tuple[list[str], str]]) -> float:
    """Leave-one-out accuracy of a Laplace-smoothed naive Bayes."""
    classes = Counter(l for _, l in rows)
    feat_counts: dict[str, Counter] = {c: Counter() for c in classes}
    totals = Counter()
    vocab = set()
    for f, l in rows:
        feat_counts[l].update(f)
        totals[l] += len(f)
        vocab.update(f)
    n, correct = len(rows), 0
    for f, l in rows:
        best, best_s = None, -1e18
        for c in classes:
            nc = classes[c] - (1 if c == l else 0)
            if nc <= 0:
                continue
            s = math.log(nc / (n - 1))
            fc = feat_counts[c]
            tot = totals[c] - (len(f) if c == l else 0)
            for x in f:
                cnt = fc[x] - (1 if c == l else 0)
                s += math.log((cnt + 1) / (tot + len(vocab) + 1))
            if s > best_s:
                best, best_s = c, s
        correct += int(best == l)
    return correct / n


def audit(tasks: list[Task], min_group: int = 12) -> dict:
    """Return per-template priors/position balance and text-leakage lift."""
    out: dict = {"templates": {}, "overall": {}}
    groups: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        if t.variant in ("base", "twin", "abstain", "honest"):
            groups[f"{t.pack}/{t.template}"].append(t)
    worst_lift, worst_major = 0.0, 0.0
    for key, ts in sorted(groups.items()):
        labels = Counter(_label(t) for t in ts)
        major_label, major_n = labels.most_common(1)[0]
        major = major_n / len(ts)
        ans = [t for t in ts if t.answer_type != "unanswerable"]
        pos = Counter()
        for t in ans:
            if t.choices and str(t.answer) in t.choices:
                pos[t.choices.index(str(t.answer))] += 1
        entry = {"n": len(ts), "majority_answer": major_label, "majority_share": round(major, 3),
                 "n_distinct_answers": len(labels),
                 "answer_position_counts": dict(sorted(pos.items())) if pos else None}
        if len(ts) >= min_group and len(labels) > 1:
            nb = _loo_nb([(_features(t), _label(t)) for t in ts])
            entry["text_nb_accuracy"] = round(nb, 3)
            entry["text_lift_over_majority"] = round(nb - major, 3)
            worst_lift = max(worst_lift, nb - major)
        worst_major = max(worst_major, major)
        out["templates"][key] = entry
    abst = [t for t in tasks if t.variant == "abstain"]
    base_q = {(t.base_id): t.question for t in tasks if t.variant == "base"}
    same_q = sum(1 for t in abst if base_q.get(t.base_id) == t.question)
    out["overall"] = {
        "n_templates_audited": len(groups),
        "max_majority_share": round(worst_major, 3),
        "max_text_lift_over_majority": round(worst_lift, 3),
        "abstain_questions_identical_to_base": [same_q, len(abst)],
        "unanswerable_share": round(len(abst) / max(1, sum(1 for t in tasks if t.variant in ("base", "twin", "abstain", "honest"))), 3),
    }
    return out
