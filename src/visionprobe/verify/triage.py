"""V8: model-disagreement triage. Flags items for human review; it NEVER changes an answer."""
from __future__ import annotations

from collections import Counter, defaultdict

from ..core.io import read_jsonl


def triage(responses_path, min_models: int = 3) -> dict:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in read_jsonl(responses_path):
        if r.get("grade") and r["image_mode"] == "image" and r["variant"] not in ("subq",) and r["condition"] == "direct" and r["repeat"] == 0:
            by_task[r["task_id"]].append(r)
    flagged = []
    for tid, rs in by_task.items():
        if len(rs) < min_models:
            continue
        wrong = [r for r in rs if not r["grade"]["lenient_correct"]]
        vals = Counter(str(r["grade"]["parsed_value"]) for r in wrong if r["grade"]["parsed_value"] is not None)
        if len(wrong) == len(rs):
            flagged.append({"task_id": tid, "reason": "all_models_wrong", "wrong_values": dict(vals)})
        elif vals and vals.most_common(1)[0][1] >= max(2, len(rs) // 2):
            flagged.append({"task_id": tid, "reason": "majority_agree_against_label", "wrong_values": dict(vals)})
    return {"n_tasks_considered": len(by_task), "n_flagged": len(flagged), "flagged": sorted(flagged, key=lambda f: f["task_id"])[:200],
            "note": "Triage only prioritises human audit; labels are never changed by model output."}
