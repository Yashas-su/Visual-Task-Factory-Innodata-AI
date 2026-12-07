"""Build perturbed task copies from verified base tasks (answers are unchanged by construction)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..core.io import append_jsonl, read_jsonl
from ..core.rng import derive_seed, make_rng
from ..core.schema import Task
from .suite import KINDS, SEVERITIES, apply, describe


def select_base_subset(tasks: list[Task], n_per_pack: int, seed: int) -> list[Task]:
    """Pick ``n_per_pack`` base tasks per pack, spread across templates (deterministic)."""
    rng = make_rng("perturb-subset", seed)
    by_pack: dict[str, list[Task]] = {}
    for t in tasks:
        if t.variant == "base" and t.answer_type != "unanswerable":
            by_pack.setdefault(t.pack, []).append(t)
    out: list[Task] = []
    for pack in sorted(by_pack):
        items = sorted(by_pack[pack], key=lambda t: t.id)
        rng.shuffle(items)
        picked, used = [], set()
        for t in items:  # first pass: one per template
            if t.template not in used and len(picked) < n_per_pack:
                picked.append(t)
                used.add(t.template)
        for t in items:
            if len(picked) >= n_per_pack:
                break
            if t not in picked:
                picked.append(t)
        out += picked
    return out


def build_perturbed(tasks: list[Task], out_dir: str | Path, n_per_pack: int, seed: int,
                    kinds=KINDS, severities=SEVERITIES) -> list[Task]:
    """Write perturbed images under ``images/`` and return the new :class:`Task` copies."""
    out_dir = Path(out_dir)
    new: list[Task] = []
    for base in select_base_subset(tasks, n_per_pack, seed):
        img = Image.open(out_dir / base.image).convert("RGB")
        for kind in kinds:
            for sev in severities:
                tid = f"{base.id}~{kind}{sev}"
                rel = f"images/{tid}.png"
                s = derive_seed("perturb", base.id, kind, sev)
                apply(img, kind, sev, s).save(out_dir / rel, format="PNG", compress_level=6)
                d = base.to_dict()
                d.update(id=tid, variant="perturbed", base_id=base.id, image=rel, pair_id=base.id,
                         meta={**base.meta, "perturbation": kind, "severity": sev, "param": describe(kind, sev)},
                         primary="robustness", secondary=[base.primary] + [c for c in base.secondary if c != base.primary])
                new.append(Task.from_dict(d))
    return new
