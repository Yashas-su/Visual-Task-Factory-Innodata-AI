#!/usr/bin/env python3
"""Seed the human-audit app: stratified sample of >=100 tasks, ~10% with deliberately wrong claimed answers.

    python scripts/seed_human_audit.py --data data/quick [--n 110] [--out audit]

Writes ``<out>/items.json`` (served to auditors) and ``<out>/key.json`` (decoy flags; do NOT show auditors).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from visionprobe.factory import load_tasks
from visionprobe.verify.audit import seed_audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=110)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="audit")
    a = ap.parse_args()
    items, key = seed_audit(load_tasks(a.data), a.n, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items, indent=1))
    (out / "key.json").write_text(json.dumps(key, indent=1))
    print(f"seeded {len(items)} items ({sum(v['is_decoy'] for v in key.values())} decoys) into {out}/")


if __name__ == "__main__":
    main()
