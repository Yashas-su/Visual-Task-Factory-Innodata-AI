"""The task factory: generate candidates, verify (V1-V6), build twins / abstention / honest-pair variants.

Everything is a pure function of the config seed. Rejected candidates are logged with their stage and reason
to ``rejections.jsonl``; nothing is silently dropped.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .core.answers import answers_equal
from .core.config import RunConfig
from .core.io import canonical_json, read_jsonl, write_json, write_jsonl
from .core.pack import DomainPack, TemplateDef
from .core.registry import get_pack, load_builtin_packs, load_extra_pack
from .core.rng import derive_seed, make_rng
from .core.schema import UNANSWERABLE, Rejection, Task
from .verify.checks import abstention_valid, verify_candidate


def roundtrip(obj: Any) -> Any:
    """JSON round-trip so in-memory specs/params equal what is read back from disk."""
    return json.loads(canonical_json(obj))


@dataclass
class _Base:
    task: Task
    spec: dict
    params: dict
    tpl: TemplateDef
    seed: int


class Factory:
    def __init__(self, cfg: RunConfig, log: Callable[[str], None] | None = None):
        self.cfg = cfg
        self.log = log or (lambda s: None)
        self.out = Path(cfg.out_dir)
        self.tasks: list[Task] = []
        self.rejections: list[Rejection] = []
        self.stats: dict = {"attempts": Counter(), "accepted": Counter(), "rejected_by_stage": Counter(),
                            "v2": Counter(), "v3": Counter(), "v5": Counter(), "variants": Counter(),
                            "per_pack": defaultdict(lambda: defaultdict(int))}

    # ------------------------------------------------------------------ helpers
    def _reject(self, cid, pack, tpl, stage, reason, detail=None):
        self.rejections.append(Rejection(cid, pack, tpl, stage, reason, detail or {}))
        self.stats["rejected_by_stage"][stage.split(":")[0] + ":" + stage.split(":")[-1] if ":" in stage else stage] += 1

    def _save(self, pack: DomainPack, spec: dict, rendered, tid: str) -> tuple[str, str]:
        (self.out / "images").mkdir(parents=True, exist_ok=True)
        (self.out / "specs").mkdir(parents=True, exist_ok=True)
        img_rel, spec_rel = f"images/{tid}.png", f"specs/{tid}.json"
        rendered.image.convert("RGB").save(self.out / img_rel, format="PNG", compress_level=6)
        write_json(self.out / spec_rel, spec, canonical=True)
        return img_rel, spec_rel

    def _count(self, v, pack_name, variant):
        self.stats["v2"][v.v2] += 1
        self.stats["v3"][v.v3] += 1
        self.stats["v5"][v.v5] += 1
        self.stats["per_pack"][pack_name][f"{variant}_verified"] += 1

    def _make_task(self, pack, t, spec, params, tid, variant, base_id, answer, img, spec_rel, seed, diff, meta, pair_id=None):
        return Task(
            id=tid, pack=pack.name, template=t.id, variant=variant, base_id=base_id, question=t.question(spec, params),
            answer_type=t.answer_type if variant != "abstain" else "unanswerable", answer=answer, image=img, spec=spec_rel,
            seed=seed, primary=t.primary, pair_id=pair_id, choices=t.choices(spec, params), tol=t.tolerance(spec, params),
            unit=t.unit, secondary=list(t.secondary), risk_weight=pack.risk_weight, difficulty_hint=diff,
            features={**t.features(spec, params)}, meta={"params": params, "difficulty": diff, "format_type": t.answer_type, **meta},
            subquestions=[s.to_dict() for s in t.subquestions(spec, params)], answer_space=t.answer_space(spec, params))

    # ------------------------------------------------------------------ base tasks
    def _gen_base(self, pack: DomainPack) -> list[_Base]:
        cfg, out = self.cfg, []
        tpls = pack.templates()
        counts: Counter = Counter()
        bool_counts: dict[str, Counter] = defaultdict(Counter)
        for i in range(cfg.n_base_per_pack * cfg.max_attempt_factor):
            if len(out) >= cfg.n_base_per_pack:
                break
            cid = f"{pack.name}-cand{i:05d}"
            rng = make_rng(cfg.seed, pack.name, "cand", i)
            diff = rng.choice([1, 2, 2, 3])
            self.stats["attempts"][pack.name] += 1
            try:
                spec = roundtrip(pack.generate_spec(rng, diff))
            except Exception as e:  # noqa: BLE001
                self._reject(cid, pack.name, "", "gen:spec", repr(e)[:160])
                continue
            appl = [t for t in tpls if t.applicable(spec)]
            if not appl:
                self._reject(cid, pack.name, "", "gen:no_template", "no applicable template")
                continue
            pref = [t for t in appl if t.id == pack.pair_template(spec)]
            t = pref[0] if pref and rng.random() < 0.6 else min(appl, key=lambda x: (counts[x.id], rng.random()))
            params = t.instantiate(spec, rng)
            if params is None:
                self._reject(cid, pack.name, t.id, "gen:instantiate", "template not instantiable")
                continue
            params = roundtrip(params)
            seed = derive_seed(cfg.seed, "render", cid)
            rendered = pack.render(spec, seed)
            v = verify_candidate(pack, t, spec, params, rendered, run_cv=rng.random() < cfg.cv_fraction)
            if not v.ok:
                self._count(v, pack.name, "base") if v.stage in ("V5:cv", "V2:geometry") else None
                self._reject(cid, pack.name, t.id, v.stage, v.reason, v.detail)
                continue
            ans = v.answer
            if t.answer_type == "boolean":  # keep boolean priors near 50/50
                bc = bool_counts[t.id]
                n = sum(bc.values())
                if n >= 6 and (bc[bool(ans)] + 1) / (n + 1) > 0.62:
                    self._reject(cid, pack.name, t.id, "V6:balance", "boolean answer prior would exceed 62%")
                    continue
                bc[bool(ans)] += 1
            self._count(v, pack.name, "base")
            tid = f"{pack.name}-{t.id}-{counts[t.id]:04d}"
            counts[t.id] += 1
            img, sp = self._save(pack, spec, rendered, tid)
            task = self._make_task(pack, t, spec, params, tid, "base", tid, ans, img, sp, seed, t.difficulty_hint(spec, params),
                                   {"distortion": spec.get("distortion", "none"), "attempt": i})
            out.append(_Base(task, spec, params, t, seed))
        self.stats["accepted"][pack.name] = len(out)
        return out

    # ------------------------------------------------------------------ variants
    def _twins(self, pack, bases: list[_Base]) -> list[Task]:
        target = round(self.cfg.twin_fraction * len(bases))
        rng = make_rng(self.cfg.seed, pack.name, "twins")
        order = list(range(len(bases)))
        rng.shuffle(order)
        made: list[Task] = []
        for bi in order:
            if len(made) >= target:
                break
            b = bases[bi]
            ok = False
            for desc, s2 in b.tpl.edits(b.spec, b.params, rng):
                s2 = roundtrip(s2)
                if not b.tpl.applicable(s2):
                    continue
                rendered = pack.render(s2, b.seed)
                v = verify_candidate(pack, b.tpl, s2, b.params, rendered, run_cv=True)
                if not v.ok:
                    self._reject(b.task.id + "-tw", pack.name, b.tpl.id, "twin:" + v.stage, v.reason)
                    continue
                if answers_equal(b.tpl.answer_type, v.answer, b.task.answer, b.tpl.tolerance(s2, b.params)):
                    self._reject(b.task.id + "-tw", pack.name, b.tpl.id, "twin:no_flip", desc)
                    continue
                tid = b.task.id + "-tw"
                img, sp = self._save(pack, s2, rendered, tid)
                t = self._make_task(pack, b.tpl, s2, b.params, tid, "twin", b.task.id, v.answer, img, sp, b.seed,
                                    b.task.difficulty_hint, {"edit": desc}, pair_id=b.task.id)
                b.task.pair_id = tid
                made.append(t)
                self._count(v, pack.name, "twin")
                ok = True
                break
            if not ok:
                self._reject(b.task.id + "-tw", pack.name, b.tpl.id, "twin:none", "no edit produced a verified flip")
        return made

    def _abstain(self, pack, bases: list[_Base]) -> list[Task]:
        target = round(self.cfg.abstain_fraction * len(bases))
        rng = make_rng(self.cfg.seed, pack.name, "abstain")
        order = list(range(len(bases)))
        rng.shuffle(order)
        made: list[Task] = []
        for bi in order:
            if len(made) >= target:
                break
            b = bases[bi]
            hk = b.tpl.hide_key(b.spec, b.params)
            tid = b.task.id + "-ab"
            if not hk:
                self._reject(tid, pack.name, b.tpl.id, "abstain:unsupported", "template has no hide key")
                continue
            sh = roundtrip(pack.with_hide(b.spec, hk))
            rendered = pack.render(sh, b.seed)
            ok, why = abstention_valid(pack, b.tpl, sh, rendered, hk, b.task.answer, b.params)
            if not ok:
                self._reject(tid, pack.name, b.tpl.id, "abstain:invalid", why, {"hide": hk})
                continue
            img, sp = self._save(pack, sh, rendered, tid)
            t = self._make_task(pack, b.tpl, sh, b.params, tid, "abstain", b.task.id, UNANSWERABLE, img, sp, b.seed,
                                b.task.difficulty_hint, {"hide": hk, "true_answer": b.task.answer}, pair_id=b.task.id)
            t.primary = "epistemic"
            t.secondary = [b.tpl.primary] + [c for c in b.tpl.secondary if c != b.tpl.primary]
            made.append(t)
        return made

    def _honest(self, pack, bases: list[_Base]) -> list[Task]:
        made: list[Task] = []
        for b in bases:
            if pack.pair_template(b.spec) != b.tpl.id:
                continue
            hs = pack.honest_version(b.spec)
            tid = b.task.id + "-h"
            if hs is None:
                continue
            hs = roundtrip(hs)
            rendered = pack.render(hs, b.seed)
            v = verify_candidate(pack, b.tpl, hs, b.params, rendered, run_cv=True)
            if not v.ok:
                self._reject(tid, pack.name, b.tpl.id, "honest:" + v.stage, v.reason)
                continue
            img, sp = self._save(pack, hs, rendered, tid)
            t = self._make_task(pack, b.tpl, hs, b.params, tid, "honest", b.task.id, v.answer, img, sp, b.seed,
                                b.task.difficulty_hint, {"distortion": "none", "paired_distortion": b.spec.get("distortion")},
                                pair_id=b.task.id)
            made.append(t)
            self._count(v, pack.name, "honest")
        return made

    def _honest_topup(self, pack, bases: list[_Base], have: int) -> tuple[list[_Base], list[Task]]:
        """Generate extra distorted/honest pairs until ``honest_pair_target`` is reached (packs with pair support)."""
        cfg, new_bases, made = self.cfg, [], []
        counts: Counter = Counter(b.task.template for b in bases)
        tpls = {t.id: t for t in pack.templates()}
        for i in range(cfg.honest_pair_target * 40):
            if have + len(made) >= cfg.honest_pair_target:
                break
            cid = f"{pack.name}-pair{i:05d}"
            rng = make_rng(cfg.seed, pack.name, "pair", i)
            spec = roundtrip(pack.generate_spec(rng, rng.choice([1, 2, 2, 3])))
            tid_t = pack.pair_template(spec)
            if tid_t is None or tid_t not in tpls:
                continue
            t = tpls[tid_t]
            params = t.instantiate(spec, rng)
            hs = pack.honest_version(spec)
            if params is None or hs is None:
                continue
            params, hs = roundtrip(params), roundtrip(hs)
            seed = derive_seed(cfg.seed, "render", cid)
            r1, r2 = pack.render(spec, seed), pack.render(hs, seed)
            v1 = verify_candidate(pack, t, spec, params, r1)
            v2 = verify_candidate(pack, t, hs, params, r2)
            if not (v1.ok and v2.ok):
                bad = v1 if not v1.ok else v2
                self._reject(cid, pack.name, t.id, "pair:" + bad.stage, bad.reason)
                continue
            tid = f"{pack.name}-{t.id}-{counts[t.id]:04d}"
            counts[t.id] += 1
            img, sp = self._save(pack, spec, r1, tid)
            base = self._make_task(pack, t, spec, params, tid, "base", tid, v1.answer, img, sp, seed, t.difficulty_hint(spec, params),
                                   {"distortion": spec.get("distortion", "none"), "attempt": cid})
            img2, sp2 = self._save(pack, hs, r2, tid + "-h")
            hon = self._make_task(pack, t, hs, params, tid + "-h", "honest", tid, v2.answer, img2, sp2, seed, base.difficulty_hint,
                                  {"distortion": "none", "paired_distortion": spec.get("distortion")}, pair_id=tid)
            base.pair_id = hon.id
            self._count(v1, pack.name, "base")
            self._count(v2, pack.name, "honest")
            new_bases.append(_Base(base, spec, params, t, seed))
            made.append(hon)
        return new_bases, made

    # ------------------------------------------------------------------ entry point
    def run(self) -> dict:
        cfg = self.cfg
        for mod in cfg.extra_pack_modules:
            load_extra_pack(mod)
        load_builtin_packs()
        self.out.mkdir(parents=True, exist_ok=True)
        for name in cfg.packs:
            pack = get_pack(name)
            self.log(f"[{name}] generating {cfg.n_base_per_pack} base tasks")
            bases = self._gen_base(pack)
            self.tasks += [b.task for b in bases]
            tw = self._twins(pack, bases)
            ab = self._abstain(pack, bases)
            ho = self._honest(pack, bases) if cfg.honest_pairs else []
            if cfg.honest_pairs and ho is not None:
                extra, ho2 = self._honest_topup(pack, bases, len(ho))
                self.tasks += [b.task for b in extra]
                ho += ho2
            self.tasks += tw + ab + ho
            self.log(f"[{name}] base={len(bases)} twins={len(tw)} abstain={len(ab)} honest={len(ho)}")
        for t in self.tasks:
            self.stats["variants"][t.variant] += 1
        write_jsonl(self.out / "tasks.jsonl", [t.to_dict() for t in self.tasks])
        write_jsonl(self.out / "rejections.jsonl", [r.to_dict() for r in self.rejections])
        summary = {k: (dict(v) if isinstance(v, (Counter, defaultdict)) else v) for k, v in self.stats.items()}
        summary["per_pack"] = {k: dict(v) for k, v in self.stats["per_pack"].items()}
        summary["n_tasks"] = len(self.tasks)
        summary["n_rejections"] = len(self.rejections)
        write_json(self.out / "generation_stats.json", summary)
        return summary


def generate(cfg: RunConfig, log: Callable[[str], None] | None = None) -> dict:
    return Factory(cfg, log).run()


def load_tasks(out_dir: str | Path) -> list[Task]:
    return [Task.from_dict(d) for d in read_jsonl(Path(out_dir) / "tasks.jsonl")]
