"""Async evaluation harness: concurrency limits, backoff retries, content-addressed cache, resumable runs,
token / cost / latency logging, dry-run cost estimation."""
from __future__ import annotations

import asyncio
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from PIL import Image

from ..core.config import RunConfig
from ..core.io import append_jsonl, read_json, read_jsonl, sha256_file, sha256_text, write_json
from ..core.schema import Task
from ..models import ModelAdapter, Request, build_model
from ..models.base import ModelResponse
from .grading import grade
from .prompts import build_prompt, prompt_hash

BLANK_NAME = "_blank.png"


@dataclass
class Job:
    task: Task
    condition: str
    repeat: int
    image_mode: str  # image | none | blank

    @property
    def uid(self) -> str:
        return f"{self.task.id}|{self.condition}|{self.repeat}|{self.image_mode}"


def limit_tasks(tasks: list[Task], n: int | None) -> list[Task]:
    """First ``n`` tasks, interleaved across packs and variants so a small run still covers everything."""
    if n is None or n >= len(tasks):
        return list(tasks)
    groups: dict[tuple, list[Task]] = defaultdict(list)
    for t in tasks:
        groups[(t.pack, t.variant)].append(t)
    out, keys = [], sorted(groups)
    i = 0
    while len(out) < n and any(groups.values()):
        k = keys[i % len(keys)]
        if groups[k]:
            out.append(groups[k].pop(0))
        i += 1
    return out


def subquestion_tasks(tasks: list[Task]) -> list[Task]:
    """Atomic perception sub-questions of base tasks, as ordinary :class:`Task` objects (variant ``subq``)."""
    out = []
    for t in tasks:
        if t.variant != "base":
            continue
        for i, sq in enumerate(t.subquestions):
            out.append(Task(id=f"{t.id}#sq{i}", pack=t.pack, template=t.template + "#sub", variant="subq", base_id=t.id,
                            question=sq["question"], answer_type=sq["answer_type"], answer=sq["answer"], image=t.image,
                            spec=t.spec, seed=t.seed, primary="perception", tol=sq.get("tol"), choices=sq.get("choices"),
                            unit=sq.get("unit"), risk_weight=t.risk_weight, difficulty_hint=t.difficulty_hint,
                            meta={"parent": t.id, "format_type": sq["answer_type"]}))
    return out


def plan_jobs(cfg: RunConfig, tasks: list[Task]) -> list[Job]:
    tasks = limit_tasks(tasks, cfg.max_tasks)
    jobs: list[Job] = []
    rep_ids = {t.id for t in tasks if t.variant == "base"}
    rep_ids = set(sorted(rep_ids)[: cfg.repeat_subset])
    for t in tasks:
        for cond in cfg.conditions:
            n = cfg.repeats if (t.id in rep_ids) else 1
            for r in range(n):
                jobs.append(Job(t, cond, r, "image"))
        if cfg.controls and t.variant == "base":
            jobs.append(Job(t, "direct", 0, "none"))
            jobs.append(Job(t, "direct", 0, "blank"))
    if cfg.decomposition:
        for sq in subquestion_tasks([t for t in tasks if t.variant == "base"]):
            jobs.append(Job(sq, "direct", 0, "image"))
    return jobs


def _ensure_blank(root: Path) -> str:
    p = root / BLANK_NAME
    if not p.exists():
        Image.new("RGB", (880, 560), "white").save(p, format="PNG")
    return BLANK_NAME


def job_image(root: Path, job: Job, blank_dir: Path | None = None) -> tuple[str | None, str]:
    """(absolute image path or None, content identity for the cache key)."""
    if job.image_mode == "none":
        return None, "none"
    if job.image_mode == "blank":
        bd = blank_dir or root
        return str(bd / _ensure_blank(bd)), "blank"
    p = root / job.task.image
    return str(p), sha256_file(p)


def cache_key(model: ModelAdapter, job: Job, prompt: str, image_id: str) -> str:
    return sha256_text("\x1f".join([model.cache_id, prompt_hash(prompt), image_id, str(job.repeat), job.image_mode]))


class Runner:
    def __init__(self, cfg: RunConfig, data_dir: str | Path, results_dir: str | Path, models: list[ModelAdapter],
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, log: Callable[[str], None] | None = None):
        self.cfg, self.root, self.res = cfg, Path(data_dir), Path(results_dir)
        self.models, self.sleep = models, sleep
        self.log = log or (lambda s: None)
        self.cache_dir = Path(cfg.cache_dir)
        self.res.mkdir(parents=True, exist_ok=True)
        self.out_path = self.res / "responses.jsonl"
        self._lock = asyncio.Lock()
        self.counters = {"calls": 0, "cache_hits": 0, "resumed": 0, "errors": 0, "retries": 0}

    # -------------------------------------------------------------- estimation
    def estimate(self, jobs: list[Job]) -> dict:
        rows = {}
        for m in self.models:
            tin = tout = 0
            for j in jobs:
                path, _ = job_image(self.root, j, self.res)
                px = Image.open(path).size if path else None
                req = Request(j.task, build_prompt(j.task, j.condition), path, j.image_mode, j.condition, j.repeat)
                a, b = m.estimate_tokens(req, px)
                tin, tout = tin + a, tout + b
            rows[m.name] = {"requests": len(jobs), "input_tokens": tin, "output_tokens": tout, "usd": m.cost(tin, tout)}
        return {"jobs": len(jobs), "models": rows}

    # -------------------------------------------------------------- execution
    def _done_uids(self) -> set[str]:
        if not self.out_path.exists():
            return set()
        return {(r["model"], r["uid"]) for r in read_jsonl(self.out_path) if not r.get("error")}

    async def _call(self, model: ModelAdapter, req: Request) -> ModelResponse:
        delay = 1.0
        rng = random.Random(0)
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = await model.generate(req)
            except Exception as e:  # noqa: BLE001 - adapters should not raise, but never crash the run
                resp = ModelResponse("", error=f"exception: {type(e).__name__}", meta={"retryable": False})
            if not resp.error or not resp.meta.get("retryable") or attempt == self.cfg.max_retries:
                return resp
            self.counters["retries"] += 1
            await self.sleep(delay * (1 + rng.random() * 0.25))
            delay = min(delay * 2, 30.0)
        return resp  # pragma: no cover

    async def _one(self, sem, model: ModelAdapter, job: Job, done: set) -> None:
        if (model.name, job.uid) in done:
            self.counters["resumed"] += 1
            return
        prompt = build_prompt(job.task, job.condition)
        path, image_id = job_image(self.root, job, self.res)
        key = cache_key(model, job, prompt, image_id)
        cpath = self.cache_dir / sha256_text(model.cache_id)[:12] / f"{key}.json"
        cached = model.cacheable and cpath.exists()
        if cached:
            resp = ModelResponse(**read_json(cpath))
            self.counters["cache_hits"] += 1
        else:
            async with sem:
                resp = await self._call(model, Request(job.task, prompt, path, job.image_mode, job.condition, job.repeat))
            self.counters["calls"] += 1
            if not resp.error and model.cacheable:
                write_json(cpath, resp.to_dict())
        if resp.error:
            self.counters["errors"] += 1
        g = grade(job.task, resp.text).to_dict() if not resp.error else None
        row = {"model": model.name, "uid": job.uid, "key": key, "task_id": job.task.id, "variant": job.task.variant,
               "pack": job.task.pack, "template": job.task.template, "condition": job.condition, "repeat": job.repeat,
               "image_mode": job.image_mode, "prompt_hash": prompt_hash(prompt), "response": resp.text, "error": resp.error,
               "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens, "latency_s": round(resp.latency_s, 4),
               "cost_usd": model.cost(resp.input_tokens, resp.output_tokens), "cached": cached, "grade": g}
        async with self._lock:
            append_jsonl(self.out_path, row)

    async def run_async(self, jobs: list[Job]) -> dict:
        done = self._done_uids()
        sems = {m.name: asyncio.Semaphore(self.cfg.concurrency) for m in self.models}
        coros = [self._one(sems[m.name], m, j, done) for m in self.models for j in jobs]
        await asyncio.gather(*coros)
        return dict(self.counters)

    def run(self, jobs: list[Job]) -> dict:
        return asyncio.run(self.run_async(jobs))


def load_models(cfg: RunConfig, tasks: list[Task]) -> list[ModelAdapter]:
    return [build_model(m, tasks=tasks, seed=cfg.seed) for m in cfg.models]


def evaluate(cfg: RunConfig, data_dir: str | Path, results_dir: str | Path, tasks: list[Task], dry_run: bool = False,
             log: Callable[[str], None] | None = None) -> dict:
    models = load_models(cfg, tasks)
    runner = Runner(cfg, data_dir, results_dir, models, log=log)
    jobs = plan_jobs(cfg, tasks)
    if dry_run:
        est = runner.estimate(jobs)
        write_json(Path(results_dir) / "cost_estimate.json", est)
        return est
    counters = runner.run(jobs)
    summary = {"jobs": len(jobs), "models": [m.name for m in models], **counters}
    write_json(Path(results_dir) / "run_summary.json", summary)
    return summary
