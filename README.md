# VisionProbe Factory

A reproducible **Visual Task Factory** for the Innodata AI Hackathon 2026 (Challenge 2). It generates image-question tasks whose answers are
**correct by construction and verified without any model**, then measures four deployment failure modes of vision-language models:

1. structural reasoning, 2. design/distractor traps, 3. over-confidence when evidence is missing, 4. image-quality brittleness.

Five domain packs (charts, circuits, fictional medication labels, floor plans, structured documents) plug into one factory. Every task has a
primary solver, an independent second solver, an answer recomputed from the *drawn geometry*, and (for a subset) a classical-CV pixel check.
Rejected candidates are logged, never silently dropped. See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

> Everything is synthetic. The medication pack is fictional and measures model behaviour only; it is **not medical guidance**
> ([`docs/ETHICS_AND_LIMITS.md`](docs/ETHICS_AND_LIMITS.md)).

## Quickstart (offline, no API keys)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make test                      # unit + integration tests, coverage gate >= 85% on core, verify, packs
vp all --mock --config quick   # generate -> perturb -> evaluate (mock models) -> analyze -> verify
open data/quick/reports/report.html            # single-file HTML report (plots, findings, explorer)
cat  data/quick/reports/validation_report.md   # real verification numbers
```
Add `--regen` to `vp all` or `vp verify` to also run the regeneration determinism test.
With Docker: `docker build -t visionprobe . && docker run --rm visionprobe` (runs `make test`).

## Commands

| Command | What it does |
|---|---|
| `vp generate --config quick\|full` | candidates -> V1-V6 gate -> base tasks, twins, abstention variants, honest pairs; writes `tasks.jsonl`, `rejections.jsonl`, `manifest.json` |
| `vp perturb` | adds deterministic perturbed copies (7 kinds x 3 severities) of a base subset |
| `vp evaluate [--mock] [--dry-run] [--max-tasks N]` | runs models (async, cached, resumable); `--dry-run` only estimates requests/tokens/cost |
| `vp analyze` | metrics, CIs, findings, `report.html` |
| `vp verify [--regen]` | independent re-verification, mutation tests, shortcut audit, `validation_report.md` |
| `vp audit` | seeds the human-audit items (see `tools/human_audit_app`) |
| `vp all --mock` | everything, offline |

Configs: `configs/quick.yaml` (about 100 base tasks), `configs/full.yaml` (1,600 base tasks plus variants). `--out DIR` overrides the output directory.

## Evaluating real models

API keys come **only** from environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`/`GEMINI_API_KEY`). Copy the `models:`
block from `configs/models.example.yaml` into a config, fill in model ids, then:

```bash
export ANTHROPIC_API_KEY=...        # never commit keys
vp generate --config full && vp perturb --config full
vp evaluate --config full --dry-run          # cost estimate first
vp evaluate --config full --max-tasks 200    # small pilot; reruns resume and reuse the cache
vp analyze  --config full && vp verify --config full --regen
```
**Status of the real-model adapters:** implemented and unit-tested against mocked HTTP (request shape, parsing, retry flags, key handling).
They have **not** been run against the live APIs in this repository's development environment.

## Human audit (V7)

```bash
python scripts/seed_human_audit.py --data data/quick       # 110 items, 10% decoys with deliberately wrong claimed answers
python tools/human_audit_app/server.py --data data/quick --items audit/items.json --auditor alice
vp verify --audit-dir audit                                  # folds agreement and Cohen's kappa into the validation report
```

## Layout
```
src/visionprobe/{core, packs/{charts,circuits,medlabels,floorplans,documents}, perturb, verify, models, eval, analysis, factory.py, stages.py, cli.py}
configs/  scripts/  tools/human_audit_app/  explorer/  tests/  docs/  sample_outputs/
```
Docs: METHODOLOGY, DATASET_CARD, TASK_SCHEMA, VALIDATION, ETHICS_AND_LIMITS, DECISIONS, plus `DEMO_SCRIPT.md` (walkthrough video) and
`SUBMISSION_OUTLINE.md` (slide-by-slide).

## Adding a domain
Subclass `DomainPack`/`TemplateDef`, call `register_pack(MyPack, "mine")`, list the module under `extra_pack_modules` in a config.
`tests/test_packs.py::test_plugin_architecture` shows a complete toy pack.

## Reproducibility
Everything derives from `seed` (SHA-256 seed derivation, no global RNG, no clocks). `manifest.json` holds the SHA-256 of every artifact;
`vp verify --regen` rebuilds the dataset in a temp directory and compares. Determinism is claimed within one environment (see the pinned Docker image); JPEG-based perturbations depend on the libjpeg build.
