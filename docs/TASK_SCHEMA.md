# Task schema

Each line of `tasks.jsonl` is one `Task` (`src/visionprobe/core/schema.py`).

| Field | Type | Meaning |
|---|---|---|
| `id` | str | `<pack>-<template>-<nnnn>` plus a suffix for variants: `-tw` twin, `-ab` abstention, `-h` honest, `~<kind><sev>` perturbed |
| `pack` | str | `charts`, `circuits`, `medlabels`, `floorplans`, `documents` |
| `template` | str | question template id inside the pack |
| `variant` | str | `base`, `twin`, `abstain`, `honest`, `perturbed` (`subq` exists only at evaluation time) |
| `base_id` | str | id of the base task this variant derives from (own id for base tasks) |
| `pair_id` | str or null | counterpart: base <-> twin, base <-> honest; perturbed -> base |
| `question` | str | question text (identical for a base task and its abstention variant) |
| `answer_type` | str | `numeric`, `integer`, `categorical`, `multiple_choice`, `ordered_list`, `set`, `boolean`, `unanswerable` |
| `answer` | any | verified answer; `"cannot be determined"` for abstention items |
| `choices` | list or null | options for categorical/multiple-choice items |
| `tol` | dict or null | numeric tolerance `{"abs":..,"rel":..}` |
| `image` | str | path of the PNG relative to the data directory |
| `spec` | str | path of the JSON spec the image was rendered from |
| `seed` | int | render seed |
| `primary` / `secondary` | str / list | taxonomy: `perception`, `quantitative`, `structural`, `multistep`, `robustness`, `epistemic`, `integrity` |
| `risk_weight` | float | domain risk weight |
| `difficulty_hint` | int | generator prior (1-3); evidence-based tiers are computed after evaluation |
| `features` | dict | template-specific descriptors (kind, number of rows, ...) |
| `subquestions` | list | atomic perception sub-questions used for the perception-vs-reasoning decomposition |
| `answer_space` | dict | bounds / choices used by mock models and chance baselines (never the answer) |
| `meta` | dict | `params` (question parameters, needed to re-verify), `format_type`, `difficulty`, `distortion`, plus variant details: `edit` (twin), `hide` and `true_answer` (abstain), `perturbation`/`severity` (perturbed) |

Other files in a data directory: `specs/<id>.json`, `images/<id>.png`, `rejections.jsonl`, `generation_stats.json`, `manifest.json`
(SHA-256 of every artifact), `reports/` (validation and evaluation reports), `results/responses.jsonl` (raw model responses, parsed
answers, grades, prompt hashes, tokens, cost, latency).

## Answer formats

The prompt ends every question with one strict instruction: finish with a line `ANSWER: <answer>`. Allowed formats are number, whole number,
yes/no, option text, comma-separated list; the abstention phrase is always offered. See `src/visionprobe/eval/prompts.py` and `grading.py`.
