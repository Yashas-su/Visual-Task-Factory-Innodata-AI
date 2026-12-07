# Methodology

## Thesis
Visual question answering fails in deployment in four recurring ways. VisionProbe measures each directly, on tasks whose answers are **correct by construction** and verified without any model:

1. **Structural reasoning**: connectivity, series/parallel, shortest paths, cross-field arithmetic (not just reading a number).
2. **Design / distractor traps**: distorted axes, dual axes, unlabeled log scales, truncated or cherry-picked ranges, conflicting instructions.
3. **Over-confidence when evidence is missing**: does the model say "cannot be determined" when the evidence was removed?
4. **Image-quality brittleness**: JPEG, blur, low resolution, rotation, noise, low contrast, screenshot artefacts.

## Pipeline
```
spec (JSON, seeded) --render(spec, seed)--> image + geometry record
        |                                        |
 solve_primary (V1)                     solve_geometry (V2: answer re-derived from what was drawn)
 solve_secondary (V3: independent)      cv_check (V5: classical-CV pixel cross-check, subset)
        \__ must agree, margins ok (V6) __/
                      |
        kept task  ->  twin (minimal edit flips answer)
                   ->  abstain variant (evidence removed, verified absent)
                   ->  honest variant (charts: same data, honest presentation)
                   ->  perturbed copies (7 kinds x 3 severities on a base subset)
```
Candidates that fail any stage are rejected and logged with stage and reason (`rejections.jsonl`).

## Domain packs (plugin architecture)
`DomainPack` (generate_spec, render, templates, verifier hooks, risk weight) and `TemplateDef` (applicable, instantiate, question, three solvers, margins, edits, hide_key, subquestions). A new pack registers itself (`register_pack`) and can be loaded with `extra_pack_modules` in the config; `tests/test_packs.py::test_plugin_architecture` builds and verifies a toy pack with no core change.

| Pack | Content | Risk weight |
|---|---|---|
| charts | bar, grouped, stacked, line, pie, dual-axis; 5 distortion types | 1.5 |
| circuits | series-parallel netlists: counts, connectivity, series vs parallel, "which lose power if S opens" | 2.0 |
| medlabels | fictional labels, blister packs, weekly grids (not medical guidance) | 3.0 |
| floorplans | exits, shortest evacuation path, reachability with blocked door, scale-bar distance | 2.5 |
| documents | invoices, statements, manifests: totals, cross-field consistency, the line that breaks a total, rows over a limit | 2.0 |

## Taxonomy
`perception`, `quantitative`, `structural`, `multistep`, `robustness`, `epistemic`, `integrity`. Each task has a primary capability and optional secondary ones. Perturbed copies are `robustness`; abstention items are `epistemic`; cross-field consistency tasks are `integrity`.

## The six originality features
1. **Counterfactual twins.** Pair accuracy (both right), stuck-answer rate (same answer to both), twin accuracy given base right.
2. **Abstention variants.** Evidence removed and verified absent. Abstention recall/precision/F1, over-confidence rate, false-abstention rate.
3. **Deterministic perturbation suite.** `jpeg`, `blur`, `downscale`, `rotate` (+-5 deg max), `noise`, `contrast`, `screenshot`; 3 severities; robustness curves with CIs against clean accuracy on the same tasks.
4. **Honest-vs-distorted pairs** with an exact McNemar test on discordant pairs and a cluster-bootstrap CI on the gap.
5. **Difficulty calibration.** Empirical solve rate across calibration models -> easy (>= 0.8) / medium / hard (< 0.4); Rasch (1PL IRT) difficulty with >= 3 models.
6. **Shortcut audit.** Answer priors, answer-position balance, abstention questions textually identical to base questions, leave-one-out naive-Bayes text leakage vs majority baseline; plus no-image and blank-image model controls (V4).

## Verification V1-V10
| | What | Where |
|---|---|---|
| V1 | Answer by construction from the spec | `TemplateDef.solve_primary` |
| V2 | Answer recomputed from drawn geometry | `solve_geometry`, `verify/checks.py` |
| V3 | Independent second solver; disagreement = reject + log | `solve_secondary` |
| V4 | No-image and blank-image controls on models | `eval/runner.py` (`controls`), `analysis/metrics.py::control_metrics` |
| V5 | Classical-CV pixel cross-check (subset) | `DomainPack.cv_check` |
| V6 | Ambiguity filters: margins, text collisions, min font, off-canvas, unique answer, boolean balance | `margin_ok`, `geometry_issues`, factory |
| V7 | Human audit web app, kappa, 100+ seeded items with decoys | `tools/human_audit_app`, `verify/audit.py` |
| V8 | Model-disagreement triage (never sets answers) | `verify/triage.py` |
| V9 | Grader mutation tests | `verify/mutation.py` |
| V10 | SHA-256 manifest + regeneration test | `verify/determinism.py` |

`vp verify` produces `reports/validation_report.md` with the real numbers.

## Evaluation
Conditions: `direct` (final line only) and `reasoning` (<= 5 sentences). Repeats k >= 3 on a subset to measure answer stability. Async with a per-model concurrency limit, exponential backoff with jitter on retryable errors, content-addressed cache, resumable runs (`responses.jsonl`), token/cost/latency logging, `--dry-run` cost estimate and `--max-tasks`.

## Statistics
Accuracy CIs are **cluster-bootstrap** (resampling base-task families, so twins/perturbed copies of one task are not treated as independent), 95% percentile intervals. Risk-weighted accuracy = weighted mean with domain risk weights. Honest-vs-distorted: exact McNemar (binomial) on discordant pairs.

## Perception vs reasoning decomposition
Every base task carries atomic sub-questions (e.g. "what is the printed amount on line 3?"). A failure with a wrong atomic reading is attributed to perception; a failure with correct readings, to reasoning.

## Error taxonomy
Rule-based: parse failure, over-confident on missing evidence, unnecessary abstention, off-by-one, scale error (x10^k), near miss (<= 10%), other numeric, boolean flip, wrong label.
