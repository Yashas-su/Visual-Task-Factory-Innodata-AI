# Dataset card: VisionProbe (full configuration)

Numbers below come from `vp generate/perturb --config full` (seed 2026) and are regenerated bit-for-bit from the config.

## Summary
| | Count |
|---|---:|
| Verified base tasks | **1,671** (charts 391, circuits 320, documents 320, floorplans 320, medlabels 320) |
| Counterfactual twins | 640 (128 per domain) |
| Abstention variants | 640 (128 per domain) |
| Honest-vs-distorted chart pairs | 120 (each paired with a verified distorted base task) |
| Perturbed copies | 1,260 (60 base tasks x 7 kinds x 3 severities) |
| **Total tasks** | **4,331** |
| Question templates | 52 across 5 domains |
| Candidates rejected and logged | 1,190 (see `VALIDATION.md`) |

Base-task primary capability: perception 549, quantitative 438, multistep 296, integrity 207, structural 181.
Answer types: numeric 557, integer 543, categorical 331, boolean 200, set 40 (abstention items have type `unanswerable`).
(`charts` has more base tasks than the other domains because the honest/distorted pairing top-up adds verified distorted bases.)

## Construction
Fully procedural; no scraped, real or personal data. Each image is rendered from a JSON spec; answers come from the spec and are checked by an
independent second solver, by recomputation from the drawn geometry, and (for a subset) by a classical-CV pixel check. See `METHODOLOGY.md`.

## Intended use
Comparing vision-language models on verified structural, trap, epistemic and robustness behaviour; locating failure modes; defining human-in-the-loop requirements.

## Out-of-scope use
Certifying a model for medicine, electrical work, building safety or finance. The medication pack is fictional and not medical guidance (`ETHICS_AND_LIMITS.md`).

## Known biases and gaps
- Synthetic rendering styles (matplotlib charts, PIL diagrams) are narrower than real-world images.
- One abstention mechanism (evidence occlusion or removal); one honest-vs-distorted mechanism (charts only).
- Answer-prior audit: highest single-answer share in any template is 0.545; boolean priors are balanced at generation time. Largest question-text leakage lift over the majority baseline is 0.25 on small template groups (see `reports/validation_report.md`).
- Risk weights are editorial.

## Files
`tasks.jsonl`, `images/*.png`, `specs/*.json`, `rejections.jsonl`, `generation_stats.json`, `manifest.json`. Schema: `TASK_SCHEMA.md`.
Licence of generated data: the repository's licence; generated data contains no third-party material.
