# Ethics, safety and limits

## What this benchmark is
A measurement tool for *model behaviour on synthetic images*. It does not certify any model, system or product for use in any domain.

## Medication pack (pack C)
- Everything is **fictional**: invented drug names (e.g. "Zorvinex"), "SAMPLE PATIENT", made-up prescription numbers, no real brand, pharmacy,
  prescriber or patient. Each image footer states it is synthetic.
- It measures **how models read and reason about dosing documents** (reading a strength, counting remaining blister pills, detecting a
  conflicting instruction, computing a next dose from a weekly grid). **It is not medical guidance**, contains no clinical advice, and must
  not be used to make or validate dosing decisions. Dosing rules inside the tasks (e.g. "twice daily") are generic arithmetic rules, not clinical recommendations.
- Medication has the highest risk weight (3.0) because reading errors are a classic failure route; this is a design choice for emphasis, not a clinical risk model.

## Other packs
- Charts, circuits, floor plans and documents contain no real organisations, people, accounts or places. Company, bank and carrier names are invented.
- Floor-plan and circuit tasks are abstract puzzles; they are **not** building-code, fire-safety or electrical-safety advice.
- Invoices/statements/manifests are synthetic and carry "(fictional document)" / "Not a real document" labels, so they cannot pass as real records.

## Data and secrets
- No real patient data, personal data or scraped images. All content is procedurally generated.
- API keys are read from environment variables only, never written to config, logs, caches, results or reports (log redaction plus a test that scans the repository for key-shaped strings).

## Limitations (read before citing numbers)
1. **Synthetic, template-based tasks.** Real-world images are messier; high scores here do not imply real-world reliability, and low scores point at specific, verified failure modes.
2. **Answers are verified, not proven by an external gold standard.** Verification is strong (three routes plus CV on a subset), but it checks the renderer against the generator's own model of the world. A *shared conceptual error* (e.g. misdefining "series") would pass V1-V3. The human audit (V7) is the safeguard against that, and **no human audit has been run on the shipped sample data**; the tooling and decoy-based protocol are provided.
3. **V5 covers a subset** of templates (those with a pixel-level signature); text-reading templates rely on V2 (drawn-text geometry), not on independent OCR.
4. **Abstention items test one kind of missing evidence** (occlusion/removal of specific marks); models may abstain for other reasons or fail to abstain for plausible reasons (e.g. strong priors). Over-confidence here is a behavioural measure, not a moral one.
5. **Honest-vs-distorted pairs exist for charts only** and cover four distortion types (truncated axis, inverted axis, unlabeled log, dual-axis mismatch).
6. **Perturbations are synthetic degradations** (JPEG, blur, down-scale, rotation, noise, contrast, screenshot-style), not a model of any particular camera or pipeline. JPEG output bytes depend on the libjpeg build.
7. **Risk weights are editorial.** They encode an explicit ordering of domains by assumed consequence, not an empirical harm estimate.
8. **Tiers and IRT difficulty depend on the calibration models used.** With only mock models the tiers are an illustration of the method.
9. **Real-model adapters have not been exercised against live APIs** in this repository's development environment (no keys, no network); they are tested against mocked HTTP only.
10. **Mock-model results are not findings.** The `mock-noisy-*` models are synthetic behaviour generators used to demonstrate the analysis.
11. Parsing is robust but heuristic; an unusual reply format can be mis-parsed. Strict accuracy and the parse-failure rate are reported so this is visible.

## Responsible use
Use results to find and fix failure modes, to compare models on the same verified tasks, and to define human-in-the-loop requirements. Do not use them as evidence of safety for deployment in medicine, building safety, electrical work or finance.
