# Validation: what was run and what it showed

All figures are from `vp all --mock --config full --regen` on the build host (not a CI run); the machine-generated
version for any run is `data/<config>/reports/validation_report.md`. A small committed example is `sample_outputs/reports/validation_report.md`.

## Generation gate (full config)
- Attempts per domain: charts 604, circuits 395, documents 355, floorplans 347, medlabels 328; accepted 320 each (charts 391 incl. pair top-up).
- Rejections logged: **1,190**. By stage: twin:no_flip 405, V6:balance 317, twin:none 148, abstain:invalid 79, gen:instantiate 67, twin:V6:margin 64,
  V6:margin 45, abstain:unsupported 30, pair:V2:geometry 10, honest/pair margin 16, honest:V2:geometry 5, twin:V3:second_solver 4.
  (Twin/abstain rejections are variant attempts, not lost base tasks.)
- Agreement over verified candidates: V3 second solver 2,431/2,431; V2 geometry 2,431/2,431; V5 CV 670/670 where a CV check exists (1,761 templates-instances have none). During development the gate also caught and rejected real renderer/solver disagreements (e.g. gridline clipping, circuit short-branch artefacts, floor-plan label collisions), which were then fixed at the source.

## Independent re-verification of the stored dataset (3,071 tasks)
Re-render pixel-identical 3,071/3,071; primary = stored answer 2,431/2,431; second solver 2,431/2,431; geometry 2,431/2,431; abstention evidence verifiably absent 640/640; abstention answer not derivable from remaining geometry 640/640. **0 failures.**

## V9 grader mutation tests
Right answers in many surface forms accepted 1,294/1,294; wrong / over-confident / needless-abstention mutants rejected 829/829. The test suite also proves the mutation tests detect a deliberately broken grader (accept-all and reject-all).
Bugs found by this kind of testing during development: numeric tolerance was ignored by the grader; contradictory "yes and no" was accepted; empty-list answers could not be written/parsed; mock answers lost precision at 6 significant digits (found only at full scale, then fixed).

## V10 determinism
Full dataset regenerated in a temp directory from the same config: **identical, 7,405 / 7,405 files by SHA-256**. `tests/test_pipeline.py::test_determinism_two_independent_builds` builds twice and compares manifests (and confirms a different seed differs).

## Sanity anchors (full config, headline condition `direct`, mock models)
oracle **100.0%**; random **14.2%** (near chance); always-same-as-template-prior **24.6%** (near the answer prior); always-abstain 0% on answerable and 100% abstention recall. No-image / blank-image controls: oracle 0%, random ~15%, always-same 28% (equals its with-image score because it never looks), synthetic noisy models drop from 53-88% to ~15%.

## Test suite
`make test`: 85 tests; coverage on `core`, `verify`, `packs` **98%** (gate: 85%). Real-provider adapters are tested against mocked HTTP only.

## Not verified here (honest status)
- **`docker build` was not run**: the build host had no Docker daemon. The Dockerfile mirrors the clean-virtualenv steps that were run (`pip install -e ".[dev]"`, `make test`, `vp all --mock`).
- **No live API calls** to Anthropic, OpenAI or Google; no real-model results exist in this repository.
- **No human audit (V7) has been completed**; the app, seeding script (110 items, 10% decoys) and kappa tooling are tested, but no human has used them.
- V5 covers a subset of templates; V8 triage is only meaningful with real model disagreement.
