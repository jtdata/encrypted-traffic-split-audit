# Notebook sequence

The argument, in order. Each notebook answers one question and hands one thing
to the next.

| # | Notebook | Question it answers | Produces |
|---|---|---|---|
| 00 | `00_problem_definition` | What is the unit of prediction, and what does "traffic the model has not seen" mean? | The unit diagram (window, connection, capture, application, class); the three split protocols, drawn |
| 01 | `01_sessions_behind_the_windows` | How many independent sessions stand behind the 15,093 windows? | The rebuilt window table, the linkage and its independent check, the group census per class; `reports/results_01.json` |
| 02 | `02_paper_protocol` | What does the paper's protocol report on this population? | The paper's random window split reproduced, flagged as wrong by design |
| 03 | `03_recording_fingerprints` | Why is that number optimistic, mechanically? | Nearest-neighbour duplication across the split; how well features identify the capture file; adversarial validation |
| 04 | `04_the_gap` | How big is the gap between the paper's protocol and held-out recordings? | The headline chart and results table, window vs connection vs capture (plus a forward-in-time capture split, ADR-0004), with group-bootstrap intervals; per-class recall; the SSH finding |
| 05 | `05_models_under_honest_splits` | Which model families hold up on new recordings? | LightGBM, a packet-sequence model and the paper's prototypical network, compared under the capture protocol |
| 06 | `06_knowing_when_it_does_not_know` | Do confidence and OOD scores flag unseen applications? | Leave-one-application-out OOD detection; relative Mahalanobis vs simpler scores; conformal prediction sets |
| 07 | `07_robustness` | What survives padding and timing jitter? | Size-feature ablation (the paper's padding test) and jitter perturbation, under the capture protocol |
| 08 | `08_generalisation` | Does the gap appear in real ISP traffic, and what does time do? | CESNET-TLS-Year22 replication with a temporal split; engine chosen by ADR |

## Working order

Build 00 to 04 on VNAT first: that is the complete core argument, and it runs
locally in minutes once `.\make.ps1 data` has built the cached tables. 05 to 07
extend it. 08 brings in a second, much larger dataset and is the only notebook
that may need Spark.

## Definition of done

- [ ] All notebooks run top to bottom from a fresh kernel
- [ ] README results table populated from `reports/` output, not typed
- [ ] `leakage-audit` run against every split and OOD protocol, findings recorded
- [ ] Every ADR-worthy decision made along the way is recorded
- [ ] The site tooling copied from `churn-temporal-validation` and the case study published
