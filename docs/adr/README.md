# Architecture Decision Records

Decisions that closed off a real alternative, recorded when they were made.

Use the `adr` skill to add one. Never edit an accepted ADR's substance.
Supersede it with a new record and link both ways.

| # | Decision | Status | Date |
|---|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted | 2026-12-03 |
| [0002](0002-standards-vendored-from-first-project.md) | Standards vendored from `churn-temporal-validation`; divergence only by ADR | Accepted | 2026-12-03 |
| [0003](0003-dataset-selection.md) | Start on VNAT; add CESNET-TLS-Year22 for the temporal question; reject ISCXVPN2016 | Accepted | 2026-12-03 |
| [0004](0004-grouped-validation-is-the-default.md) | Validation is grouped by capture file by default, not temporal | Accepted | 2026-12-03 |
| [0005](0005-notebooks-narrate-src-implements.md) | Notebooks narrate, `src/` implements, jupytext pairs them | Accepted | 2026-12-03 |
| [0006](0006-mlflow-local-file-store.md) | MLflow local file store during development | Superseded by 0010 | 2026-12-03 |
| [0007](0007-pandas-for-vnat-scale.md) | VNAT in pandas and NumPy; the CESNET engine is decided later | Accepted | 2026-12-03 |
| [0008](0008-window-rebuild-and-linkage.md) | Session identity recovered by rebuilding windows and linking on exact shared values | Accepted | 2026-12-03 |
| [0009](0009-lightgbm-fixed-for-protocol-comparisons.md) | One untuned LightGBM is held fixed for every protocol comparison | Accepted | 2026-12-03 |
| [0010](0010-mlflow-local-sqlite-store.md) | MLflow tracks to a local SQLite store, not a file store | Accepted | 2026-12-03 |
| [0011](0011-recording-level-bootstrap-intervals.md) | Confidence intervals resample capture files within each trial | Accepted | 2026-12-04 |
| [0012](0012-neural-model-families-in-pytorch.md) | Notebook 05's neural models are fixed in advance and built in PyTorch | Accepted | 2026-12-04 |
| [0013](0013-ood-evaluation-protocol.md) | Out-of-distribution scores are tested per held-out application, calibrated two ways | Accepted | 2026-12-04 |
| [0014](0014-reimplemented-features-for-perturbation.md) | Perturbation tests recompute the paper's features from packets | Accepted | 2026-12-04 |
| [0015](0015-cesnet-engine-pandas-duckdb.md) | CESNET-TLS-Year22 sampled per period with DataZoo, processed in pandas and DuckDB | Accepted | 2026-12-07 |
| [0016](0016-cesnet-model-and-grouping.md) | Notebook 08 groups by server address and uses a packet-and-flow CNN | Accepted | 2026-12-07 |
| [0017](0017-site-reuses-churn-builder.md) | The case-study site reuses the churn project's builder and CI pipeline | Accepted (decision 3 superseded by 0018) | 2026-12-08 |
| [0018](0018-own-title-and-framing.md) | The project has its own title and framing, not the churn project's series title | Proposed | 2026-12-09 |
