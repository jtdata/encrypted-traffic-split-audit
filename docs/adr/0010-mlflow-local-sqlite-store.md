# ADR-0010: MLflow tracks to a local SQLite store, not a file store

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** JT Moeller
- **Supersedes:** [ADR-0006](0006-mlflow-local-file-store.md)

## Context

ADR-0006 (carried over from `churn-temporal-validation`) tracks runs to a local
file store at `./mlruns`. The MLflow release this project locks (3.x) puts the
file store in maintenance mode and raises an error when a run is logged to it
unless `MLFLOW_ALLOW_FILE_STORE=true` is set. Notebook 02 hit that error on its
first run. The reasons for local tracking in ADR-0006 (no setup, works offline,
reproducible from a clone, no third party) still hold.

## Decision

We track runs to a SQLite database at `./mlflow.db`
(`MLFLOW_TRACKING_URI = sqlite:///<repo>/mlflow.db`, set in `etaudit.config`),
with artifacts under `./mlruns`. Both are gitignored.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Keep the file store with `MLFLOW_ALLOW_FILE_STORE=true` | No change from the portfolio convention | Depends on an opt-out of a deprecated backend that a future MLflow release can remove; a reviewer cloning the repo would hit the same error without the flag |
| Pin an older MLflow | Keeps `./mlruns` working unchanged | Freezes a dependency to avoid a one-line configuration change |
| MLflow server on the TrueNAS box | Persistent, shared across machines | Same objection as in ADR-0006: a reviewer cannot reach it |

## Consequences

**Good:** works with current MLflow, still zero-setup and local; `mlflow ui
--backend-store-uri sqlite:///mlflow.db` browses the runs.

**Bad:** a binary database file instead of plain folders, so runs cannot be
inspected with a text editor.

**Revisit if:** a shared tracking server is set up for the portfolio, as in
ADR-0006's own revisit condition. The churn project will hit the same error
when its MLflow is upgraded and should make the same change.
