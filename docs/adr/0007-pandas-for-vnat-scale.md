# ADR-0007: VNAT is processed in pandas and NumPy; the engine for CESNET is decided later

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** JT Moeller

## Context

The author works in Databricks and PySpark professionally, and a portfolio
project in a data-science-for-security role could reasonably show Spark. The
VNAT distilled dataframe is 1 GB on disk and stores per-connection packet lists
inside pandas object columns, which only pandas can read. The derived window
table is about 15,000 rows.

## Decision

We read VNAT with pandas, rebuild windows with NumPy once, and cache the result
as Parquet. Every notebook works on the cached table in pandas. No DuckDB or
Spark is used for VNAT. The engine for CESNET-TLS-Year22 (hundreds of millions
of flows) gets its own ADR when notebook 08 starts.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| PySpark local mode | Shows the author's main professional tool | The source can only be read by pandas anyway, and 15,000 rows do not justify a JVM. Using Spark here would be decoration, which a reviewer would notice |
| DuckDB over Parquet (the churn project's choice) | Already the portfolio convention for larger-than-pandas data | Nothing in VNAT is larger than pandas after the one-time window rebuild |

## Consequences

**Good:** one `uv sync` reproduces everything; the expensive read happens once.

**Bad:** the one-time rebuild needs about 6 GB of RAM, which a small laptop or
a CI runner may not have. The cached Parquet is the workaround.

**Revisit if:** notebook 08 begins, at which point CESNET's scale makes the
choice between DuckDB, Spark on Databricks Free Edition, and Spark in Docker
on the TrueNAS box a real decision.
