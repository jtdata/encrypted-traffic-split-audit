# ADR-0015: CESNET-TLS-Year22 is sampled per period with DataZoo and processed in pandas and DuckDB

- **Status:** Accepted
- **Date:** 2026-12-07
- **Deciders:** JT Moeller

## Context

Notebook 08 repeats the protocol comparison on CESNET-TLS-Year22: TLS flows
from an ISP backbone across all of 2022, 180 web-service labels, 507 million
flows in full. ADR-0007 deferred the choice of engine to this point, naming
DuckDB, Spark on Databricks Free Edition and Spark in Docker as candidates.

What the data and the question actually require:

- **Access.** The dataset is distributed through the `cesnet-datazoo` package,
  which downloads one HDF5 file per size (XS 10 million flows, S 25 million,
  M 50 million, L 100 million) from `liberouter.org`, redirected to CESNET's
  object store, and reads it with PyTables into pandas. Spark has no HDF5
  reader, so any Spark route starts with a pandas conversion to parquet.
- **Question.** Notebook 08 asks whether a random split overstates
  performance against a split by server and a split by time, and how the gap
  grows over months. That needs enough flows per period and per class to
  score 180 classes, not the whole year: the package can sample a fixed
  number of flows from each period.
- **Who runs it.** The repo must run on the author's laptop (Windows, 32 GB)
  and on a reviewer's machine. Notebooks 00 to 07 are pandas, NumPy,
  LightGBM and PyTorch.

## Decision

1. Use the **XS** size (10 million flows across the year).
2. Read it with **`cesnet-datazoo`**, sampling a fixed number of flows from
   each period it serves (`DatasetConfig` train and test sizes, seeded), with
   the extra fields that identify the server (`DST_IP`, `DST_ASN`) and the
   flow time (`TIME_FIRST`) kept for the grouped and temporal splits. The
   sample sizes are set so the notebook's peak memory stays within a 7 GB
   machine.
3. Cache the samples as **parquet** in `data/interim`, and use **DuckDB** for
   the aggregations that run over all sampled periods at once (flows per
   class per week, label drift, server overlap between periods). Model
   fitting stays in pandas, NumPy, LightGBM and PyTorch, as in notebooks 04
   to 07.
4. **No Spark.** Revisit only if the analysis needs a size above what a
   single machine samples comfortably.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Polars instead of DuckDB | Similar speed, one process | A second dataframe library adds no capability DuckDB lacks here, and SQL reads more plainly in a notebook for aggregations |
| Spark in Docker on TrueNAS | Shows the author's main professional tool | No HDF5 reader, so pandas does the conversion anyway; at XS scale Spark is decoration (ADR-0007's argument); needs infrastructure before analysis, and a reviewer cannot reach it |
| Databricks Free Edition | Closest to the author's daily work | Serverless only with daily quotas that shut compute down when exceeded; outbound internet limited to trusted domains, so the download may not work; not for commercial use, which is unclear for a job-search portfolio; results not reproducible from the repo alone |
| Sizes S, M or L, or the full year | More data per period | The protocol question is answered by per-period samples of fixed size; larger sizes multiply download and runtime without changing what is compared |
| The raw CSV release on Zenodo | No package dependency | Re-implements the package's period selection, label mapping and sampling, which are documented and tested upstream |

## Consequences

**Good:** one stack across all nine notebooks; runs on the author's laptop
and a reviewer's; the per-period sampling is the package's own, so it can be
cited rather than explained.

**Bad:** the XS file must be downloaded once (its size is recorded in
notebook 08 on first run); results describe samples, so per-class numbers
for rare services are noisy, and the notebook reports per-class counts so
the reader can judge. The repo does not demonstrate Spark; that is a
deliberate trade, stated here.

**Revisit if:** a question needs most of the year at full resolution (for
example per-day drift for rare services), where a parquet conversion of the
L size and Spark or DuckDB over it would be justified.
