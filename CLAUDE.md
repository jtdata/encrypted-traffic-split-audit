# encrypted-traffic-split-audit

## What this project is

A controlled demonstration that the standard evaluation of encrypted (VPN)
traffic classifiers overstates how they perform on traffic they have not seen,
and a worked protocol for evaluating them properly. It grows out of a
reproduction of Jorgensen et al. (2024), "Extensible Machine Learning for
Encrypted Network Traffic Application Labeling via Uncertainty Quantification",
on the MIT Lincoln Laboratory VNAT dataset.

The headline result is a single gap: **micro- and macro-F1 under the paper's
random window split, minus the same model's scores when whole capture files are
held out.** Everything else in the repo exists to make that gap credible, and
then to ask which models and which uncertainty methods survive the honest
protocol.

Read `docs/timeline.md` for the notebook sequence and `docs/adr/README.md` for
decisions already settled.

## Standards

@docs/standards/coding.md
@docs/standards/notebooks.md
@docs/standards/validation.md

## The rule that governs this repo

Every reported model is validated on held-out groups (capture files, with
connections alongside), stratified by class, repeated over `N_TRIALS` splits,
with group disjointness asserted in code. The one exception is
`02_paper_protocol`, which uses the paper's random window split **on purpose**:
that notebook must carry a prominent warning banner in its opening markdown cell
so it can never be mistaken for the recommended approach.

## Layout

```
src/etaudit/       importable logic: config, io, windows, linkage, prepare, splits,
                   experiment, intervals, sequences, models, neural, ood,
                   features, robustness
notebooks/         numbered narrative, jupytext-paired
docs/adr/          decision records
docs/data/         dataset cards
docs/standards/    the rules this repo follows (published with the repo)
data/              gitignored; built by `.\make.ps1 data`
reports/figures/   exported charts referenced by the essay
```

## Commands

```powershell
uv sync                      # create/refresh the environment
.\make.ps1 data              # download VNAT (~1.06 GB) and build the cached tables
uv run pytest                # tests
uv run ruff check --fix .    # lint
uv run ruff format .         # format
.\make.ps1 sync              # jupytext sync
.\make.ps1 nb                # execute all notebooks in order into reports/executed
```

`etaudit prepare` reads the 1 GB distilled dataframe, which needs about 6 GB of
RAM once. Every notebook reads the cached Parquet in `data/processed/` instead.

## Working notes for Claude

- Do not add a dependency without saying what it replaces and why the stdlib or
  an existing dep will not do. Record anything non-obvious as an ADR.
- Do not put modelling logic in a notebook. Put it in `src/etaudit/` and import
  it. If you are unsure which module, ask.
- When a split or an OOD protocol is designed, run the `leakage-audit` skill
  against it before moving on, including the capture-file identification check
  in `docs/standards/validation.md`.
- Treat `data/raw/` as read-only once fetched. Derived artefacts go to
  `data/interim/` and `data/processed/`, never over the raw files.
- No results are ever hardcoded into prose. If prose needs a number, the
  notebook computes it and writes it under `reports/`.
- The site tooling (`scripts/build_site.py`, the `executed` branch workflow)
  is not set up yet. Copy it from `churn-temporal-validation` when the first
  notebooks are publishable, and record any divergence as an ADR.
