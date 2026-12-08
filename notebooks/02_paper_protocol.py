# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 The paper's protocol
#
# > ## ⚠ This notebook evaluates the model the wrong way, on purpose.
# >
# > It reproduces the random 80/20 split over **windows** used by Jorgensen et
# > al. (2024). Windows from the same connection and the same recording land on
# > both sides of that split, so the number this notebook reports measures how
# > well the model recognises sessions it has **already trained on**. It is
# > recorded here only as the uncorrected baseline that notebook 04 corrects.
# > **Do not cite it as the model's performance.**
#
# **Question this notebook answers:** What does the paper's evaluation protocol
# report on the linked VNAT population, and how does that compare with the
# published number?
#
# **Consumes:** `data/processed/vnat_analysis.parquet` (notebook 01).
#
# **Produces:** `reports/results_02.json`,
# `reports/figures/paper_protocol_confusion.png`, and ten MLflow runs in the
# experiment `02_paper_protocol` (local SQLite store, ADR-0010).
#
# **Runtime:** About three minutes (ten LightGBM fits).

# %% [markdown]
# ## The model, and why it is not the paper's
#
# The paper uses a prototypical network, a small neural network that classifies
# by distance to class prototypes. This notebook and the next two compare
# **protocols**, not models, so they hold one model fixed: LightGBM with untuned
# default-like settings (`etaudit.models.make_lgbm`, ADR-0009). Notebook 05
# compares model families, including the prototypical network, under the
# honest protocol. If LightGBM lands near the paper's number here, that is
# evidence the protocol, not the architecture, sets the headline.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.config import CLASSES, N_TRIALS, PAPER_FIG4_RECALL, PAPER_MICRO_F1, PATHS
from etaudit.evaluation import row_normalise
from etaudit.experiment import run_protocol, summarise
from etaudit.models import feature_columns, make_lgbm
from etaudit.plotting import plot_confusion, set_style
from etaudit.prepare import ANALYSIS_PARQUET
from etaudit.reporting import write_results
from etaudit.splits import Protocol

set_style()
analysis = pd.read_parquet(ANALYSIS_PARQUET)
features = feature_columns(analysis)
print(f"{len(analysis):,} linked windows, {len(features)} non-constant features")

# %% [markdown]
# ## Ten random window splits
#
# Each trial holds out 20% of each class's windows at random, fits a fresh
# model on the rest and scores the held-out windows, exactly as the paper
# describes (Section V-A). Ten trials match the paper's ten runs.

# %%
result = run_protocol(
    analysis, features, Protocol.WINDOW, make_lgbm, mlflow_experiment="02_paper_protocol"
)
summary = summarise(result)
result.trials.round(4)

# %% [markdown]
# ## Against the published number

# %%
comparison = pd.DataFrame(
    {
        "micro_f1_mean": [PAPER_MICRO_F1[0], summary["micro_f1_mean"]],
        "micro_f1_sd": [PAPER_MICRO_F1[1], summary["micro_f1_std"]],
        "macro_f1_mean": [np.nan, summary["macro_f1_mean"]],
    },
    index=["paper (prototypical network)", "this notebook (LightGBM)"],
)
comparison.round(4)

# %% [markdown]
# Two differences from the paper remain: the population is the 96% of
# released windows that could be linked to a session (notebook 01), and the
# model is LightGBM. Neither is in the direction of making this number easier.
#
# The paper's protocol, applied to the linked population with an untuned
# tree model, reproduces a micro-F1 at least as high as the published one.
# The architecture is not what produces the headline.
#
# ## Per class, against the paper's Fig. 4
#
# The diagonal of a row-normalised confusion matrix is each class's recall,
# which the paper reports in its Fig. 4. The matrix below sums the confusion
# counts over all ten trials before normalising.

# %%
shares = row_normalise(result.confusion)
per_class = pd.DataFrame(
    {
        "paper_fig4": [PAPER_FIG4_RECALL[c] for c in CLASSES],
        "this_notebook": np.diag(shares),
    },
    index=list(CLASSES),
)
per_class.round(3)

# %%
fig, ax = plt.subplots(figsize=(6.4, 5.0))
plot_confusion(
    ax,
    shares,
    CLASSES,
    f"Paper's protocol: {summary['micro_f1_mean']:.3f} micro-F1, uncorrected",
)
fig.tight_layout()
fig.savefig(PATHS.figures / "paper_protocol_confusion.png", dpi=200)

# %% [markdown]
# ## Leakage audit
#
# The `leakage-audit` skill's first check is the split itself, and here it
# fails by design. The project standard adds a check specific to this data: how
# much of the test set comes from sessions and recordings that are also in
# training. `run_protocol` measures both for every trial.

# %%
audit = result.trials[
    ["test_share_same_connection_in_train", "test_share_same_capture_in_train"]
].agg(["mean", "min", "max"])
audit.round(4)

# %% [markdown]
# | Check | Result | Status |
# |---|---|---|
# | Split leakage: random split over rows that share a session | Most test windows have a sibling window from the same connection in training, and nearly all have one from the same capture file (table above) | **Fails, deliberately.** This is the defect notebook 04 measures |
# | Gap between features and label | Not applicable: the label is the application that generated the window, fixed for the whole capture, so there is no label window to protect | Clean |
# | Fit-on-full-data | No scaler, encoder or selector is fitted. The constant-feature filter in `feature_columns` uses the whole table, but dropping a column that is constant everywhere cannot carry information across the split | Clean |
# | Label construction | Labels come from the released `labels` column, which agrees with the capture file name for every linked row (asserted in `etaudit.prepare`) | Clean |
# | Feature maturity | Every feature is computed from the window's own 40.96 seconds of packets, so it exists the moment the window closes | Clean |
# | Metrics | Micro-F1 is reported with macro-F1, per-class recall and log loss; the uncorrected and corrected numbers are compared in notebook 04 | Clean |
#
# The capture-file identification check (can the features tell which recording
# a window came from?) is the subject of notebook 03.

# %%
results = {
    "n_windows": len(analysis),
    "n_features": len(features),
    "n_trials": N_TRIALS,
    "summary": summary.to_dict(),
    "paper_micro_f1": {"mean": PAPER_MICRO_F1[0], "sd": PAPER_MICRO_F1[1]},
    "per_class_recall": per_class.to_dict(orient="index"),
    "confusion_counts_summed": result.confusion.tolist(),
}
write_results("02", results)

# %% [markdown]
# ## Finding
#
# Under the paper's own protocol, an untuned LightGBM on the released features
# matches or beats the published micro-F1, and four of the five classes' recall
# is at or above the paper's Fig. 4. The exception is VoIP, slightly below the
# paper's perfect score, which on a test set of a few dozen VoIP windows per
# trial is a handful of windows. So the headline is not a property of the
# prototypical network. The audit shows the condition that makes it so high:
# almost every test window comes from a recording that is also in training,
# and most come from a connection that is also in training. The model is being
# scored on recordings it has already seen. How much that matters differs by
# class, which notebook 03 measures.
#
# **Next:** `03_recording_fingerprints` shows that mechanism directly: how
# close test windows sit to their own session's training windows, and whether
# the features are specific enough to tell which recording a window came from.
