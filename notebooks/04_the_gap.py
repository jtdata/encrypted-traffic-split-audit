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
# # 04 The gap
#
# **Question this notebook answers:** How much does the score fall when the
# model is tested on sessions and recordings it has never seen, overall and per
# class?
#
# **Consumes:** `data/processed/vnat_analysis.parquet` (notebook 01).
#
# **Produces:** `reports/results_04.json` (the numbers behind the README
# results table), `reports/figures/the_gap.png`,
# `reports/figures/recall_by_protocol.png`, and MLflow runs in the experiment
# `04_the_gap`.
#
# **Runtime:** About ten minutes (31 LightGBM fits and the bootstrap).
#
# ---
#
# One model, held fixed (LightGBM, ADR-0009), scored four ways:
#
# | Protocol | What is held out | Splits |
# |---|---|---|
# | `window` | random windows (the paper's protocol, the uncorrected baseline) | 10 |
# | `connection` | whole connections | 10 |
# | `capture` | whole recordings (**the result**, ADR-0004) | 10 |
# | `forward` | each class's most recent recordings, so training is strictly earlier than test within each class | 1 |
#
# Notebook 03 predicted the shape of the answer: little change for Chat and
# File Transfer, the largest drop for C2 and Streaming, and a micro-F1 that
# understates the damage because Chat is 70% of the windows.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.config import CLASSES, N_TRIALS, PAPER_MICRO_F1, PATHS, SEED
from etaudit.experiment import run_protocol, summarise
from etaudit.intervals import group_bootstrap, percentile_interval
from etaudit.models import feature_columns, make_lgbm
from etaudit.plotting import CLASS_LABELS, PALETTE, PROTOCOL_COLOURS, set_style
from etaudit.prepare import ANALYSIS_PARQUET
from etaudit.reporting import write_results
from etaudit.splits import Protocol

set_style()
analysis = pd.read_parquet(ANALYSIS_PARQUET)
features = feature_columns(analysis)
N_BOOT = 1000
PROTOCOL_COLOURS = {**PROTOCOL_COLOURS, "forward": "#6B7280"}

# %% [markdown]
# ## Fit and score under every protocol
#
# The window, connection and capture protocols use the same ten seeds as
# notebooks 02 and 03, so the window-protocol numbers here reproduce notebook
# 02 exactly. Every grouped split asserts in code that no group is on both
# sides.

# %%
runs = {}
for protocol in (Protocol.WINDOW, Protocol.CONNECTION, Protocol.CAPTURE):
    runs[protocol] = run_protocol(
        analysis, features, protocol, make_lgbm, mlflow_experiment="04_the_gap"
    )
runs[Protocol.FORWARD] = run_protocol(
    analysis, features, Protocol.FORWARD, make_lgbm, n_trials=1, mlflow_experiment="04_the_gap"
)
summary = pd.DataFrame({str(p): summarise(r) for p, r in runs.items()}).T
summary[["micro_f1_mean", "micro_f1_std", "macro_f1_mean", "macro_f1_std", "log_loss_mean"]].round(
    4
)

# %% [markdown]
# ## Intervals that resample recordings, not windows
#
# A standard deviation over ten splits shows how much the answer moves from one
# split to the next, but not how sure we can be of the mean. For that, each
# protocol's predictions are bootstrapped by **capture file**: every resample
# redraws each trial's test recordings with replacement and keeps all their
# windows together, because windows of one recording are not independent
# (notebook 03, ADR-0011). The gap between two protocols gets its interval the
# same way, from the difference of paired resamples.

# %%
groups = analysis["file_name"]
boot = {
    str(p): group_bootstrap(
        r.predictions, groups, len(CLASSES), N_BOOT, np.random.default_rng([SEED, i])
    )
    for i, (p, r) in enumerate(runs.items())
}

headline = []
for p in boot:
    for metric in ("micro_f1", "macro_f1"):
        lo, hi = percentile_interval(boot[p][metric])
        headline.append(
            {
                "protocol": p,
                "metric": metric,
                "mean": summary.loc[p, f"{metric}_mean"],
                "ci_low": lo,
                "ci_high": hi,
            }
        )
headline = pd.DataFrame(headline)

gaps = []
for p in ("connection", "capture", "forward"):
    for metric in ("micro_f1", "macro_f1"):
        diff = boot["window"][metric] - boot[p][metric]
        lo, hi = percentile_interval(diff)
        gaps.append(
            {
                "from": "window",
                "to": p,
                "metric": metric,
                "gap": summary.loc["window", f"{metric}_mean"] - summary.loc[p, f"{metric}_mean"],
                "ci_low": lo,
                "ci_high": hi,
            }
        )
gaps = pd.DataFrame(gaps)
headline.round(4)

# %%
gaps.round(4)

# %% [markdown]
# ## The headline chart

# %%
capture = headline.set_index(["protocol", "metric"])
macro_gap = gaps.set_index(["to", "metric"]).loc[("capture", "macro_f1"), "gap"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
order = ["window", "connection", "capture", "forward"]
for ax, metric, label in zip(
    axes, ("micro_f1", "macro_f1"), ("Micro-F1 (accuracy)", "Macro-F1"), strict=True
):
    rows = capture.xs(metric, level="metric").loc[order]
    x = np.arange(len(order))
    ax.bar(x, rows["mean"], color=[PROTOCOL_COLOURS[p] for p in order], width=0.6)
    ax.errorbar(
        x,
        rows["mean"],
        yerr=[rows["mean"] - rows["ci_low"], rows["ci_high"] - rows["mean"]],
        fmt="none",
        ecolor=PALETTE["reference_line"],
        capsize=4,
        lw=1,
    )
    for xi, v in zip(x, rows["mean"], strict=True):
        ax.text(
            xi,
            0.505,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
    if metric == "micro_f1":
        ax.axhline(PAPER_MICRO_F1[0], ls="--", lw=1, color=PALETTE["reference_line"])
        ax.text(3.45, PAPER_MICRO_F1[0] + 0.005, "paper", ha="right", va="bottom", fontsize=8)
    ax.set_xticks(
        x,
        ["random\nwindows", "held-out\nconnections", "held-out\nrecordings", "latest\nrecordings"],
    )
    ax.set_ylim(0.5, 1.02)
    ax.set_title(label, loc="left", fontsize=10)
axes[0].set_ylabel("score (95% interval, recordings resampled)")
fig.suptitle(
    f"Held-out recordings cost {macro_gap:.2f} macro-F1 that the paper's protocol never shows",
    x=0.01,
    ha="left",
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(PATHS.figures / "the_gap.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## Per class
#
# Recall per class, averaged over the splits of each protocol.

# %%
recall = pd.DataFrame(
    {str(p): [summary.loc[str(p), f"recall_{c}_mean"] for c in CLASSES] for p in runs},
    index=list(CLASSES),
)
recall_sd = pd.DataFrame(
    {str(p): [summary.loc[str(p), f"recall_{c}_std"] for c in CLASSES] for p in runs},
    index=list(CLASSES),
)
recall.round(3)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(CLASSES))
width = 0.2
for i, p in enumerate(order):
    ax.bar(
        x + (i - 1.5) * width,
        recall[p],
        width=width,
        yerr=recall_sd[p].fillna(0),
        capsize=2,
        error_kw={"lw": 0.8},
        color=PROTOCOL_COLOURS[p],
        label={
            "window": "random windows",
            "connection": "held-out connections",
            "capture": "held-out recordings",
            "forward": "latest recordings",
        }[p],
    )
ax.set_xticks(x, [CLASS_LABELS[c] for c in CLASSES])
ax.set_ylabel("recall (mean, +/-1 SD over splits)")
ax.set_ylim(0, 1.08)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.3))
ax.set_title("Chat survives unseen recordings; C2 and Streaming do not", loc="left")
fig.tight_layout()
fig.savefig(PATHS.figures / "recall_by_protocol.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## Which applications fail?
#
# Each class is one or more applications. Splitting recall by application
# shows whether a class fails as a whole or because of one application in it.
# Predictions are pooled over the ten capture-protocol splits.

# %%
pred = runs[Protocol.CAPTURE].predictions
by_app = pd.DataFrame(
    {
        "category": analysis["category"].to_numpy()[pred["row"]],
        "app": analysis["app"].to_numpy()[pred["row"]],
        "correct": (pred["y_true"] == pred["y_pred"]).to_numpy(),
        "predicted": np.array(CLASSES)[pred["y_pred"]],
    }
)
app_recall = by_app.groupby(["category", "app"]).agg(
    test_windows=("correct", "size"), recall=("correct", "mean")
)
app_recall.round(3)

# %%
mistaken_for = (
    by_app[~by_app["correct"]]
    .groupby("app")["predicted"]
    .value_counts(normalize=True)
    .rename("share_of_errors")
)
mistaken_for.round(3)

# %% [markdown]
# ## Leakage audit
#
# | Check | Result | Status |
# |---|---|---|
# | Split | Connection, capture and forward splits are grouped; `run_protocol` asserts after every split that no group is on both sides, and the measured share of test windows whose connection or recording is in training is zero for the capture and forward protocols (`summary` columns) | Clean |
# | Same model everywhere | One `make_lgbm` configuration, untuned, for every protocol (ADR-0009) | Clean |
# | Fit-on-full-data | Nothing is fitted outside `run_protocol`'s training rows; the constant-feature filter cannot carry information (notebook 02) | Clean |
# | Intervals | Resample capture files, not windows (ADR-0011) | Clean |
# | Forward protocol | Training files of each class all start before its test files; classes are not compared in time, because VNAT recorded them separately | Clean, with that scope |
# | Uncorrected metric shown | The window protocol is reported beside every corrected number | Clean |

# %%
results = {
    "n_trials": N_TRIALS,
    "n_boot": N_BOOT,
    "summary": summary.to_dict(orient="index"),
    "headline": headline.to_dict(orient="records"),
    "gaps": gaps.to_dict(orient="records"),
    "recall_by_class": recall.to_dict(orient="index"),
    "capture_recall_by_application": {
        f"{c}|{a}": row for (c, a), row in app_recall.to_dict(orient="index").items()
    },
    "paper_micro_f1": {"mean": PAPER_MICRO_F1[0], "sd": PAPER_MICRO_F1[1]},
}
write_results("04", results)

# %% [markdown]
# ## Finding
#
# The paper's protocol overstates performance on unseen traffic, and by how
# much depends on the class. These numbers are copied from the cells above
# (`summary`, `headline`, `gaps`, `recall`).
#
# - **Overall.** Micro-F1 falls from 0.996 (random windows) to 0.925 when whole
#   recordings are held out, a gap of 0.071 (95% interval 0.041 to 0.108).
#   Macro-F1 falls from 0.990 to 0.876, a gap of 0.114 (0.071 to 0.164).
#   Holding out connections alone recovers less than half of that gap,
#   because sibling connections of the same recording stay in training.
# - **Notebook 03's prediction held.** Chat is untouched (recall 0.999 under
#   every protocol). C2 falls furthest (0.993 to 0.752) and Streaming next
#   (0.993 to 0.903), the two classes whose nearest-neighbour accuracy fell
#   most in notebook 03. File Transfer and VoIP fall less. Because Chat is 70%
#   of the windows, micro-F1 hides most of the damage and macro-F1 shows it.
# - **C2 fails as a class, not through one application.** Held-out SSH and RDP
#   recordings are both misclassified about a quarter of the time. They fail
#   differently: unseen SSH sessions are mostly called Streaming, unseen RDP
#   sessions mostly VoIP, plausibly because a remote desktop streams screen
#   and audio. (The earlier R analysis with a random forest found SSH far worse
#   than RDP; with LightGBM the two are close, so that contrast was
#   model-specific.)
# - **The forward split agrees in direction, not in detail.** Holding out the
#   latest recordings of each class gives micro-F1 0.954 and macro-F1 0.833,
#   but it is one fixed split with very few test recordings for VoIP and File
#   Transfer, so its interval is wide (macro-F1 0.568 to 0.938). It confirms
#   that later recordings are harder; it cannot say how much harder with any
#   precision.
#
# The 0.982 the paper reports, and the 0.996 this model gets under the same
# protocol, describe recognition of recordings already seen. On new recordings
# of the same applications, this model's macro-F1 is closer to 0.88.
#
# **Next:** `05_models_under_honest_splits` asks whether a different model
# family closes the gap under the capture protocol: a packet-sequence model and
# the paper's own prototypical network against this LightGBM.
