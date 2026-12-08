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
# # 03 Recording fingerprints
#
# **Question this notebook answers:** Why does the random window split score so
# high, mechanically, and is the effect the same for every class?
#
# **Consumes:** `data/processed/vnat_analysis.parquet` (notebook 01).
#
# **Produces:** `reports/results_03.json`,
# `reports/figures/neighbour_distance_by_protocol.png`,
# `reports/figures/recording_identification.png`.
#
# **Runtime:** About three minutes, most of it in the adversarial-validation
# fits.
#
# ---
#
# Notebook 02 established the condition: under the paper's split, nearly every
# test window comes from a recording that is also in training. That is only a
# problem if windows of one recording resemble each other more than they
# resemble other recordings of the same application, that is, if recordings
# have **fingerprints**. Three measurements test that directly, each without
# training the classifier the project is evaluating:
#
# 1. **Nearest neighbours.** How far is each test window from the closest
#    training window, and whose window is it?
# 2. **Recording identification.** Can a window's own recording be named from
#    its features?
# 3. **Adversarial validation.** Can a model tell the test windows from the
#    training windows at all?

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.config import CLASSES, N_TRIALS, PATHS, SEED
from etaudit.fingerprints import adversarial_auc, capture_identification, neighbour_table
from etaudit.models import feature_columns
from etaudit.plotting import CLASS_COLOURS, CLASS_LABELS, PROTOCOL_COLOURS, set_style
from etaudit.prepare import ANALYSIS_PARQUET
from etaudit.reporting import write_results
from etaudit.splits import GROUP_COLUMN, RANDOM_PROTOCOLS, split_test_mask

set_style()
analysis = pd.read_parquet(ANALYSIS_PARQUET)
features = feature_columns(analysis)
X = analysis[features].to_numpy(dtype=float)
results: dict = {}

# %% [markdown]
# ## 1. Where is each test window's nearest training window?
#
# For every test window, find the closest training window in the 125-feature
# space (Euclidean, on features standardised with training-set statistics
# only), and record whether it comes from the same connection, the same
# recording and the same class. This uses the same ten splits per protocol that
# notebooks 02 and 04 score models on.
#
# The `same_class` column is worth noticing on its own: it is the accuracy of
# the simplest possible classifier, "copy the label of the nearest training
# window".

# %%
neighbours = neighbour_table(analysis, features, N_TRIALS, SEED)
by_class = (
    neighbours.groupby(["category", "protocol"])
    .agg(
        median_distance=("distance", "median"),
        same_connection=("same_connection", "mean"),
        same_capture=("same_capture", "mean"),
        nearest_neighbour_accuracy=("same_class", "mean"),
    )
    .reindex(
        pd.MultiIndex.from_product(
            [CLASSES, [str(p) for p in RANDOM_PROTOCOLS]], names=["category", "protocol"]
        )
    )
)
results["neighbours_by_class"] = {
    f"{c}|{p}": row for (c, p), row in by_class.to_dict(orient="index").items()
}
by_class.round(3)

# %% [markdown]
# The classes behave very differently. Under the window split, the nearest
# training window of a C2 or VoIP test window usually comes from its own
# recording, and for VoIP from its own connection. Hold the recording out and
# C2 and Streaming test windows land much farther from anything in training,
# and the nearest-neighbour accuracy for those two classes falls the most.
# Chat barely moves: its nearest neighbour is almost never from its own
# recording, under any split. VoIP's connection and capture rows describe the
# same six groups (one connection per recording) drawn by different random
# splits, so their difference is split-to-split noise on six groups, not a
# real distinction.

# %%
distance = by_class.reset_index().pivot_table(
    index="category", columns="protocol", values="median_distance"
)
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(CLASSES))
width = 0.26
for i, protocol in enumerate(RANDOM_PROTOCOLS):
    ax.bar(
        x + (i - 1) * width,
        distance.loc[list(CLASSES), str(protocol)],
        width=width,
        color=PROTOCOL_COLOURS[str(protocol)],
        label=f"{protocol} split",
    )
ax.set_xticks(x, [CLASS_LABELS[c] for c in CLASSES])
ax.set_ylabel("median distance to nearest\ntraining window (standardised)")
ax.set_ylim(0, distance.to_numpy().max() * 1.2)
ax.legend(loc="upper center", ncol=3)
ax.set_title("Held-out recordings sit far from training, except Chat's", loc="left")
fig.tight_layout()
fig.savefig(PATHS.figures / "neighbour_distance_by_protocol.png", dpi=200)

# %% [markdown]
# ## 2. Can a window's recording be named from its features?
#
# Within each class, recordings with at least 20 windows are split at random by
# window, and each test window is assigned the recording of its nearest
# training window. The baseline is the best a model could do if it knew the
# class perfectly and nothing about recordings: always guess the class's
# largest recording. Identification far above that baseline is a recording
# fingerprint.

# %%
identification = capture_identification(X, analysis[["conn_id", "file_name", "category"]], SEED)
identification = identification.reindex(list(CLASSES))
results["recording_identification"] = identification.to_dict(orient="index")
identification.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(CLASSES))
ax.bar(
    x - 0.2,
    identification["nearest_neighbour_identifies"],
    width=0.4,
    color=[CLASS_COLOURS[c] for c in CLASSES],
    label="nearest training window is from the same recording",
)
ax.bar(
    x + 0.2,
    identification["class_known_baseline"],
    width=0.4,
    color="#B0B7C0",
    label="baseline: guess the class's largest recording",
)
ax.set_xticks(
    x,
    [f"{CLASS_LABELS[c]}\n({int(n)} recordings)" for c, n in identification["recordings"].items()],
)
ax.set_ylabel("share of test windows")
ax.set_ylim(0, 1)
ax.legend(loc="upper right", fontsize=8)
ax.set_title("C2, Streaming and VoIP recordings have fingerprints; Chat's do not", loc="left")
fig.tight_layout()
fig.savefig(PATHS.figures / "recording_identification.png", dpi=200)

# %% [markdown]
# ## 3. Adversarial validation
#
# Label each window by which side of the split it is on, and train a model to
# predict that label with five-fold cross-validation. Under a random split the
# two sides are drawn from the same population, so the AUC should be close to
# 0.5. Under a split that holds out recordings, a high AUC says the test set is
# genuinely new traffic, which is what a deployed model faces. Three splits per
# protocol keep the runtime reasonable; the spread is reported.

# %%
adversarial = []
for protocol in RANDOM_PROTOCOLS:
    column = GROUP_COLUMN.get(protocol)
    groups = None if column is None else analysis[column]
    for t in range(3):
        test = split_test_mask(analysis["category"], groups, np.random.default_rng([SEED, t]))
        adversarial.append(
            {"protocol": str(protocol), "trial": t, "auc": adversarial_auc(X, test, SEED + t)}
        )
adversarial = pd.DataFrame(adversarial)
adversarial_summary = adversarial.groupby("protocol", sort=False)["auc"].agg(["mean", "min", "max"])
results["adversarial_auc"] = adversarial_summary.to_dict(orient="index")
adversarial_summary.round(3)

# %% [markdown]
# Under the window split, the model cannot tell test from training: they are the
# same recordings. Under the connection and capture splits it can, well above
# chance: held-out sessions and recordings are recognisably different traffic.
# A score measured on the window split therefore never sees the shift that a
# deployed model has to handle.
#
# ## Leakage audit
#
# | Check | Result | Status |
# |---|---|---|
# | Scaler fitted on test rows | `nearest_neighbour_audit` fits the standardiser on training rows only; a unit test pins this | Clean |
# | Same splits as the models | `neighbour_table` uses `default_rng([SEED, t])`, the generator `run_protocol` uses, so neighbours describe the exact test sets that are scored | Clean |
# | Identification split | Stratified by recording, so every recording is on both sides; that is intended here, since the question is whether a seen recording can be recognised | Clean, by design |
# | Capture-file identification (project check) | The features identify the recording far above the class-known baseline for C2, Streaming and VoIP, slightly above it for File Transfer, and not at all for Chat | **Finding**: recordings of three classes have strong fingerprints, so the window split rewards recognising them |
# | Adversarial validation | Near 0.5 under the window split, well above it under grouped splits | The window split hides a real distribution shift |
#
# No new modelling decisions were made in this notebook, so no ADR is needed.

# %%
write_results("03", results)

# %% [markdown]
# ## Finding
#
# Recordings have fingerprints, but not evenly:
#
# - **Strong for C2, Streaming and VoIP.** A window's own recording can be
#   named from its features far more often than the class alone would allow,
#   and once the recording is held out, C2 and Streaming test windows sit much
#   farther from anything in training. For these classes the random window
#   split largely measures recognition of recordings already seen.
# - **Weak for File Transfer.** Identification is only slightly above its
#   baseline: the transfers look alike whichever recording they come from.
# - **None for Chat.** Its bot-generated recordings are interchangeable, so for
#   Chat the window split and an honest split should give nearly the same
#   answer.
#
# This makes a specific prediction for notebook 04: holding out recordings
# should cost little for Chat and File Transfer, and most for C2 and
# Streaming, the two classes whose nearest-neighbour accuracy already falls
# furthest here. Because Chat is 70% of the windows, micro-F1 will understate
# that cost and macro-F1 will show it.
#
# **Next:** `04_the_gap` measures the gap directly: the fixed LightGBM from
# notebook 02, scored under all three protocols with group-bootstrap intervals.
