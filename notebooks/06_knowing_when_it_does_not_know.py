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
# # 06 Knowing when it does not know
#
# **Question this notebook answers:** The paper's second claim is that its
# model flags traffic it was not trained on: a relative Mahalanobis score on
# the prototypical network's embedding, converted to a p-value against
# held-out calibration windows. Does that hold for an application the model
# has never seen, and does the p-value mean what it says when the known
# traffic also comes from new recordings?
#
# **Consumes:** `data/processed/vnat_analysis.parquet` and
# `data/processed/vnat_sequences.npz`.
#
# **Produces:** `reports/results_06.json`,
# `reports/figures/ood_detection.png`,
# `reports/figures/calibration_promise.png`.
#
# **Runtime:** About 50 minutes on two CPU cores (99 model fits; the
# prototypical network's 20,000 episodes dominate).
#
# ---
#
# Each of the ten applications is held out in turn, entirely, and then the
# whole C2 class. For each, three random splits of the remaining applications
# assign every window one role (`etaudit.ood.ood_roles`, ADR-0013):
#
# | Role | What it is | Used for |
# |---|---|---|
# | `fit` | most windows of the known applications | training |
# | `window_cal` | random windows withheld from the training recordings | calibration as the paper's random split provides it |
# | `recording_cal` | whole recordings withheld from training | calibration from recordings the model has not seen |
# | `id_test` | further whole recordings of known applications | should **not** be flagged |
# | `ood` | every window of the held-out application | should be flagged, at least when its class is new |
#
# Three models: the prototypical network (which supplies the paper's
# Mahalanobis scores), the packet-sequence CNN (notebook 05's best on unseen
# recordings) and LightGBM. Every model sees identical roles in every
# condition.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.config import CLASSES, PATHS
from etaudit.models import feature_columns, make_lgbm
from etaudit.neural import PacketSequenceCNN, PrototypicalNetwork
from etaudit.ood import (
    OodModel,
    cached_leave_one_app_out,
    calibrated_flag_rates,
    conformal_table,
    detection_table,
)
from etaudit.plotting import CLASS_COLOURS, PALETTE, set_style
from etaudit.prepare import ANALYSIS_PARQUET, build_sequences
from etaudit.reporting import write_results

set_style()
analysis = pd.read_parquet(ANALYSIS_PARQUET)
features = feature_columns(analysis)
X = analysis[features].to_numpy(dtype=float)
sequences = build_sequences()
N_OOD_TRIALS = 3
LEVEL = 0.05
ALPHA = 0.10

# %% [markdown]
# ## Which held-out applications leave a new class behind?
#
# Holding out an application does two different things depending on its
# class. If another application of the same class stays in training (SSH
# while RDP stays), the held-out traffic is a new application of a *known*
# class, and the most useful behaviour is arguably to classify it correctly
# rather than flag it. If it was the class's only application (Chat, VoIP),
# the class itself is new and every window should be flagged. The two cases
# are reported separately throughout.
#
# Chat and VoIP are the only classes with one application, so holding out
# single applications gives just two new-class cases. A third holds out C2
# whole, RDP and SSH together (`rdp+ssh`). It is listed last so the ten
# single-application conditions keep the same splits.

# %%
apps = (
    analysis.groupby("app")
    .agg(
        category=("category", "first"),
        windows=("category", "size"),
        recordings=("file_name", "nunique"),
    )
    .sort_values(["category", "app"])
)
apps["class_still_known"] = apps["category"].map(analysis.groupby("category")["app"].nunique()) > 1
apps["case"] = np.where(apps["class_still_known"], "new application", "new class")
c2 = analysis[analysis["category"] == "C2"]
apps.loc["rdp+ssh"] = pd.Series(
    {
        "category": "C2",
        "windows": len(c2),
        "recordings": c2["file_name"].nunique(),
        "class_still_known": False,
        "case": "new class",
    }
)
apps

# %% [markdown]
# ## Run every condition
#
# Eleven hold-outs (ten applications and the whole C2 class) times three
# splits, three models each. The table shows
# the average number of windows in each role per split. The run takes about
# an hour, so its results are cached in `data/interim/ood_results.parquet`
# with a key that changes whenever the settings, the data or the code behind
# the models, roles or splits change (`etaudit.ood.cache_key`);
# `.\make.ps1 clean` removes it.

# %%
models = [
    OodModel("prototypical", PrototypicalNetwork, X, has_embedding=True),
    OodModel("packet_cnn", PacketSequenceCNN, sequences),
    OodModel("lightgbm", make_lgbm, X),
]
results = cached_leave_one_app_out(
    analysis,
    models,
    PATHS.interim / "ood_results.parquet",
    apps=list(apps.index),
    n_trials=N_OOD_TRIALS,
)
results["case"] = results["app"].map(apps["case"])
one_model = results[results["model"] == models[0].name]
roles_per_split = (
    one_model.pivot_table(index="app", columns="role", values="row", aggfunc="count") / N_OOD_TRIALS
)
roles_per_split.round(0)

# %% [markdown]
# ## Sanity check: accuracy on unseen recordings of known applications
#
# Before asking whether the models know what they do not know, check that
# they still know what they do. Accuracy (micro-F1) on `id_test`, per
# condition, should sit near notebook 05's capture-protocol numbers, a little
# lower because each model trains on fewer windows here.

# %%
id_test = results[results["role"] == "id_test"]
id_accuracy = (
    id_test.assign(correct=id_test["y_true"] == id_test["y_pred"])
    .groupby(["model", "app", "trial"])["correct"]
    .mean()
    .groupby("model")
    .agg(["mean", "min", "max"])
)
id_accuracy.round(3)

# %% [markdown]
# ## A new application of a known class: classified or missed?
#
# For held-out applications whose class is still known, the share of their
# windows each model assigns to the right class. This is generalisation to a
# new application, the step beyond notebook 05's new recordings.

# %%
new_app = results[(results["role"] == "ood") & (results["case"] == "new application")]
own_class = new_app.assign(correct=new_app["y_true"] == new_app["y_pred"]).pivot_table(
    index="app", columns="model", values="correct", aggfunc="mean"
)
own_class.insert(0, "class", apps.loc[own_class.index, "category"])
own_class.round(3)

# %% [markdown]
# And when the class itself is new, every prediction is wrong by
# construction. Which known class absorbs the new traffic, and how confident
# is the model when it does? Mean maximum probability on the held-out
# application is shown beside the same quantity on `id_test`.

# %%
new_class = results[results["case"] == "new class"]
absorbed = (
    new_class[new_class["role"] == "ood"]
    .assign(predicted=lambda f: np.array(CLASSES)[f["y_pred"]])
    .pivot_table(index=["app", "model"], columns="predicted", values="row", aggfunc="count")
    .fillna(0)
)
absorbed = absorbed.div(absorbed.sum(axis=1), axis=0)
confidence = new_class.pivot_table(
    index=["app", "model"], columns="role", values="msp", aggfunc="mean"
)[["ood", "id_test"]].add_prefix("mean_max_probability_")
absorbed.join(confidence).round(3)

# %% [markdown]
# ## Separating the held-out application from new recordings of known ones
#
# Threshold-free first: AUROC of each score, with the held-out application's
# windows as positives and `id_test` windows as negatives. 0.5 is chance. The
# negatives are recordings the model has never seen, which is what the
# detector would face in deployment; scoring against windows from training
# recordings would flatter every score for the reason notebook 03 showed.
#
# Scores: one minus the maximum softmax probability (MSP) for every model, and
# for the prototypical network the Mahalanobis distance to the nearest class
# in its embedding and the paper's relative Mahalanobis distance.

# %%
detection = detection_table(results)
detection["detector"] = detection["model"] + " / " + detection["score"]
detection["case"] = detection["app"].map(apps["case"])
DETECTORS = [
    "prototypical / rmd",
    "prototypical / md",
    "prototypical / msp",
    "packet_cnn / msp",
    "lightgbm / msp",
]
DETECTOR_LABELS = {
    "prototypical / rmd": "Prototypical, relative Mahalanobis (paper)",
    "prototypical / md": "Prototypical, Mahalanobis",
    "prototypical / msp": "Prototypical, max probability",
    "packet_cnn / msp": "Packet CNN, max probability",
    "lightgbm / msp": "LightGBM, max probability",
}
auroc = detection.pivot_table(index="app", columns="detector", values="auroc")[DETECTORS]
auroc.insert(0, "case", apps.loc[auroc.index, "case"])
auroc.round(3)

# %%
auroc_by_case = detection.pivot_table(
    index="detector", columns="case", values=["auroc", "fpr_at_95tpr"], aggfunc="mean"
).loc[DETECTORS]
auroc_by_case.round(3)

# %% [markdown]
# ## The detection chart

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
order = list(apps.sort_values(["case", "category"]).index)
x = np.arange(len(order))
width = 0.16
tones = ["#111827", "#4B5563", "#9CA3AF", "#6B4F2A", "#C2410C"]
for i, (det, tone) in enumerate(zip(DETECTORS, tones, strict=True)):
    ax.bar(
        x + (i - 2) * width,
        auroc.loc[order, det],
        width=width,
        color=tone,
        label=DETECTOR_LABELS[det],
    )
ax.axhline(0.5, ls="--", lw=1, color=PALETTE["reference_line"], label="chance")
ax.set_xticks(
    x,
    [f"{a}\n(new class)" if apps.loc[a, "case"] == "new class" else a for a in order],
    fontsize=8,
)
for tick, app in zip(ax.get_xticklabels(), order, strict=True):
    tick.set_color(CLASS_COLOURS[apps.loc[app, "category"]])
ax.set_ylabel("AUROC, held-out app vs unseen known recordings")
ax.set_ylim(0, 1.05)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42), fontsize=8)
paper = "prototypical / rmd"
by_case = auroc_by_case["auroc"]
plain = "prototypical / md"
ax.set_title(
    f"Plain Mahalanobis beats the paper's relative version on new classes "
    f"({by_case.loc[plain, 'new class']:.2f} vs {by_case.loc[paper, 'new class']:.2f}) "
    f"and new applications ({by_case.loc[plain, 'new application']:.2f} vs "
    f"{by_case.loc[paper, 'new application']:.2f})",
    loc="left",
)
fig.tight_layout()
fig.savefig(PATHS.figures / "ood_detection.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## What a 5% threshold promises, and what it delivers
#
# The paper turns each score into a p-value against calibration data and
# flags a window when p is at most 0.05. Under exchangeability that flags 5%
# of in-distribution traffic. Here the p-values are conformal (ADR-0013) and
# computed twice per condition: against `window_cal` (random windows from the
# training recordings, which a random split provides) and against
# `recording_cal` (whole unseen recordings). The false-alarm rate is measured
# on `id_test`, new recordings of known applications.

# %%
flags = calibrated_flag_rates(results, LEVEL)
flags["detector"] = flags["model"] + " / " + flags["score"]
flags["case"] = flags["app"].map(apps["case"])
false_alarm = flags.pivot_table(
    index="detector", columns="calibration", values="false_alarm", aggfunc=["mean", "min", "max"]
).loc[DETECTORS]
false_alarm.round(3)

# %%
detection_rate = flags.pivot_table(
    index="detector", columns=["calibration", "case"], values="detection", aggfunc="mean"
).loc[DETECTORS]
detection_rate.round(3)

# %% [markdown]
# ## Conformal prediction sets
#
# The same question for prediction sets: split-conformal sets targeting 90%
# coverage, calibrated on either set, with coverage measured on unseen
# recordings of known applications. On the held-out application, an empty
# set means the model rules out every class it knows, which is itself a flag.

# %%
conformal = conformal_table(results, ALPHA)
conformal["case"] = conformal["app"].map(apps["case"])
coverage = conformal.pivot_table(
    index="model", columns="calibration", values=["coverage", "set_size"], aggfunc="mean"
)
coverage.round(3)

# %%
ood_sets = conformal.pivot_table(
    index=["model", "calibration"],
    columns="case",
    values=["ood_empty", "ood_set_size"],
    aggfunc="mean",
)
ood_sets.round(3)

# %% [markdown]
# ## The calibration chart
#
# Left: the share of new known-application recordings each detector flags at
# p <= 0.05 (the promise is 5%). Right: the coverage of 90% prediction sets on
# the same recordings. Each pair of bars is one method calibrated two ways.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [5, 3]})
cal_colours = {"window_cal": "#86B6EF", "recording_cal": "#0D366B"}
cal_labels = {
    "window_cal": "calibrated on random windows",
    "recording_cal": "calibrated on unseen recordings",
}
ax = axes[0]
x = np.arange(len(DETECTORS))
for j, cal in enumerate(("window_cal", "recording_cal")):
    ax.bar(
        x + (j - 0.5) * 0.38,
        false_alarm[("mean", cal)],
        width=0.38,
        color=cal_colours[cal],
        label=cal_labels[cal],
    )
ax.axhline(LEVEL, ls="--", lw=1, color=PALETTE["reference_line"], label="promised 5%")
ax.set_xticks(x, [DETECTOR_LABELS[d].replace(", ", ",\n") for d in DETECTORS], fontsize=7)
ax.set_ylabel("share of new known recordings flagged")
ax.set_title("False alarms at p <= 0.05", loc="left", fontsize=10)
ax.legend(loc="upper left", fontsize=8)
ax = axes[1]
model_order = ["prototypical", "packet_cnn", "lightgbm"]
x = np.arange(len(model_order))
for j, cal in enumerate(("window_cal", "recording_cal")):
    ax.bar(
        x + (j - 0.5) * 0.38,
        coverage.loc[model_order, ("coverage", cal)],
        width=0.38,
        color=cal_colours[cal],
    )
ax.axhline(1 - ALPHA, ls="--", lw=1, color=PALETTE["reference_line"], label="promised 90%")
ax.legend(loc="lower right", fontsize=8)
ax.set_xticks(x, ["Prototypical", "Packet CNN", "LightGBM"], fontsize=8)
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("coverage on new known recordings")
ax.set_title("Coverage of 90% prediction sets", loc="left", fontsize=10)
window_alarms = false_alarm[("mean", "window_cal")]
fig.suptitle(
    f"Calibrated on random windows, a 5% threshold flags {window_alarms.min():.0%} to "
    f"{window_alarms.max():.0%} of new known recordings",
    x=0.01,
    ha="left",
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(PATHS.figures / "calibration_promise.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## Leakage audit
#
# | Check | Result | Status |
# |---|---|---|
# | Held-out application | Every window of it is `ood`; none is in training or calibration | Clean |
# | Recording disjointness | `ood_roles` asserts that `id_test` and `recording_cal` share no recording with the fitted windows | Clean |
# | `window_cal` | Shares recordings with training **by design**, to reproduce what a random split provides; it is labelled as the uncorrected calibration wherever it appears | Intentional |
# | Mahalanobis reference | Class means and covariances come from `fit` windows only | Clean |
# | Detection negatives | `id_test` recordings are unseen, so AUROC is not flattered by recording fingerprints | Clean |
# | Same data for every model | All models in a condition share one role assignment | Clean |

# %%
results_out = {
    "n_trials_per_app": N_OOD_TRIALS,
    "level": LEVEL,
    "alpha": ALPHA,
    "apps": apps.to_dict(orient="index"),
    "id_test_micro_f1": id_accuracy.to_dict(orient="index"),
    "new_class_absorbed_by": {
        f"{a}|{m}": row for (a, m), row in absorbed.join(confidence).to_dict(orient="index").items()
    },
    "new_application_recognised_as_own_class": own_class.drop(columns="class").to_dict(
        orient="index"
    ),
    "auroc_by_app": auroc.drop(columns="case").to_dict(orient="index"),
    "detection_by_case": {
        f"{d}|{m}|{c}": float(v) for d, row in auroc_by_case.iterrows() for (m, c), v in row.items()
    },
    "false_alarm": {
        f"{d}|{s}|{c}": float(v) for d, row in false_alarm.iterrows() for (s, c), v in row.items()
    },
    "detection_rate": {
        f"{d}|{c}|{k}": float(v)
        for d, row in detection_rate.iterrows()
        for (c, k), v in row.items()
    },
    "conformal_coverage": {
        f"{m}|{s}|{c}": float(v) for m, row in coverage.iterrows() for (s, c), v in row.items()
    },
    "conformal_ood": {
        f"{m}|{c}|{s}|{k}": float(v)
        for (m, c), row in ood_sets.iterrows()
        for (s, k), v in row.items()
    },
}
write_results("06", results_out)

# %% [markdown]
# ## Finding
#
# The uncertainty layer inherits the same leak as the accuracy numbers, and
# even calibrated honestly it does not catch new traffic reliably. These
# numbers are copied from the cells above (`id_accuracy`, `own_class`,
# `absorbed`, `auroc`, `auroc_by_case`, `false_alarm`, `detection_rate`,
# `coverage`).
#
# - **Known applications are still recognised.** Accuracy on new recordings of
#   known applications averages 0.884 to 0.903 across the three models, close
#   to notebook 05.
# - **A new application of a known class is mostly not recognised as that
#   class.** Trained on RDP alone, no model calls more than 0.13 of SSH
#   windows C2, and the reverse is worse. New streaming services land in
#   Streaming 0.56 to 0.86 of the time, new file-transfer tools 0.32 to 0.92.
#   In VNAT, knowing a class mostly means knowing its applications.
# - **A new class is absorbed, often confidently.** With Chat held out, all
#   three models call most unseen Chat windows C2 (97% for LightGBM and the
#   CNN), with mean maximum probability 0.99 to 1.00, higher than the CNN's
#   0.87 on known traffic; the CNN's AUROC for unseen Chat is 0.04, worse than
#   chance. With C2 held out whole, the new traffic is spread across Chat, File
#   Transfer and Streaming, and confidence drops (0.88 to 0.98 against 0.97 to
#   1.00 on known traffic), so every score detects it better (AUROC 0.65 to
#   0.91).
# - **The paper's score does not earn its extra term.** Relative Mahalanobis
#   averages AUROC 0.66 on the three new classes and 0.57 on new applications
#   of known classes. Plain Mahalanobis on the same embedding beats it on both
#   (0.71 and 0.81), and on the whole-C2 hold-out the paper's score reaches
#   0.66 against 0.91 for LightGBM's maximum probability. At a threshold
#   catching 95% of new-class windows, it flags 73% of new known recordings.
# - **Calibrating on random windows breaks the promise.** A p <= 0.05
#   threshold calibrated on windows from training recordings flags 11% to 20%
#   of new known recordings on average across the five detectors, and up to
#   38% in a single condition. Calibrated on unseen recordings, the same
#   detectors flag 6.1% to 6.7%. Conformal sets built for 90% coverage
#   deliver 0.60 to 0.69 with window calibration and 0.86 to 0.87 with
#   recording calibration: much closer, still short, because windows of one recording
#   are correlated and recordings differ.
# - **Honestly calibrated, detection is weak.** At p <= 0.05 calibrated on
#   recordings, the paper's score flags 19% of new-class windows and 14% of
#   new-application windows. Window calibration appears to catch more (33% of
#   new-class windows) only because it also flags known traffic more than
#   twice as often as promised.
#
# Caveats: three new-class conditions and three splits per hold-out, so
# per-application numbers are noisy (ADR-0013). Holding out Chat removes 70%
# of the data and is a different regime from the others.
#
# **Next:** `07_robustness` asks which of these models survive packet padding
# and timing jitter, still on unseen recordings.
