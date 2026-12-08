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
# # 05 Models under honest splits
#
# **Question this notebook answers:** Notebook 04 held one model fixed and
# found that unseen recordings cost it about a tenth of its macro-F1. Is that a
# weakness of LightGBM on summary features, or of the task? Which model
# families hold up on recordings they have never seen?
#
# **Consumes:** `data/processed/vnat_analysis.parquet` and
# `data/processed/vnat_sequences.npz` (both built by `etaudit prepare`).
#
# **Produces:** `reports/results_05.json`, `reports/figures/models_gap.png`,
# `reports/figures/recall_by_model.png`, and MLflow runs in the experiment
# `05_models`.
#
# **Runtime:** About 45 minutes on two CPU cores (80 model fits, most of the
# time in the prototypical network's 20,000 training episodes per fit).
#
# ---
#
# Four model families, each fitted on the same ten capture-protocol splits and
# the same ten random-window splits as notebook 04:
#
# | Model | Reads | Why it is here |
# |---|---|---|
# | LightGBM | the 125 released features | notebook 04's model, the reference |
# | Prototypical network | the 125 released features | the paper's own model, reimplemented from its description |
# | Same network, softmax | the 125 released features | the paper's embedding network trained the ordinary way, to separate the architecture from the episodic training |
# | Packet-sequence CNN | the first 128 packets of each window | a model that never sees the released features |
#
# None is tuned (ADR-0009, ADR-0012). A fifth row, the average of LightGBM's
# and the CNN's predicted probabilities, asks whether the two views of a
# window, summary statistics and raw packets, fail on different recordings.
# It is computed from stored predictions, with fixed equal weights, so it adds
# no fitting and nothing chosen on test data.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.config import CLASSES, N_TRIALS, PATHS, SEED
from etaudit.evaluation import score
from etaudit.experiment import run_protocol, summarise
from etaudit.intervals import paired_group_bootstrap, percentile_interval
from etaudit.models import feature_columns, make_lgbm
from etaudit.neural import FeatureMLP, PacketSequenceCNN, PrototypicalNetwork
from etaudit.plotting import CLASS_LABELS, MODEL_COLOURS, MODEL_LABELS, set_style
from etaudit.prepare import ANALYSIS_PARQUET, build_sequences
from etaudit.reporting import write_results
from etaudit.sequences import SEQUENCE_LENGTH
from etaudit.splits import Protocol

set_style()
analysis = pd.read_parquet(ANALYSIS_PARQUET)
features = feature_columns(analysis)
sequences = build_sequences()
N_BOOT = 1000
PROBA = [f"p_{k}" for k in range(len(CLASSES))]
(len(analysis), len(features), sequences.shape)

# %% [markdown]
# ## What the packet-sequence model sees
#
# Each window becomes its first 128 packets, three numbers per packet: size,
# direction relative to the connection's first packet, and the gap since the
# previous packet. `etaudit prepare` checks that every window's packet count
# matches the rebuilt window it came from, so a sequence row and a feature row
# always describe the same packets. Windows with more than 128 packets are
# truncated; the share of windows affected, by class, says how much of each
# window the CNN actually reads.

# %%
real_packets = (sequences[:, :, 1] != 0).sum(axis=1)
truncated = (
    pd.DataFrame({"category": analysis["category"], "truncated": real_packets == SEQUENCE_LENGTH})
    .groupby("category")["truncated"]
    .mean()
    .rename("share_truncated")
)
truncated.round(3)

# %% [markdown]
# ## Fit every model under both protocols
#
# `run_protocol` draws its splits from the analysis table alone, so every model
# is scored on exactly the same test windows in every trial; the paired
# bootstrap below checks that before comparing them. The capture protocol is
# the result; the window protocol is kept so each model's own gap can be
# measured.

# %%
MODELS = {
    "lightgbm": (make_lgbm, None),
    "prototypical": (PrototypicalNetwork, None),
    "mlp": (FeatureMLP, None),
    "packet_cnn": (PacketSequenceCNN, sequences),
}
PROTOCOLS = (Protocol.CAPTURE, Protocol.WINDOW)

runs = {}
for protocol in PROTOCOLS:
    for name, (factory, inputs) in MODELS.items():
        runs[(name, str(protocol))] = run_protocol(
            analysis,
            features,
            protocol,
            factory,
            inputs=inputs,
            model_name=name,
            mlflow_experiment="05_models",
        )

# %% [markdown]
# ## The combination
#
# Averaging two models' probabilities helps only if they are wrong on
# different windows. The average uses equal weights, fixed in advance.

# %%
predictions = {key: run.predictions for key, run in runs.items()}
for protocol in PROTOCOLS:
    a = predictions[("lightgbm", str(protocol))]
    b = predictions[("packet_cnn", str(protocol))]
    proba = (a[PROBA].to_numpy() + b[PROBA].to_numpy()) / 2
    predictions[("features+packets", str(protocol))] = a.assign(
        y_pred=proba.argmax(axis=1), **dict(zip(PROBA, proba.T, strict=True))
    )
model_names = [*MODELS, "features+packets"]

# %% [markdown]
# ## Scores, per split
#
# Mean and standard deviation over the ten splits. Log loss is included
# because notebook 06 will lean on these models' probabilities.

# %%
rows = []
for (name, protocol), pred in predictions.items():
    for trial, part in pred.groupby("trial"):
        metrics = score(
            part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part[PROBA].to_numpy(), CLASSES
        )
        rows.append({"model": name, "protocol": protocol, "trial": trial, **metrics})
per_trial = pd.DataFrame(rows)
summary = per_trial.drop(columns="trial").groupby(["protocol", "model"]).agg(["mean", "std"])
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary.loc["capture"].loc[model_names][
    ["micro_f1_mean", "micro_f1_std", "macro_f1_mean", "macro_f1_std", "log_loss_mean"]
].round(4)

# %%
summary.loc["window"].loc[model_names][["micro_f1_mean", "macro_f1_mean", "log_loss_mean"]].round(4)

# %% [markdown]
# The LightGBM rows reproduce notebook 04 exactly, which confirms the splits
# and seeds are the same ones.

# %%
assert np.isclose(
    summary.loc[("capture", "lightgbm"), "macro_f1_mean"],
    runs[("lightgbm", "capture")].trials["macro_f1"].mean(),
)
summarise(runs[("lightgbm", "capture")])[["micro_f1_mean", "macro_f1_mean"]].round(4)

# %% [markdown]
# ## Intervals, paired across models
#
# Within a protocol every model was tested on the same recordings, so the
# comparison is paired: each bootstrap resample draws one set of capture files
# (ADR-0011) and rescores every model on it. A difference between two models
# then reflects the models, not which recordings happened to be drawn. Each
# model's gap between protocols is a difference of independent resamples, as
# in notebook 04, because the two protocols test on different windows.

# %%
groups = analysis["file_name"]
boot = {
    str(protocol): paired_group_bootstrap(
        {name: predictions[(name, str(protocol))] for name in model_names},
        groups,
        len(CLASSES),
        N_BOOT,
        np.random.default_rng([SEED, 5, i]),
    )
    for i, protocol in enumerate(PROTOCOLS)
}
wide = {
    p: {m: b.pivot_table(index="draw", columns="model", values=m) for m in ("micro_f1", "macro_f1")}
    for p, b in boot.items()
}

table = []
for name in model_names:
    for metric in ("micro_f1", "macro_f1"):
        cap = wide["capture"][metric][name]
        win = wide["window"][metric][name]
        vs_lgbm = cap - wide["capture"][metric]["lightgbm"]
        gap = win - cap
        table.append(
            {
                "model": name,
                "metric": metric,
                "capture": summary.loc[("capture", name), f"{metric}_mean"],
                "capture_ci": percentile_interval(cap),
                "window": summary.loc[("window", name), f"{metric}_mean"],
                "gap": summary.loc[("window", name), f"{metric}_mean"]
                - summary.loc[("capture", name), f"{metric}_mean"],
                "gap_ci": percentile_interval(gap),
                "vs_lightgbm": summary.loc[("capture", name), f"{metric}_mean"]
                - summary.loc[("capture", "lightgbm"), f"{metric}_mean"],
                "vs_lightgbm_ci": percentile_interval(vs_lgbm),
            }
        )
comparison = pd.DataFrame(table)
comparison.round(3)

# %% [markdown]
# ## Does the protocol change which model looks best?
#
# Model selection is usually done on the evaluation a team already has. If
# that evaluation is the paper's random window split, the ranking it produces
# is the one that gets acted on. Rank the four single models by macro-F1 under
# each protocol.

# %%
macro = comparison[comparison["metric"] == "macro_f1"].set_index("model").loc[list(MODELS)]
ranking = pd.DataFrame(
    {
        "window_macro_f1": macro["window"],
        "window_rank": macro["window"].rank(ascending=False).astype(int),
        "capture_macro_f1": macro["capture"],
        "capture_rank": macro["capture"].rank(ascending=False).astype(int),
    }
).sort_values("window_rank")
ranking.round(3)

# %% [markdown]
# ## The chart
#
# Each line runs from a model's score on random windows (open circle) to its
# score on unseen recordings (filled circle, with its 95% interval). The
# length of the line is that model's gap.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
y = np.arange(len(model_names))[::-1]
for ax, metric, label in zip(
    axes, ("micro_f1", "macro_f1"), ("Micro-F1 (accuracy)", "Macro-F1"), strict=True
):
    rows = comparison[comparison["metric"] == metric].set_index("model").loc[model_names]
    for yi, (name, row) in zip(y, rows.iterrows(), strict=True):
        colour = MODEL_COLOURS[name]
        ax.plot([row["capture"], row["window"]], [yi, yi], color=colour, lw=1.5)
        ax.scatter(row["window"], yi, facecolor="white", edgecolor=colour, s=40, zorder=3)
        lo, hi = row["capture_ci"]
        ax.plot([lo, hi], [yi, yi], color=colour, lw=4, alpha=0.35, solid_capstyle="butt")
        ax.scatter(row["capture"], yi, color=colour, s=40, zorder=3)
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_xlim(0.75, 1.005)
axes[0].set_yticks(y, [MODEL_LABELS[m] for m in model_names])
fig.supxlabel("score: open circle = random windows, filled = unseen recordings with 95% interval")


def _ordinal(rank: int, total: int) -> str:
    return "last" if rank == total else ["first", "second", "third"][rank - 1]


window_best = ranking.index[0]
capture_best = ranking["capture_rank"].idxmin()
fig.suptitle(
    f"{MODEL_LABELS[window_best]} ranks first on random windows and "
    f"{_ordinal(ranking.loc[window_best, 'capture_rank'], len(ranking))} on unseen recordings; "
    f"{MODEL_LABELS[capture_best]} ranks first there",
    x=0.01,
    ha="left",
    fontweight="bold",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(PATHS.figures / "models_gap.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## Per class, on unseen recordings
#
# Recall per class under the capture protocol, mean over the ten splits.

# %%
recall = (
    summary.loc["capture"]
    .loc[model_names, [f"recall_{c}_mean" for c in CLASSES]]
    .rename(columns=lambda c: c.removeprefix("recall_").removesuffix("_mean"))
)
recall.round(3)

# %%
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(CLASSES))
width = 0.16
for i, name in enumerate(model_names):
    ax.bar(
        x + (i - (len(model_names) - 1) / 2) * width,
        recall.loc[name],
        width=width,
        color=MODEL_COLOURS[name],
        label=MODEL_LABELS[name],
    )
ax.set_xticks(x, [CLASS_LABELS[c] for c in CLASSES])
ax.set_ylabel("recall on unseen recordings (mean over splits)")
ax.set_ylim(0, 1.08)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
lift = recall.loc["packet_cnn"] - recall.loc["lightgbm"]
lifted = lift.idxmax()
ax.set_title(
    f"Reading packets lifts {CLASS_LABELS[lifted]} recall from "
    f"{recall.loc['lightgbm', lifted]:.2f} to {recall.loc['packet_cnn', lifted]:.2f}; "
    f"no other class moves more than {lift.drop(lifted).abs().max():.2f}",
    loc="left",
)
fig.tight_layout()
fig.savefig(PATHS.figures / "recall_by_model.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## C2 by application
#
# Notebook 04 found SSH and RDP both fail on unseen recordings under LightGBM,
# in different directions. Does any other family read either one better?

# %%
app_rows = []
for name in model_names:
    pred = predictions[(name, "capture")]
    apps = analysis["app"].to_numpy()[pred["row"]]
    cats = analysis["category"].to_numpy()[pred["row"]]
    correct = (pred["y_true"] == pred["y_pred"]).to_numpy()
    for app in sorted(set(apps[cats == "C2"])):
        mask = apps == app
        app_rows.append({"model": name, "app": app, "recall": correct[mask].mean()})
c2_apps = pd.DataFrame(app_rows).pivot_table(index="model", columns="app", values="recall")
c2_apps.loc[model_names].round(3)

# %% [markdown]
# ## Do the two views fail on the same recordings?
#
# For each test recording (pooled over splits), the share of its windows each
# model gets right. If LightGBM and the CNN fail on different recordings, the
# correlation between their per-recording accuracies is low and averaging can
# help; if it is high, they share the same blind spots.

# %%
per_recording = {}
for name in ("lightgbm", "packet_cnn"):
    pred = predictions[(name, "capture")]
    per_recording[name] = (
        pred.assign(file=groups.to_numpy()[pred["row"]], correct=pred["y_true"] == pred["y_pred"])
        .groupby(["trial", "file"])["correct"]
        .mean()
    )
per_recording = pd.DataFrame(per_recording)
agreement = {
    "recordings": len(per_recording),
    "spearman": per_recording.corr(method="spearman").iloc[0, 1],
    "both_below_half": float(((per_recording < 0.5).all(axis=1)).mean()),
    "only_lightgbm_below_half": float(
        ((per_recording["lightgbm"] < 0.5) & (per_recording["packet_cnn"] >= 0.5)).mean()
    ),
    "only_cnn_below_half": float(
        ((per_recording["packet_cnn"] < 0.5) & (per_recording["lightgbm"] >= 0.5)).mean()
    ),
}
pd.Series(agreement).round(3)

# %% [markdown]
# ## Leakage audit
#
# | Check | Result | Status |
# |---|---|---|
# | Split | Every model used `run_protocol`'s capture splits, which assert group disjointness after every split; the paired bootstrap verifies all models share identical test sets | Clean |
# | Scaling | Each network's feature scaler (and the CNN's channel statistics) is fitted inside `fit`, on training rows only | Clean |
# | Tuning | No model is tuned; every setting is fixed in `etaudit.neural` before any result (ADR-0012) | Clean |
# | Combination | Equal weights fixed in advance, so nothing is chosen on test data | Clean |
# | Sequence inputs | Built from the same rebuilt windows as the features, with packet counts checked row by row | Clean |
# | Prototypes | Prototypes and the embedding come from training windows only | Clean |

# %%
results = {
    "n_trials": N_TRIALS,
    "n_boot": N_BOOT,
    "sequence_length": SEQUENCE_LENGTH,
    "share_truncated_by_class": truncated.to_dict(),
    "summary": {f"{p}|{m}": row for (p, m), row in summary.to_dict(orient="index").items()},
    "comparison": comparison.to_dict(orient="records"),
    "macro_f1_ranking": ranking.to_dict(orient="index"),
    "capture_recall_by_class": recall.to_dict(orient="index"),
    "capture_c2_recall_by_application": c2_apps.to_dict(orient="index"),
    "lightgbm_vs_cnn_per_recording": agreement,
}
write_results("05", results)

# %% [markdown]
# ## Finding
#
# The gap belongs to the task, but its size and the ranking of models depend
# on the evaluation. These numbers are copied from the cells above
# (`comparison`, `ranking`, `recall`, `c2_apps`, `agreement`, `summary`).
#
# - **Every model has a gap; none closes it.** Macro-F1 falls between random
#   windows and unseen recordings for every family: by 0.114 for LightGBM,
#   0.088 for the prototypical network, 0.085 for the same network trained
#   with softmax, and 0.045 (95% interval 0.028 to 0.056) for the
#   packet-sequence CNN.
# - **The protocol reverses the ranking.** On random windows LightGBM is the
#   best single model (macro-F1 0.990) and the CNN third (0.981); the four
#   models span 0.010. On unseen recordings the CNN is first (0.936, interval
#   0.925 to 0.952) and LightGBM last (0.876). The CNN beats LightGBM by 0.060
#   macro-F1, paired interval 0.023 to 0.109. A team selecting a model on the
#   paper's protocol would pick the one that generalises worst.
# - **The paper's model helps a little, and not because of episodic
#   training.** The prototypical network beats LightGBM by 0.024 macro-F1, but
#   the paired interval includes zero (-0.015 to 0.073). The same network
#   trained as an ordinary softmax classifier reaches 0.895 against the
#   prototypical network's 0.900, so the embedding network, not the episodic
#   training, carries most of what it adds.
# - **Packets rescue C2.** The CNN's C2 recall on unseen recordings is 0.931
#   against LightGBM's 0.752, and unseen SSH sessions go from 0.707 to 0.939.
#   No other class moves by more than 0.05. The CNN reads only each window's
#   first 128 packets, which truncates 99% of VoIP and 81% of File Transfer
#   windows, so the opening packets of a window carry most of what
#   generalises.
# - **Combining the two views does not help.** Averaging LightGBM's and the
#   CNN's probabilities gives 0.928, below the CNN alone. Their per-recording
#   accuracies correlate (Spearman 0.74), and LightGBM alone fails on 4.2% of
#   test recordings where the CNN alone fails on 1.4%, so the average mostly
#   imports LightGBM's errors.
# - **The CNN is also the better-calibrated model on new recordings.** Its
#   log loss under the capture protocol is 0.144, against 0.360 for LightGBM
#   and 0.451 for the prototypical network.
#
# Caveats: no model is tuned (ADR-0012), so a tuning budget given to every
# family could narrow these differences; and the ranking on random windows
# rests on differences of about 0.01, which that protocol cannot resolve in
# any case. ADR-0009 asked to be revisited if another family closed most of
# the gap; the CNN's gap is less than half of LightGBM's, so notebook 04's
# numbers stand as a protocol comparison, not as the best achievable score.
#
# **Next:** `06_knowing_when_it_does_not_know` holds out whole applications
# and asks whether these models' confidence, and the paper's relative
# Mahalanobis score on the prototypical embedding, flag traffic from an
# application they have never seen.
