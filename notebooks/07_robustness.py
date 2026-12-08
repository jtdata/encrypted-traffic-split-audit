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
# # 07 Robustness
#
# **Question this notebook answers:** The paper padded every packet to 1500
# bytes, retrained, and reported "a marginal drop" (micro-F1 0.982 to 0.971)
# on its random window split. Does that hold on unseen recordings? And what
# happens when traffic changes *after* a model is deployed: padding switched
# on, or timing jitter from a different network path, which the paper did not
# test?
#
# **Consumes:** `data/processed/vnat_analysis.parquet` and, on first run, the
# raw packets (about 6 GB of memory) to build
# `data/processed/vnat_perturbed.npz`.
#
# **Produces:** `reports/results_07.json`, `reports/figures/robustness.png`.
#
# **Runtime:** About 40 minutes on two CPU cores, plus about 15 minutes the
# first time to recompute features for every perturbation.
#
# ---
#
# Testing perturbations needs the features recomputed from perturbed packets,
# and the release ships features without the code that made them.
# `etaudit.features` reimplements them (ADR-0014); the first section checks
# that reimplementation against the released values before anything relies on
# it.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.config import CLASSES, PATHS
from etaudit.experiment import run_protocol
from etaudit.models import feature_columns, make_lgbm
from etaudit.neural import PacketSequenceCNN, PrototypicalNetwork
from etaudit.plotting import MODEL_COLOURS, MODEL_LABELS, set_style
from etaudit.prepare import ANALYSIS_PARQUET, build_sequences
from etaudit.reporting import write_results
from etaudit.robustness import PERTURBATIONS, build_perturbed_inputs, run_shift
from etaudit.splits import Protocol

set_style()
analysis = pd.read_parquet(ANALYSIS_PARQUET)
features = feature_columns(analysis)
inputs = build_perturbed_inputs(features)
released = analysis[features].to_numpy(dtype=float)
recomputed = inputs["clean"]["features"].astype(float)
[p.name for p in PERTURBATIONS]

# %% [markdown]
# ## Does the reimplementation reproduce the released features?
#
# Per feature, the share of windows where the recomputed value matches the
# released one to within 0.1% (relative, with an absolute floor of 0.001), and
# the median absolute difference. The released values are stored as 32-bit
# floats, so exact equality is not expected.

# %%
tolerance = 1e-3 * np.maximum(1.0, np.abs(released))
agree = np.abs(recomputed - released) <= tolerance
agreement = pd.DataFrame(
    {
        "share_matching": agree.mean(axis=0),
        "median_abs_diff": np.median(np.abs(recomputed - released), axis=0),
    },
    index=features,
)
family = agreement.index.str.replace(r"_\d+$", "", regex=True).str.replace(
    r"^(in|out|flow)_", "", regex=True
)
by_family = agreement.groupby(family)["share_matching"].agg(["min", "mean"])
by_family.sort_values("min").round(4)

# %%
window_agree = agree.all(axis=1).mean()
reimplementation = {
    "features_matching_99pct_of_windows": int((agreement["share_matching"] >= 0.99).sum()),
    "n_features": len(features),
    "windows_matching_every_feature": float(window_agree),
    "worst_feature": agreement["share_matching"].idxmin(),
    "worst_feature_share": float(agreement["share_matching"].min()),
}
pd.Series(reimplementation)

# %% [markdown]
# The clean packet sequences must also be the ones notebook 05 used.

# %%
assert np.array_equal(inputs["clean"]["sequences"], build_sequences())

# %% [markdown]
# And a model trained on the recomputed features should score like one
# trained on the released features, on the same splits. If it does, the
# perturbation results below speak for the paper's feature set.

# %%
lgbm_released = run_protocol(analysis, features, Protocol.CAPTURE, make_lgbm)
lgbm_recomputed = run_protocol(analysis, features, Protocol.CAPTURE, make_lgbm, inputs=recomputed)
sanity = pd.DataFrame(
    {
        "released": lgbm_released.trials[["micro_f1", "macro_f1"]].mean(),
        "recomputed": lgbm_recomputed.trials[["micro_f1", "macro_f1"]].mean(),
    }
)
sanity.round(4)

# %% [markdown]
# ## The paper's padding test, under both protocols
#
# The paper's procedure: set every packet to 1500 bytes before computing
# features, then train and test as usual. Retraining means the model never
# sees real sizes. Run here for LightGBM under the random window split (the
# paper's setting) and the capture split, and for the packet CNN under the
# capture split. Ten splits each, the same splits as everywhere else.

# %%
padded_X = inputs["padded_1500"]["features"].astype(float)
retrained = {
    ("lightgbm", "window", "clean"): run_protocol(
        analysis, features, Protocol.WINDOW, make_lgbm, inputs=recomputed
    ),
    ("lightgbm", "window", "padded_1500"): run_protocol(
        analysis, features, Protocol.WINDOW, make_lgbm, inputs=padded_X
    ),
    ("lightgbm", "capture", "clean"): lgbm_recomputed,
    ("lightgbm", "capture", "padded_1500"): run_protocol(
        analysis, features, Protocol.CAPTURE, make_lgbm, inputs=padded_X
    ),
    ("packet_cnn", "capture", "padded_1500"): run_protocol(
        analysis,
        features,
        Protocol.CAPTURE,
        PacketSequenceCNN,
        inputs=inputs["padded_1500"]["sequences"],
    ),
}
padding_rows = []
for (model, protocol, condition), result in retrained.items():
    for metric in ("micro_f1", "macro_f1"):
        values = result.trials[metric]
        padding_rows.append(
            {
                "model": model,
                "protocol": protocol,
                "condition": condition,
                "metric": metric,
                "mean": values.mean(),
                "std": values.std(),
            }
        )
padding = pd.DataFrame(padding_rows)
padding.pivot_table(
    index=["model", "protocol", "metric"], columns="condition", values=["mean", "std"]
).round(4)

# %% [markdown]
# ## Traffic that changes after deployment
#
# Now each model is trained once per split on clean traffic and the *same*
# test windows are scored clean, padded, and with three levels of timing
# jitter (each packet delayed by up to 1, 10 or 50 ms, order preserved).
# This is the situation a deployed classifier meets when a VPN turns padding
# on or traffic takes a noisier path. Capture protocol throughout; the clean
# condition reproduces each model's notebook 05 score.

# %%
conditions = [p.name for p in PERTURBATIONS]
feature_inputs = {c: inputs[c]["features"].astype(float) for c in conditions}
sequence_inputs = {c: inputs[c]["sequences"] for c in conditions}
shift = pd.concat(
    [
        run_shift(analysis, Protocol.CAPTURE, make_lgbm, recomputed, feature_inputs).assign(
            model="lightgbm"
        ),
        run_shift(
            analysis, Protocol.CAPTURE, PrototypicalNetwork, recomputed, feature_inputs
        ).assign(model="prototypical"),
        run_shift(
            analysis,
            Protocol.CAPTURE,
            PacketSequenceCNN,
            sequence_inputs["clean"],
            sequence_inputs,
        ).assign(model="packet_cnn"),
    ],
    ignore_index=True,
)
shift_models = ["lightgbm", "prototypical", "packet_cnn"]
shift_summary = shift.pivot_table(
    index="model", columns="condition", values="macro_f1", aggfunc="mean"
).loc[shift_models, conditions]
shift_summary.round(3)

# %% [markdown]
# The drop from clean for each condition, paired by split (the same model and
# test windows in each pair), with the smallest and largest drop over the ten
# splits.

# %%
clean = shift[shift["condition"] == "clean"].set_index(["model", "trial"])["macro_f1"]
drops = shift[shift["condition"] != "clean"].assign(
    drop=lambda f: (
        clean.loc[list(zip(f["model"], f["trial"], strict=True))].to_numpy()
        - f["macro_f1"].to_numpy()
    )
)
drop_summary = drops.pivot_table(
    index="model", columns="condition", values="drop", aggfunc=["mean", "min", "max"]
).loc[shift_models]
drop_summary.round(3)

# %% [markdown]
# Per class, where does padding hurt the models trained without it? Recall
# under the capture protocol, mean over splits.

# %%
recall_cols = [f"recall_{c}" for c in CLASSES]
shift_recall = (
    shift[shift["condition"].isin(["clean", "padded_1500"])]
    .groupby(["model", "condition"])[recall_cols]
    .mean()
    .rename(columns=lambda c: c.removeprefix("recall_"))
)
shift_recall.round(3)

# %% [markdown]
# ## The chart

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [2, 3]})
ax = axes[0]
macro = padding[padding["metric"] == "macro_f1"].set_index(["model", "protocol", "condition"])[
    "mean"
]
cnn_clean = shift[(shift["model"] == "packet_cnn") & (shift["condition"] == "clean")][
    "macro_f1"
].mean()
retrained_bars = pd.DataFrame(
    {
        "clean": [
            macro[("lightgbm", "window", "clean")],
            macro[("lightgbm", "capture", "clean")],
            cnn_clean,
        ],
        "padded_1500": [
            macro[("lightgbm", "window", "padded_1500")],
            macro[("lightgbm", "capture", "padded_1500")],
            macro[("packet_cnn", "capture", "padded_1500")],
        ],
    },
    index=["LightGBM,\nrandom windows", "LightGBM,\nunseen recordings", "CNN,\nunseen recordings"],
)
x = np.arange(len(retrained_bars))
for j, (cond, tone) in enumerate((("clean", "#9CA3AF"), ("padded_1500", "#111827"))):
    ax.bar(
        x + (j - 0.5) * 0.38,
        retrained_bars[cond],
        width=0.38,
        color=tone,
        label="trained and tested " + cond.replace("_", " "),
    )
ax.set_xticks(x, retrained_bars.index, fontsize=8)
ax.set_ylim(0.5, 1.08)
ax.set_ylabel("macro-F1")
ax.set_title("Retrained on padded traffic (the paper's test)", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="upper right", ncol=1)
ax = axes[1]
line_conditions = ["clean", "jitter_1ms", "jitter_10ms", "jitter_50ms"]
xs = np.arange(len(line_conditions))
pad_x = len(line_conditions) + 0.6
for model in shift_models:
    colour = MODEL_COLOURS[model]
    ax.plot(
        xs,
        shift_summary.loc[model, line_conditions],
        marker="o",
        color=colour,
        label=MODEL_LABELS[model],
    )
    ax.scatter(pad_x, shift_summary.loc[model, "padded_1500"], color=colour, marker="s", zorder=3)
ax.set_xticks(
    [*xs, pad_x],
    ["clean", "jitter\n1 ms", "jitter\n10 ms", "jitter\n50 ms", "padded\n1500 B"],
    fontsize=8,
)
ax.axvline((xs[-1] + pad_x) / 2, color="#D1D5DB", lw=1)
ax.set_ylabel("macro-F1 on unseen recordings")
ax.set_title("Trained clean, tested on changed traffic", loc="left", fontsize=10)
ax.legend(fontsize=8, loc="lower left")
mean_drop = drops.groupby(["model", "condition"])["drop"].mean()
pad_drop = mean_drop.xs("padded_1500", level="condition")
fig.suptitle(
    f"Padding costs little if the model is retrained on it; switched on after training, "
    f"it costs {pad_drop.min():.2f} to {pad_drop.max():.2f} macro-F1",
    x=0.01,
    ha="left",
    fontweight="bold",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(PATHS.figures / "robustness.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## Leakage audit
#
# | Check | Result | Status |
# |---|---|---|
# | Splits | Every run uses `trial_test_mask`, the same capture or window splits as notebooks 04 and 05, with group disjointness asserted | Clean |
# | Perturbations | Applied per window, independently of labels and splits; jitter draws are seeded | Clean |
# | Reimplemented features | Checked against the released values above; nothing is fitted in computing them | Clean |
# | Shift evaluation | Models see only clean training windows; perturbed inputs are used for test windows only | Clean |

# %%
write_results(
    "07",
    {
        "reimplementation": reimplementation,
        "agreement_by_family": by_family.to_dict(orient="index"),
        "sanity_capture": sanity.to_dict(),
        "padding_retrained": padding.to_dict(orient="records"),
        "shift_macro_f1": shift_summary.to_dict(orient="index"),
        "shift_drop": {
            f"{m}|{s}|{c}": float(v)
            for m, row in drop_summary.iterrows()
            for (s, c), v in row.items()
        },
        "shift_recall": {
            f"{m}|{c}": row for (m, c), row in shift_recall.to_dict(orient="index").items()
        },
    },
)

# %% [markdown]
# ## Finding
#
# The paper's padding claim survives the honest split, but only for a model
# retrained on padded traffic; a deployed model meeting padding it was not
# trained on loses a quarter to a third of its macro-F1. These numbers are
# copied from the cells above (`reimplementation`, `sanity`, `padding`,
# `shift_summary`, `drop_summary`, `shift_recall`).
#
# - **The reimplementation holds.** 100 of the 125 features match the released
#   values on at least 99% of windows and every feature on at least 98%; 94% of
#   windows match on all 125 at once. LightGBM scores 0.881 macro-F1 on the
#   recomputed features against 0.876 on the released ones, same splits.
# - **Retrained, padding costs little on either protocol.** Under the paper's
#   random window split, padding every packet to 1500 bytes moves LightGBM
#   from 0.996 to 0.994 micro-F1 (the paper reports 0.982 to 0.971 for its own
#   model). On unseen recordings it moves macro-F1 from 0.881 to 0.862, well
#   inside the split-to-split spread (standard deviation 0.06 to 0.07), and the
#   CNN from 0.936 to 0.926. Timing carries most of what these models use, and
#   the paper's conclusion that padding alone offers little protection holds
#   against an observer who retrains.
# - **Switched on after training, padding is the largest shock tested.**
#   Trained on clean traffic and tested on the same windows padded, macro-F1
#   falls by 0.20 for LightGBM (to 0.680), 0.22 for the CNN (to 0.718) and
#   0.33 for the paper's prototypical network (to 0.578). C2 collapses for the
#   feature models (LightGBM recall 0.765 to 0.228); the CNN loses most on C2
#   (0.931 to 0.533) and VoIP (0.971 to 0.604).
# - **Timing jitter costs much less.** Up to 10 ms of per-packet delay costs at
#   most 0.027 macro-F1 on average; up to 50 ms costs 0.034 for the
#   prototypical network, 0.035 for the CNN and 0.068 for LightGBM. LightGBM is
#   also the least stable: with 1 ms of jitter its drop ranges from -0.051 to
#   0.086 across splits.
# - **The CNN stays ahead.** It has the best score clean, under every jitter
#   level and under shifted padding, though by only 0.038 over LightGBM there.
#
# Caveats: drops are means over ten splits with wide per-split ranges
# (`drop_summary`); padding to a constant 1500 bytes is the extreme case, and
# real padding schemes (block padding, random padding) leave some size
# information. The reimplemented features differ slightly from the released
# ones (ADR-0014), so clean scores here differ slightly from notebooks 04 and
# 05.
#
# **Next:** `08_generalisation` takes the protocol comparison to CESNET's real
# ISP traffic and a temporal split.
