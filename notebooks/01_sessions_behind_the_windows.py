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
# # 01 The sessions behind the windows
#
# **Question this notebook answers:** How many independent sessions stand
# behind the 15,093 released windows, and can each window be traced back to
# its connection and capture file?
#
# **Consumes:** `data/raw/vnat/` (both VNAT dataframes, fetched by
# `.\make.ps1 data`).
#
# **Produces:** `data/processed/vnat_analysis.parquet` (released features plus
# connection, capture file, application and VPN flag for every linked window),
# `reports/results_01.json`, `reports/figures/sessions_behind_windows.png`.
#
# **Runtime:** About two minutes the first time, which reads the 1 GB distilled
# dataframe (about 6 GB of RAM). Seconds afterwards, from the cache.
#
# ---
#
# The released feature table has one row per window and a label, but nothing
# that says which connection or recording the window came from. Without that,
# the only split anyone can run is the paper's random one. This notebook
# recovers the identity, checks the recovery against a column it was not
# matched on, and then counts what the identity reveals.

# %%
import matplotlib.pyplot as plt
import numpy as np

from etaudit.census import group_census, link_coverage
from etaudit.config import CLASSES, PATHS
from etaudit.io import load_features
from etaudit.plotting import CLASS_COLOURS, set_style
from etaudit.prepare import alignment_coverage, build_analysis_table, build_links, build_windows
from etaudit.reporting import write_results

set_style()
PATHS.ensure()
results: dict = {}

features = load_features()
results["released_rows"] = len(features)
results["released_rows_by_class"] = features["labels"].astype(str).value_counts().to_dict()
features["labels"].astype(str).value_counts()

# %% [markdown]
# ## Step 1: does the row order give the identity away?
#
# If the released rows followed connections in order, consecutive rows would
# share a label in long runs. Count how often the label changes from one row to
# the next.

# %%
labels = features["labels"].astype(str).to_numpy()
results["label_changes_between_consecutive_rows"] = int((labels[1:] != labels[:-1]).sum())
print(
    f"label changes between consecutive rows: {results['label_changes_between_consecutive_rows']:,}"
)

# %% [markdown]
# It changes thousands of times, so the order is shuffled and carries no
# session information. Identity has to be rebuilt from the raw connections.
#
# ## Step 2: rebuild the windows, and choose where they start
#
# The paper cuts each connection into 40.96-second windows but does not say
# where the first window starts. Three choices are plausible: the start of the
# capture file, the start of each connection, or Unix time zero. The right one
# is the one that reproduces the released rows, so each is tried and the
# released rows whose class and packet counts (in either direction) appear
# among the rebuilt windows are counted.

# %%
alignments = alignment_coverage(features)
results["alignment_coverage"] = alignments.set_index("alignment")["share_of_released"].to_dict()
alignments

# %% [markdown]
# Counting from the start of the capture file reproduces the most rows, so it
# is the alignment used throughout (`etaudit.windows`, ADR-0008).
#
# ## Step 3: link every released row to one rebuilt window
#
# Packet counts alone collide too often, so each released row is matched to a
# window on the packet count in each direction, the largest gap between packets
# (to four decimal places) and the class. Rows that tie on every key are paired
# by their mean gap between packets. Each window is used at most once, and a
# row with no exact partner is left unlinked rather than guessed
# (`etaudit.linkage`).

# %%
windows = build_windows()
links = build_links(features, windows)
coverage = link_coverage(features, links)
results["linked_rows"] = int(coverage.loc["ALL", "linked"])
results["linked_share"] = float(coverage.loc["ALL", "linked_share"])
results["linked_share_by_class"] = coverage["linked_share"].drop("ALL").to_dict()
coverage.style.format({"linked_share": "{:.1%}"})

# %% [markdown]
# ## Step 4: check the links against a column they were not matched on
#
# The mean gap between packets was used only to break ties, so for almost every
# link it is an independent check: if the right window was found, the rebuilt
# mean gap should equal the released one to floating-point precision.

# %%
agree = links["iat_mean_abs_diff"] < 1e-4
results["independent_check_share"] = float(agree.mean())
results["links_in_swapped_orientation"] = int((links["orientation"] == "swapped").sum())
print(f"links whose mean inter-arrival time also agrees: {agree.mean():.2%}")
print(
    f"links that needed the swapped direction convention: {results['links_in_swapped_orientation']}"
)

# %% [markdown]
# Nearly every link agrees on a value it was not matched on, so the recovered
# identities can be trusted. The unlinked rows are dropped from the analysis
# population (their share by class is in the Step 3 table), and every later
# notebook works on the same linked population.
#
# ## Step 5: the census
#
# With identity recovered, count the independent units behind each class.

# %%
analysis = build_analysis_table()
census = group_census(analysis)
results["census"] = census.to_dict(orient="index")
census.style.format(
    {
        "median_windows_per_connection": "{:.0f}",
        "top_connection_share": "{:.1%}",
        "top_capture_share": "{:.1%}",
    }
)

# %% [markdown]
# The chart puts the three counts side by side on a log scale. The gap between
# the window bar and the other two is how much a window count overstates the
# number of independent observations.

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(CLASSES))
for offset, column, alpha in (
    (-0.27, "windows", 1.0),
    (0, "connections", 0.6),
    (0.27, "capture_files", 0.3),
):
    values = census.loc[list(CLASSES), column]
    bars = ax.bar(
        x + offset, values, width=0.26, color=[CLASS_COLOURS[c] for c in CLASSES], alpha=alpha
    )
    ax.bar_label(bars, labels=[f"{int(v):,}" for v in values], fontsize=7, padding=2)
ax.set_yscale("log")
ax.set_xticks(x, ["C2", "Chat", "File Transfer", "Streaming", "VoIP"])
ax.set_ylabel("count (log scale)")
ax.text(
    0.99,
    0.97,
    "bars per class: windows | connections | capture files",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=8,
)
voip = census.loc["VOIP"]
ax.set_title(
    f"VoIP's {int(voip['windows']):,} windows come from {int(voip['connections'])} sessions",
    loc="left",
)
fig.tight_layout()
fig.savefig(PATHS.figures / "sessions_behind_windows.png", dpi=200)

# %%
write_results("01", results)

# %% [markdown]
# ## Finding
#
# The windows are far from independent. Every class's windows come from orders
# of magnitude fewer connections, and fewer capture files still. VoIP is the
# extreme: all of its windows come from a handful of sessions, one per
# recording. Concentration is the other half of the picture: for C2, File
# Transfer and Streaming, roughly half of each class's windows come from a
# single capture file (`top_capture_share`). Two consequences follow for everything after this notebook:
#
# 1. A random window split puts windows from the same session on both sides,
#    which notebook 03 shows mechanically and notebook 04 measures.
# 2. Grouped results will be noisier for classes with few capture files. That
#    noise is real uncertainty about new recordings, not a defect of the
#    protocol, and it is reported rather than averaged away.
#
# **Next:** `02_paper_protocol` reproduces the paper's random window split on
# this linked population, deliberately and under a warning banner, so the
# uncorrected number is on the record before it is taken apart.
