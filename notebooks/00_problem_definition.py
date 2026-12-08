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
# # 00 Problem definition
#
# **Question this notebook answers:** What is the unit of prediction, and what
# does "traffic the model has not seen" mean for it?
#
# **Consumes:** Nothing from the dataset. This notebook is argument, not
# computation; the toy splits below use the same split code as every later
# notebook.
#
# **Produces:** `reports/figures/split_protocols.png`, the picture every later
# result refers to.
#
# **Runtime:** A few seconds.
#
# ---
#
# Jorgensen et al. (2024) classify VPN-encrypted traffic into five application
# categories (Command & Control, Chat, File Transfer, Streaming, VoIP) and
# report a micro-F1 of 0.982 on the MIT Lincoln Laboratory VNAT dataset. The
# model never sees a payload, a port or an IP address: only packet sizes,
# directions and timing. That is a strong result for a hard problem, and the
# question here is not whether the model is good. It is **what the 0.982 is
# a measurement of.**
#
# Answering that needs four things pinned down first.

# %% [markdown]
# ## The units, from smallest to largest
#
# | Unit | What it is | How many in VNAT |
# |---|---|---|
# | **Window** | 40.96 seconds of one connection's packets (4,096 bins of 0.01 s), kept if it has at least 20 packets. The paper's unit of prediction: one label per window | 15,093 released |
# | **Connection** | One bidirectional flow (a five-tuple) inside a capture. Produces one window, or hundreds | 33,711 |
# | **Capture file** | One recording session: a person or a script running one application, captured with `tcpdump` | 165 |
# | **Application** | SSH, RDP, Skype chat, SFTP, rsync, SCP, YouTube, Netflix, Vimeo, Zoiper VoIP | 10 |
# | **Class** | The paper's five categories, one or more applications each | 5 |
#
# Each unit contains the ones above it in the table. The counts come from the
# dataset card (`docs/data/vnat.md`); notebook 01 recomputes them.

# %% [markdown]
# ## What a deployed classifier actually faces
#
# A classifier deployed on a network does not see more windows from the
# sessions it was trained on. It sees **new connections**, from **new
# recording sessions**: a different user, a different day, a different video,
# a different file being copied. So the honest test set is made of whole
# groups the model never trained on.
#
# There are three natural ways to choose a test set, and they differ only in
# what is held out *together*:
#
# 1. **Window (the paper's protocol).** Windows are sampled at random. Two
#    neighbouring windows from the same connection, which look almost
#    identical, routinely land on opposite sides of the split.
# 2. **Connection.** Whole connections are held out, so no session contributes
#    to both sides. But other connections from the same recording can still be
#    in training.
# 3. **Capture file.** Whole recordings are held out. This is the closest of
#    the three to deployment, and the strictest.
#
# The picture below applies the project's own split code
# (`etaudit.splits.split_test_mask`) to a toy dataset of two capture files,
# three connections each, four windows per connection, and colours each
# window by the side it lands on.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.config import PATHS, SEED
from etaudit.plotting import PALETTE, draw_protocol, set_style
from etaudit.splits import Protocol, assert_groups_disjoint, split_test_mask

set_style()
PATHS.ensure()

# Toy layout: capture c, connection k, window w. One class, so the split is
# stratified trivially and only the grouping differs between protocols.
toy = pd.DataFrame(
    [(c, f"c{c}k{k}", w) for c in range(2) for k in range(3) for w in range(4)],
    columns=["capture", "connection", "window"],
)
toy["label"] = "one_class"
GROUPS = {Protocol.WINDOW: None, Protocol.CONNECTION: "connection", Protocol.CAPTURE: "capture"}

masks = {}
for protocol, column in GROUPS.items():
    groups = None if column is None else toy[column]
    # Half the toy data is held out so every panel shows both colours clearly;
    # real splits use TEST_FRACTION (20%).
    mask = split_test_mask(toy["label"], groups, np.random.default_rng(SEED), test_fraction=0.5)
    if groups is not None:
        assert_groups_disjoint(groups, mask)
    masks[protocol] = mask.reshape(2, 3, 4)

# %% [markdown]
# Under the window protocol, most connections have windows on both sides: the
# model is tested on sessions it trained on. Under the connection protocol, no
# session is split, but both recordings are on both sides. Only the capture
# protocol tests on a recording the model has never seen.

# %%
titles = {
    Protocol.WINDOW: "Window split: sessions straddle the split",
    Protocol.CONNECTION: "Connection split: sessions whole, recordings shared",
    Protocol.CAPTURE: "Capture split: the test recording is unseen",
}
fig, axes = plt.subplots(1, 3, figsize=(13, 2.9))
for ax, protocol in zip(axes, GROUPS, strict=True):
    draw_protocol(ax, masks[protocol], titles[protocol])
handles = [
    plt.Rectangle((0, 0), 1, 1, color=PALETTE["train"], label="train window"),
    plt.Rectangle((0, 0), 1, 1, color=PALETTE["test"], label="test window"),
    plt.Rectangle((0, 0), 1, 1, fill=False, ls="--", ec="#6B7280", label="connection"),
    plt.Rectangle((0, 0), 1, 1, fill=False, ec=PALETTE["reference_line"], label="capture file"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
fig.suptitle(
    "Holding out half the windows asks three different questions", x=0.01, ha="left", y=1.04
)
fig.tight_layout()
fig.savefig(PATHS.figures / "split_protocols.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## What gets measured
#
# - **Micro-F1** (equal to accuracy for one label per window) is the paper's
#   headline, so every protocol reports it for comparison.
# - **Macro-F1** and **per-class recall** are reported beside it, always.
#   Chat is about 70% of the windows, so micro-F1 can stay high while a small
#   class such as VoIP or File Transfer fails.
# - Every protocol is repeated over ten stratified splits, the same number of
#   runs the paper averages over, and grouped splits assert in code that no
#   group is on both sides.
#
# ## Finding
#
# The paper's 0.982 answers the question "how well does the model recognise
# more windows from sessions it has trained on?" A deployed model is asked a
# different question: "what application is this new connection, from a
# recording it has never seen?" The rest of the project measures the distance
# between the two answers.
#
# **Next:** `01_sessions_behind_the_windows` recovers which connection and
# capture file each released window came from (the feature table does not
# say), and counts how many independent sessions actually stand behind each
# class.
