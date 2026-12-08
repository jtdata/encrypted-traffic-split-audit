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
# # 08 Generalisation: real ISP traffic and time
#
# **Question this notebook answers:** VNAT is a lab dataset: a few people,
# scripted sessions, 162 recordings. Does the gap between a random split and an
# honest one also appear in real backbone traffic, and what happens as months
# pass after training?
#
# **Consumes:** CESNET-TLS-Year22, size XS (downloaded by `cesnet-datazoo` on
# first run, about 2.5 GB), sampled per month into
# `data/interim/cesnet_monthly_sample.parquet` (ADR-0015).
#
# **Produces:** `reports/results_08.json`, `reports/figures/cesnet_protocols.png`,
# `reports/figures/cesnet_drift.png`.
#
# **Runtime:** About 30 minutes on two CPU cores (nine model fits), plus about
# 10 minutes the first time to download and sample.
#
# ---
#
# CESNET-TLS-Year22 holds TLS flows from the CESNET2 backbone across 2022,
# labelled with one of 180 web services from the TLS server name. VNAT's
# recording becomes the **server** here: flows to one server address share its
# software, its certificate and its network path, the way windows of one
# recording share a session. The three protocols:
#
# | Protocol | Train | Test | VNAT counterpart |
# |---|---|---|---|
# | Random | 80% of April's flows | the other 20% | random windows |
# | Server | flows to 80% of April's servers | flows to the other servers | held-out recordings |
# | Temporal | the random protocol's model | every flow of every other month | latest recordings (notebook 04) |
#
# The dataset's authors note that the flow exporter changed in week 10 (7 to
# 13 March), shifting the packet sequences. April is the first full month
# after it; January is trained as well, only to show what crossing it does.
#
# The model is `PacketAndFlowCNN` (ADR-0016): notebook 05's packet CNN over the
# first 30 packets, plus the flow statistics and packet histograms CESNET
# ships. LightGBM, notebook 04's model, is not used here; ADR-0016 says why.

# %%
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etaudit.cesnet import (
    PACKET_COLUMNS,
    cached_runs,
    load_monthly_sample,
    model_inputs,
    run_month,
    score_present,
    server_bootstrap,
    stat_columns,
)
from etaudit.config import PATHS, SEED
from etaudit.neural import PacketAndFlowCNN
from etaudit.plotting import PALETTE, PROTOCOL_COLOURS, set_style
from etaudit.reporting import write_results

set_style()
sample = load_monthly_sample()
inputs = model_inputs(sample)
N_TRIALS = 3
N_BOOT = 200
(sample.shape, inputs.shape, len(stat_columns(sample)))

# %% [markdown]
# ## The sample
#
# Flows, services and server addresses per month, counted with DuckDB over the
# cached sample. April and January are sampled more heavily because models are
# trained on them.

# %%
con = duckdb.connect()
con.register("flows", sample[["APP", "DST_IP", "month"]])
monthly = con.sql(
    """
    SELECT month, count(*) AS flows, count(DISTINCT APP) AS services,
           count(DISTINCT DST_IP) AS servers
    FROM flows GROUP BY month ORDER BY month
    """
).df()
monthly

# %% [markdown]
# How exclusive are servers to services? A server address that carries
# several services (a shared CDN address) cannot identify any one of them.

# %%
server_services = con.sql(
    """
    SELECT n_services, count(*) AS servers, sum(n_flows) AS flows
    FROM (SELECT DST_IP, count(DISTINCT APP) AS n_services, count(*) AS n_flows
          FROM flows WHERE month = 4 GROUP BY DST_IP)
    GROUP BY n_services ORDER BY n_services
    """
).df()
server_services["share_of_flows"] = server_services["flows"] / server_services["flows"].sum()
server_services.head(6)

# %% [markdown]
# A stricter unit would be the server's network (its autonomous system). How
# concentrated are April's flows and services across networks? If a few
# networks carry most services, holding one out removes whole services rather
# than testing new servers of known ones.

# %%
con.register("asn_flows", sample.loc[sample["month"] == 4, ["APP", "DST_ASN"]])
asn = con.sql(
    """
    SELECT DST_ASN, count(*) AS flows, count(DISTINCT APP) AS services
    FROM asn_flows GROUP BY DST_ASN ORDER BY flows DESC
    """
).df()
asn["cumulative_flow_share"] = asn["flows"].cumsum() / asn["flows"].sum()
top_asns = asn.head(5)
services_in_top5 = sample.loc[
    (sample["month"] == 4) & sample["DST_ASN"].isin(top_asns["DST_ASN"]), "APP"
].nunique()
asn_summary = {
    "networks": len(asn),
    "top5_flow_share": float(top_asns["flows"].sum() / asn["flows"].sum()),
    "services_with_flows_in_top5": int(services_in_top5),
    "services": int(sample.loc[sample["month"] == 4, "APP"].nunique()),
}
asn_summary

# %%
top_asns

# %% [markdown]
# And how many flows in each later month go to a server April already saw?
# This is the overlap a model could exploit by memorising server behaviour.

# %%
overlap = con.sql(
    """
    WITH april AS (SELECT DISTINCT DST_IP FROM flows WHERE month = 4)
    SELECT month, avg(CASE WHEN DST_IP IN (SELECT DST_IP FROM april) THEN 1 ELSE 0 END)
           AS share_to_april_servers
    FROM flows WHERE month <> 4 GROUP BY month ORDER BY month
    """
).df()
overlap.round(3)

# %% [markdown]
# ## Fit
#
# Three trials each: April under the random and server protocols, and January
# under the random protocol (whose model is also scored on every other month).
# The fits take about 15 minutes, so the predictions are cached in
# `data/interim/cesnet_runs.parquet` under a key that changes with the code
# and settings behind them (`etaudit.cesnet.cached_runs`).

# %%
runs = cached_runs(
    sample,
    N_TRIALS,
    lambda: pd.concat(
        [
            run_month(sample, inputs, 4, "random", PacketAndFlowCNN, N_TRIALS),
            run_month(sample, inputs, 4, "server", PacketAndFlowCNN, N_TRIALS),
            run_month(sample, inputs, 1, "random", PacketAndFlowCNN, N_TRIALS),
        ],
        ignore_index=True,
    ),
)
runs.groupby(["train_month", "protocol"]).size()

# %% [markdown]
# Only services the model was trained on can be scored. The share of test
# flows dropped for that reason, per protocol:

# %%
unseen_service = runs.groupby(["train_month", "protocol"])["seen_service"].apply(
    lambda s: 1 - s.mean()
)
unseen_service.round(4)

# %%
scored = runs[runs["seen_service"]].copy()
servers = sample["DST_IP"].to_numpy()


def protocol_score(frame: pd.DataFrame, seed: int) -> dict:
    """Micro- and macro-F1 over all trials' test flows pooled, with a server-bootstrap interval.

    The point estimate pools the trials, as each bootstrap resample does, so
    the interval describes the same statistic.
    """
    boot = server_bootstrap(frame, servers, N_BOOT, np.random.default_rng([SEED, 8, seed]))
    micro, macro = score_present(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy())

    def interval(estimate: float, draws: pd.Series) -> tuple[float, float]:
        # Estimate plus or minus 1.96 bootstrap standard errors. Resampling
        # servers drops rare services from some resamples, which shifts the
        # resampled macro-F1 below the estimate, so percentile intervals here
        # can exclude the estimate itself; the spread of the resamples is
        # still a fair measure of server-to-server uncertainty.
        half = 1.96 * float(np.std(draws, ddof=1))
        return (estimate - half, estimate + half)

    return {
        "flows": len(frame) // frame["trial"].nunique(),
        "micro_f1": micro,
        "micro_ci": interval(micro, boot["micro_f1"]),
        "macro_f1": macro,
        "macro_ci": interval(macro, boot["macro_f1"]),
    }


# %% [markdown]
# ## The protocols on April
#
# Random and server protocols on April's held-out flows, and the temporal
# protocol on May (one month on) and December (eight months on). Scores pool
# the three trials' test flows; intervals are the estimate plus or minus 1.96
# standard errors from resampling servers within trials (ADR-0016).

# %%
april = scored[scored["train_month"] == 4]
cells = {
    "April, random split": april[april["protocol"] == "random"],
    "April, held-out servers": april[april["protocol"] == "server"],
    "May (one month on)": april[(april["protocol"] == "temporal") & (april["month"] == 5)],
    "December (eight months on)": april[(april["protocol"] == "temporal") & (april["month"] == 12)],
}
headline = pd.DataFrame(
    {name: protocol_score(frame, i) for i, (name, frame) in enumerate(cells.items())}
).T
headline

# %% [markdown]
# ## Is the random split rewarding memorised servers?
#
# Within the random protocol's test flows and the later months, accuracy on
# flows to servers the model trained on against flows to servers it never
# saw. If the gap between protocols comes from server memorisation, flows to
# seen servers should score far better.

# %%
april_random_like = april[april["protocol"].isin(["random", "temporal"])]
by_server = (
    april_random_like.assign(
        correct=april_random_like["y_true"] == april_random_like["y_pred"],
        period=np.where(
            april_random_like["protocol"] == "random", "April (held out)", "later months"
        ),
    )
    .query("month >= 4")
    .pivot_table(index="period", columns="seen_server", values="correct", aggfunc=["mean", "size"])
)
by_server.round(3)

# %% [markdown]
# ## Over the year
#
# Macro-F1 of the random-protocol models on every month, trained on April and
# on January. The server protocol's April score is drawn as a reference line.

# %%
drift_rows = []
for train_month in (1, 4):
    part = scored[(scored["train_month"] == train_month) & (scored["protocol"] != "server")]
    for month, frame in part.groupby("month"):
        per_trial = [
            score_present(p["y_true"].to_numpy(), p["y_pred"].to_numpy())
            for _, p in frame.groupby("trial")
        ]
        micro, macro = np.mean(per_trial, axis=0)
        drift_rows.append(
            {"train_month": train_month, "month": month, "micro_f1": micro, "macro_f1": macro}
        )
drift = pd.DataFrame(drift_rows)
drift.pivot_table(index="month", columns="train_month", values="macro_f1").round(3)

# %%
fig, ax = plt.subplots(figsize=(10, 4.3))
tones = {4: PROTOCOL_COLOURS["capture"], 1: "#9CA3AF"}
for train_month, label in ((4, "trained on April"), (1, "trained on January")):
    part = drift[drift["train_month"] == train_month]
    ax.plot(part["month"], part["macro_f1"], marker="o", color=tones[train_month], label=label)
server_macro = headline.loc["April, held-out servers", "macro_f1"]
ax.axhline(
    server_macro, ls="--", lw=1, color=PALETTE["reference_line"], label="April, held-out servers"
)
ax.axvspan(3.0, 3.4, color="#F3F4F6", zorder=0)
ax.text(3.2, ax.get_ylim()[0] + 0.01, "exporter\nchange", ha="center", va="bottom", fontsize=8)
ax.set_xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
)
ax.set_ylabel("macro-F1 (services seen in training)")
ax.legend(fontsize=8, loc="lower left")
apr = drift[drift["train_month"] == 4].set_index("month")["macro_f1"]
ax.set_title(
    f"Trained on April: {apr.loc[4]:.2f} on April's own held-out flows, "
    f"{apr.loc[12]:.2f} by December",
    loc="left",
)
fig.tight_layout()
fig.savefig(PATHS.figures / "cesnet_drift.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# January's model is scored across the exporter change. Which inputs moved?
# For each input column, the January and April means and the difference in
# units of the two months' pooled standard deviation, largest first.

# %%
columns = PACKET_COLUMNS + stat_columns(sample)
jan = sample.loc[sample["month"] == 1, columns]
apr_cols = sample.loc[sample["month"] == 4, columns]
pooled = np.sqrt((jan.var() + apr_cols.var()) / 2) + 1e-9
shift = pd.DataFrame(
    {
        "january_mean": jan.mean(),
        "april_mean": apr_cols.mean(),
        "shift_in_sd": (apr_cols.mean() - jan.mean()).abs() / pooled,
    }
).sort_values("shift_in_sd", ascending=False)
shift.head(8).round(3)

# %% [markdown]
# ## The protocol chart

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
names = list(headline.index)
y = np.arange(len(names))[::-1]
for yi, name in zip(y, names, strict=True):
    lo, hi = headline.loc[name, "macro_ci"]
    ax.plot([lo, hi], [yi, yi], color="#0D366B", lw=4, alpha=0.35, solid_capstyle="butt")
    ax.scatter(headline.loc[name, "macro_f1"], yi, color="#0D366B", zorder=3)
    ax.text(hi + 0.005, yi, f"{headline.loc[name, 'macro_f1']:.3f}", va="center", fontsize=8)
ax.set_yticks(y, names)
ax.set_xlabel("macro-F1, ±1.96 bootstrap standard errors (servers resampled)")
gap = (
    headline.loc["April, random split", "macro_f1"]
    - headline.loc["April, held-out servers", "macro_f1"]
)
ax.set_title(
    f"Holding out servers costs {gap:.2f} macro-F1 against a random split of the same month",
    loc="left",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(PATHS.figures / "cesnet_protocols.png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## Leakage audit
#
# | Check | Result | Status |
# |---|---|---|
# | Label source | `TLS_SNI` (the label's source), JA3, IP addresses and ports are never model inputs (`etaudit.cesnet.EXCLUDED`) | Clean |
# | Server split | `server_test_mask` raises if any server address is on both sides | Clean |
# | Temporal split | Models see one month; other months are test only | Clean |
# | Scaling | `PacketAndFlowCNN` fits its scalers on training flows only | Clean |
# | Exporter change | Training on April avoids it; January's curve shows it | Handled |
# | Sampling | Monthly samples drawn by DataZoo with fixed seeds; services absent from training are excluded from scoring, with the excluded share reported | Clean |

# %%
write_results(
    "08",
    {
        "n_trials": N_TRIALS,
        "n_boot": N_BOOT,
        "monthly": monthly.to_dict(orient="records"),
        "server_services": server_services.to_dict(orient="records"),
        "overlap_with_april_servers": overlap.to_dict(orient="records"),
        "asn_concentration": asn_summary,
        "top_asns": top_asns.to_dict(orient="records"),
        "unseen_service_share": {f"{m}|{p}": float(v) for (m, p), v in unseen_service.items()},
        "headline": {
            name: {k: (list(v) if isinstance(v, tuple) else float(v)) for k, v in row.items()}
            for name, row in headline.to_dict(orient="index").items()
        },
        "accuracy_by_seen_server": {
            f"{agg}|{period}|{seen}": float(v)
            for period, row in by_server.iterrows()
            for (agg, seen), v in row.items()
        },
        "drift": drift.to_dict(orient="records"),
        "jan_to_apr_input_shift_top": shift.head(8).to_dict(orient="index"),
    },
)

# %% [markdown]
# ## Finding
#
# The pattern from VNAT holds on real backbone traffic: a random split
# rewards recognising the servers the model trained on, and its score lasts
# about a month. These numbers are copied from the cells above (`headline`,
# `by_server`, `server_services`, `overlap`, `drift`, `shift`,
# `unseen_service`).
#
# - **Holding out servers costs 0.21 macro-F1.** Trained on April, the model
#   scores 0.749 macro-F1 (0.814 micro) on a random 20% of April's flows and
#   0.543 (interval 0.514 to 0.573) on flows to servers it never saw; micro-F1
#   falls from 0.814 to 0.641. 4.8% of the server split's test flows belong to
#   services with no training flows and are left out of that score.
# - **The random split is mostly a test on known servers.** 98% of its
#   held-out flows go to a server address also in training, and the model
#   gets 0.820 of those right against 0.561 for flows to unseen servers. 70% of
#   April's flows go to addresses that carry a single service, so an address's
#   behaviour is close to a label.
# - **Time erodes it.** The April model scores 0.735 in May, close to its
#   random-split score, then declines every month to 0.502 in December,
#   matching the server split in October and falling below it from November. The share of each month's flows going to
#   servers April saw falls from 95% in May to 76% in December, but new
#   servers are not the whole story: in the later months the model is right on
#   0.724 of flows to known servers and 0.609 to new ones, so known servers
#   drift too.
# - **A data-collection change looks like total failure.** Trained on
#   January, the model scores 0.727 in January and 0.713 in February, 0.379 in
#   March and 0.001 from April on (micro-F1 0.03). The flow-end-reason fields
#   END and IDLE are zero in every January flow and populated from April (END
#   averages 0.78), and early packets change (the mean direction of packet 4
#   moves from -0.52 to -0.02). The April model, scored backwards, gets 0.383
#   in January. A model monitored only by a random split of its training
#   month would show none of this.
#
# Caveats: monthly samples from the XS size, three trials, an untuned model
# (ADR-0016); server addresses are an imperfect unit, since one service
# rotates across many addresses, which may make the server split milder
# (not measured). The VNAT and CESNET gaps come from different models and are
# compared as patterns, not as numbers.
#
# This is the last notebook. The README collects the results of all nine.
