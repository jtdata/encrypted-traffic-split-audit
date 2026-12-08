"""Attach a connection and a capture file to each released feature row.

The released features cannot simply be recomputed and joined, because the
paper's exact feature code is not published. Instead each feature row is
matched to a rebuilt window (`etaudit.windows`) on values both tables share
exactly:

* the packet count in each direction, which the feature file stores as
  ``log_total_outgoing_packets`` and ``log_total_incoming_packets`` (natural
  log of the count, so ``round(exp(x))`` recovers the integer),
* the largest inter-arrival time in the window, to four decimals,
* the category, so a window can never be linked across classes.

Rows that tie on every key are paired in order of their mean inter-arrival
time, which neither table was matched on. The share of linked rows whose mean
inter-arrival time then agrees is the independent check on the whole linkage
(reported in notebook 01).

Because "outgoing" is defined by whichever packet a connection happened to see
first, the two tables can disagree on orientation. Rows are matched in the
recorded orientation first; whatever is left is matched with the counts swapped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etaudit.io import parse_file_name

_KEYS = ["category", "a", "b", "iat_max"]


def _rank_within_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Number the rows inside each key group in order of mean inter-arrival time."""
    frame = frame.sort_values([*_KEYS, "iat_mean"], kind="stable")
    frame["k"] = frame.groupby(_KEYS, sort=False).cumcount()
    return frame


def _feature_keys(features: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature_row": features.index.to_numpy(),
            "category": features["labels"].astype(str).to_numpy(),
            "a": np.rint(np.exp(features["log_total_outgoing_packets"].astype(float))).astype(int),
            "b": np.rint(np.exp(features["log_total_incoming_packets"].astype(float))).astype(int),
            "iat_max": features["flow_iat_max"].astype(float).round(4).to_numpy(),
            "iat_mean": features["flow_iat_mean"].astype(float).to_numpy(),
        }
    )


def _window_keys(windows: pd.DataFrame, swap: bool) -> pd.DataFrame:
    meta = windows["file_name"].map(lambda f: parse_file_name(f)["category"])
    return pd.DataFrame(
        {
            "window_row": windows.index.to_numpy(),
            "category": meta.to_numpy(),
            "a": (windows["n_in"] if swap else windows["n_out"]).to_numpy(),
            "b": (windows["n_out"] if swap else windows["n_in"]).to_numpy(),
            "iat_max": windows["iat_max"].round(4).to_numpy(),
            "iat_mean": windows["iat_mean"].to_numpy(),
        }
    )


def link_features_to_windows(features: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Return one row per linked feature row, with its window's identity.

    Args:
        features: released feature table indexed by ``feature_row``
            (`etaudit.io.load_features`).
        windows: rebuilt windows (`etaudit.windows.rebuild_windows`) with a
            default ``RangeIndex``.

    Returns:
        Columns ``feature_row``, ``window_row``, ``conn_id``, ``file_name``,
        ``orientation`` (``"recorded"`` or ``"swapped"``) and
        ``iat_mean_abs_diff``, the disagreement on the unmatched check column.
        Each feature row and each window appears at most once. Feature rows
        with no partner are absent, never guessed.
    """
    fk = _rank_within_keys(_feature_keys(features))
    linked = []
    used_windows: set[int] = set()
    remaining = fk
    for orientation, swap in (("recorded", False), ("swapped", True)):
        wk = _window_keys(windows, swap)
        wk = _rank_within_keys(wk[~wk["window_row"].isin(used_windows)].copy())
        remaining = _rank_within_keys(remaining.drop(columns="k"))
        pairs = remaining.merge(
            wk[[*_KEYS, "k", "window_row", "iat_mean"]],
            on=[*_KEYS, "k"],
            suffixes=("", "_window"),
        )
        pairs["orientation"] = orientation
        linked.append(pairs)
        used_windows.update(pairs["window_row"])
        remaining = remaining[~remaining["feature_row"].isin(pairs["feature_row"])]
    out = pd.concat(linked, ignore_index=True)
    out["iat_mean_abs_diff"] = (out["iat_mean"] - out["iat_mean_window"]).abs()
    out = out.join(windows[["conn_id", "file_name"]], on="window_row")
    return (
        out[
            [
                "feature_row",
                "window_row",
                "conn_id",
                "file_name",
                "orientation",
                "iat_mean_abs_diff",
            ]
        ]
        .sort_values("feature_row")
        .reset_index(drop=True)
    )


def count_key_coverage(features: pd.DataFrame, windows: pd.DataFrame) -> int:
    """How many feature rows have a window with the same class and packet counts.

    A cheap, orientation-free upper bound on how many rows a window table can
    link, used to compare window alignments before running the full linkage.
    Rows and windows are compared as multisets, so a window is never counted
    for two rows.
    """

    def key_counts(keys: pd.DataFrame) -> pd.Series:
        low = np.minimum(keys["a"], keys["b"])
        high = np.maximum(keys["a"], keys["b"])
        return pd.Series(list(zip(keys["category"], low, high, strict=True))).value_counts()

    f_counts = key_counts(_feature_keys(features))
    w_counts = key_counts(_window_keys(windows, swap=False))
    return int(np.minimum(f_counts, w_counts.reindex(f_counts.index, fill_value=0)).sum())
