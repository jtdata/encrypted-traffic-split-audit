"""Rebuild the paper's 40.96-second windows, keeping who produced each one.

The released feature file has one row per window but no column saying which
connection or which capture file the window came from. Without that, the only
possible split is a random one over windows, which is exactly the protocol this
project audits. This module recreates the windows from the distilled dataframe,
where every connection's packets are available, so each window carries its
connection and capture-file identity.

Two details matter, and both were settled by checking which choice reproduces
the released feature rows (notebook 01, ADR-0008):

* **Alignment.** Window boundaries are counted from the first packet of the
  *capture file*, not of each connection. Aligning per connection reproduces
  noticeably fewer of the released rows.
* **Direction.** "Outgoing" means the direction of the connection's first
  packet, as the paper states (Section IV-B: forward is "arbitrary; the first
  observed packet in the connection is designated as forward").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etaudit.config import MIN_PACKETS, WINDOW_SECONDS

#: Columns of the table returned by `rebuild_windows`.
WINDOW_COLUMNS = [
    "conn_id",
    "file_name",
    "window",
    "window_start",
    "n_packets",
    "n_out",
    "n_in",
    "iat_min",
    "iat_max",
    "iat_mean",
]


def capture_start_times(distilled: pd.DataFrame) -> pd.Series:
    """First packet timestamp of each capture file, aligned to the connection rows.

    Connections with no packets do not move the start, so they contribute
    infinity to the minimum rather than an error.
    """
    first = pd.Series(
        [min(ts) if len(ts) else np.inf for ts in distilled["timestamps"]],
        index=distilled.index,
    )
    return first.groupby(distilled["file_names"].to_numpy()).transform("min")


def window_origins(distilled: pd.DataFrame, alignment: str = "capture") -> np.ndarray:
    """Time from which each connection's window boundaries are counted.

    ``"capture"`` (the default, ADR-0008) counts from the first packet of the
    capture file, ``"connection"`` from the connection's own first packet and
    ``"epoch"`` from Unix time zero. The alternatives exist so notebook 01 can
    show why the default was chosen.
    """
    if alignment == "capture":
        return capture_start_times(distilled).to_numpy()
    if alignment == "connection":
        return np.array([min(ts) if len(ts) else np.inf for ts in distilled["timestamps"]])
    if alignment == "epoch":
        return np.zeros(len(distilled))
    raise ValueError(f"unknown alignment {alignment!r}")


def rebuild_windows(
    distilled: pd.DataFrame,
    window_seconds: float = WINDOW_SECONDS,
    min_packets: int = MIN_PACKETS,
    alignment: str = "capture",
) -> pd.DataFrame:
    """Cut every connection into fixed windows and summarise each one.

    Args:
        distilled: the VNAT distilled dataframe (columns ``timestamps``,
            ``directions``, ``file_names``), one row per connection. Its
            positional order defines ``conn_id``.
        window_seconds: window length; the paper's 40.96 s by default.
        min_packets: windows with fewer packets are dropped, as in the paper.
        alignment: where window boundaries are counted from (`window_origins`).

    Returns:
        One row per kept window with the columns in `WINDOW_COLUMNS`. The
        inter-arrival statistics are computed on timestamps sorted within the
        connection, because a few connections in the source are not in time
        order. They exist to link each window to its released feature row,
        not as model inputs.
    """
    t0 = window_origins(distilled, alignment)
    rows: list[tuple] = []
    for conn_id, (ts, dr, fn) in enumerate(
        zip(distilled["timestamps"], distilled["directions"], distilled["file_names"], strict=True)
    ):
        if len(ts) < min_packets:
            continue
        ts = np.asarray(ts, dtype=float)
        dr = np.asarray(dr)
        order = np.argsort(ts, kind="stable")
        ts, dr = ts[order], dr[order]
        forward = dr[0]
        win = np.floor((ts - t0[conn_id]) / window_seconds).astype(np.int64)
        # Windows are contiguous runs in a sorted array, so split points are
        # where the window number changes.
        cuts = np.flatnonzero(np.diff(win)) + 1
        for seg_ts, seg_dr, seg_win in zip(
            np.split(ts, cuts), np.split(dr, cuts), np.split(win, cuts), strict=True
        ):
            n = len(seg_ts)
            if n < min_packets:
                continue
            n_out = int((seg_dr == forward).sum())
            iat = np.diff(seg_ts)
            rows.append(
                (
                    conn_id,
                    fn,
                    int(seg_win[0]),
                    t0[conn_id] + seg_win[0] * window_seconds,
                    n,
                    n_out,
                    n - n_out,
                    float(iat.min()),
                    float(iat.max()),
                    float(iat.mean()),
                )
            )
    return pd.DataFrame(rows, columns=WINDOW_COLUMNS)
