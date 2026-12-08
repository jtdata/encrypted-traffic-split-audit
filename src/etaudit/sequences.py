"""Packet sequences for each analysed window, for models that read packets directly.

The released features summarise a whole 40.96-second window. A sequence model
reads the packets themselves instead: for each window, the first
`SEQUENCE_LENGTH` packets as three channels (size, direction, time since the
previous packet). Starting from the first packets of each window is the usual
choice for packet-sequence classifiers (CESNET's datasets ship the first 30
packets of each flow for the same purpose), and it keeps every window the same
length without resampling (ADR-0012).

The windows are the ones rebuilt in `etaudit.windows`, so a sequence row and an
analysis-table row describe exactly the same packets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etaudit.config import WINDOW_SECONDS

#: Packets kept per window. Every analysed window has at least 20.
SEQUENCE_LENGTH = 128

#: Channel order of the sequence array.
CHANNELS = ("log_size", "direction", "log_gap_ms")

#: Largest packet in VNAT is 1448 bytes; sizes are scaled by its log.
_LOG_MAX_SIZE = float(np.log1p(1500))


def encode_packets(
    timestamps: np.ndarray, sizes: np.ndarray, outgoing: np.ndarray, length: int
) -> tuple[np.ndarray, int]:
    """Encode one window's packets as a fixed-length ``(length, 3)`` array.

    Args:
        timestamps: packet times in seconds, sorted.
        sizes: packet sizes in bytes.
        outgoing: True where the packet goes in the connection's forward
            direction (the direction of its first packet, as in the paper).
        length: packets to keep; shorter windows are zero-padded at the end.

    Returns:
        The array and the number of real packets in it. Channels are
        ``log1p(size) / log1p(1500)`` (0 to 1), direction as +1 outgoing and
        -1 incoming, and ``log1p`` of the gap to the previous packet in
        milliseconds (0 for the first packet). Padding is all zeros, which no
        real packet produces because direction is never 0.
    """
    n = min(len(timestamps), length)
    out = np.zeros((length, len(CHANNELS)), dtype=np.float32)
    ts = timestamps[:n]
    gaps = np.diff(ts, prepend=ts[0]) * 1000.0
    out[:n, 0] = np.log1p(sizes[:n]) / _LOG_MAX_SIZE
    out[:n, 1] = np.where(outgoing[:n], 1.0, -1.0)
    out[:n, 2] = np.log1p(np.clip(gaps, 0.0, None))
    return out, n


def build_sequence_array(
    distilled: pd.DataFrame,
    windows: pd.DataFrame,
    window_rows: np.ndarray,
    length: int = SEQUENCE_LENGTH,
    window_seconds: float = WINDOW_SECONDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequences for the given rebuilt windows, in the order given.

    Args:
        distilled: the VNAT distilled dataframe, positional order = ``conn_id``.
        windows: the rebuilt window table (`etaudit.windows.rebuild_windows`).
        window_rows: which rows of ``windows`` to encode, one per output row
            (for the analysis table, the linkage's ``window_row`` column).
        length: packets kept per window.
        window_seconds: window length, used to find each window's packets.

    Returns:
        ``(sequences, n_packets)``: a float32 array of shape
        ``(len(window_rows), length, 3)`` and the number of packets found in
        each window before truncation. `etaudit.prepare.build_sequences`
        checks that count against the rebuilt window's own, so a boundary
        error in finding a window's packets cannot pass silently.
    """
    chosen = windows.iloc[window_rows]
    sequences = np.zeros((len(chosen), length, len(CHANNELS)), dtype=np.float32)
    counts = np.zeros(len(chosen), dtype=np.int32)
    by_conn: dict[int, list[tuple[int, float]]] = {}
    for i, (conn_id, start) in enumerate(
        zip(chosen["conn_id"], chosen["window_start"], strict=True)
    ):
        by_conn.setdefault(int(conn_id), []).append((i, float(start)))
    for conn_id, targets in by_conn.items():
        row = distilled.iloc[conn_id]
        ts = np.asarray(row["timestamps"], dtype=float)
        sizes = np.asarray(row["sizes"], dtype=float)
        dirs = np.asarray(row["directions"])
        order = np.argsort(ts, kind="stable")
        ts, sizes, dirs = ts[order], sizes[order], dirs[order]
        outgoing = dirs == dirs[0]
        for i, start in targets:
            lo = np.searchsorted(ts, start, side="left")
            hi = np.searchsorted(ts, start + window_seconds, side="left")
            sequences[i], _ = encode_packets(ts[lo:hi], sizes[lo:hi], outgoing[lo:hi], length)
            counts[i] = hi - lo
    return sequences, counts
