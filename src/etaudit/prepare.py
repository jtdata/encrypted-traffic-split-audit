"""Build the analysis table: released features plus window identity.

This is the one expensive step in the project (reading the 1 GB distilled
dataframe takes about 5.6 GB of RAM and a minute), so its outputs are cached
as Parquet and every notebook reads those instead.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from etaudit.config import PATHS, WINDOW_SECONDS
from etaudit.io import load_distilled, load_features, parse_file_name
from etaudit.linkage import link_features_to_windows
from etaudit.windows import rebuild_windows

logger = logging.getLogger(__name__)

WINDOWS_PARQUET = PATHS.interim / "vnat_windows_rebuilt.parquet"
LINKS_PARQUET = PATHS.interim / "vnat_feature_links.parquet"
ANALYSIS_PARQUET = PATHS.processed / "vnat_analysis.parquet"
SEQUENCES_NPZ = PATHS.processed / "vnat_sequences.npz"


def build_windows() -> pd.DataFrame:
    """Rebuild windows from the distilled dataframe, cached."""
    if WINDOWS_PARQUET.exists():
        return pd.read_parquet(WINDOWS_PARQUET)
    windows = rebuild_windows(load_distilled())
    windows.to_parquet(WINDOWS_PARQUET, index=False)
    return windows


def build_links(features: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Link released feature rows to rebuilt windows, cached."""
    if LINKS_PARQUET.exists():
        return pd.read_parquet(LINKS_PARQUET)
    links = link_features_to_windows(features, windows)
    links.to_parquet(LINKS_PARQUET, index=False)
    return links


def build_analysis_table() -> pd.DataFrame:
    """Released features for every linked row, with connection, file, app, VPN flag
    and the start time of the capture file.

    Unlinked feature rows are dropped here, and only here, so every notebook
    works from the same population. Notebook 01 reports how many were dropped
    and from which classes.
    """
    PATHS.ensure()
    features = load_features()
    windows = build_windows()
    links = build_links(features, windows)
    meta = pd.DataFrame([parse_file_name(f) for f in links["file_name"]])
    # Each window's capture-file start, recovered from its window number, so a
    # split can order recordings in time (notebook 04's forward split).
    window = windows.loc[links["window_row"]].reset_index(drop=True)
    meta["capture_start"] = window["window_start"] - window["window"] * WINDOW_SECONDS
    analysis = features.loc[links["feature_row"]].reset_index()
    analysis = pd.concat(
        [analysis, links[["conn_id", "file_name"]].reset_index(drop=True), meta], axis=1
    )
    if (analysis["labels"].astype(str) != analysis["category"]).any():
        raise AssertionError("a linked window's file name disagrees with its released label")
    analysis.to_parquet(ANALYSIS_PARQUET, index=False)
    return analysis


ALIGNMENT_PARQUET = PATHS.interim / "vnat_alignment_coverage.parquet"


def alignment_coverage(features: pd.DataFrame) -> pd.DataFrame:
    """How many released rows each window alignment could reproduce, cached.

    Rebuilds the windows three ways (`etaudit.windows.window_origins`) and
    counts, per alignment, the released rows that have a window of the same
    class and packet counts. This is the evidence behind ADR-0008's choice of
    capture-file alignment. It reads the distilled dataframe, so it is slow and
    memory-hungry the first time and cached afterwards.
    """
    if ALIGNMENT_PARQUET.exists():
        return pd.read_parquet(ALIGNMENT_PARQUET)
    from etaudit.linkage import count_key_coverage

    distilled = load_distilled()
    rows = []
    for alignment in ("capture", "connection", "epoch"):
        windows = rebuild_windows(distilled, alignment=alignment)
        rows.append(
            {
                "alignment": alignment,
                "windows_rebuilt": len(windows),
                "rows_with_matching_counts": count_key_coverage(features, windows),
            }
        )
    table = pd.DataFrame(rows)
    table["share_of_released"] = table["rows_with_matching_counts"] / len(features)
    table.to_parquet(ALIGNMENT_PARQUET, index=False)
    return table


def build_sequences() -> np.ndarray:
    """Packet sequences aligned row for row with the analysis table, cached.

    Reads the distilled dataframe on first use (about 6 GB of RAM). Raises if
    any window's packet count disagrees with the rebuilt window table, which
    would mean the sequence and the released features describe different
    packets.
    """
    if SEQUENCES_NPZ.exists():
        return np.load(SEQUENCES_NPZ)["sequences"]
    from etaudit.sequences import build_sequence_array

    features = load_features()
    windows = build_windows()
    links = build_links(features, windows)
    sequences, counts = build_sequence_array(
        load_distilled(), windows, links["window_row"].to_numpy()
    )
    expected = windows["n_packets"].to_numpy()[links["window_row"].to_numpy()]
    mismatched = int((counts != expected).sum())
    if mismatched:
        raise AssertionError(f"{mismatched} windows found a different number of packets")
    np.savez_compressed(SEQUENCES_NPZ, sequences=sequences)
    return sequences
