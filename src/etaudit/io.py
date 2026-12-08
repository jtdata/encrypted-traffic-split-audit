"""Downloading and loading the VNAT files.

The two VNAT dataframes are pandas HDF5 files. The distilled one holds Python
lists inside its cells (one list of timestamps per connection), so it can only
be read with pandas and needs several GB of memory: about 5.6 GB peak on a
33,711-connection file. Everything downstream works from the much smaller
window table that `etaudit.prepare` writes to Parquet, so this cost is paid once.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from etaudit.config import (
    APP_TO_CATEGORY,
    PATHS,
    VNAT_BASE_URL,
    VNAT_DISTILLED,
    VNAT_FEATURES,
    VNAT_SIZES,
)

logger = logging.getLogger(__name__)


def download(url: str, dest: Path, expected_bytes: int | None = None) -> Path:
    """Stream a file to disk, resuming nothing and trusting nothing.

    Exists so every download in the repo has the same two guarantees: an
    existing complete file is never fetched twice, and a truncated transfer is
    deleted and reported rather than left behind for a later step to misread.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        logger.info("already present: %s", dest.name)
        return dest
    partial = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with partial.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    size = partial.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        partial.unlink()
        raise OSError(f"{dest.name}: got {size} bytes, expected {expected_bytes}")
    partial.replace(dest)
    return dest


def fetch_vnat() -> list[Path]:
    """Download the distilled and feature dataframes into data/raw/vnat.

    The 36 GB PCAP archive is deliberately not fetched: nothing in the current
    notebook sequence needs packet payloads, and the distilled dataframe holds
    every timestamp, size and direction the PCAPs would give us.
    """
    target = PATHS.raw / "vnat"
    return [
        download(f"{VNAT_BASE_URL}/{name}", target / name, VNAT_SIZES[name])
        for name in (VNAT_FEATURES, VNAT_DISTILLED)
    ]


def load_distilled(path: Path | None = None) -> pd.DataFrame:
    """One row per connection: five-tuple, packet timestamps, sizes, directions, file."""
    return pd.read_hdf(path or PATHS.raw / "vnat" / VNAT_DISTILLED)


def load_features(path: Path | None = None) -> pd.DataFrame:
    """The 129 published features per window, plus the `labels` column.

    Returned with a plain `RangeIndex` named `feature_row`, which is the key
    every later table uses to refer back to a released feature row.
    """
    features = pd.read_hdf(path or PATHS.raw / "vnat" / VNAT_FEATURES)
    features = features.reset_index(drop=True)
    features.index.name = "feature_row"
    return features


def parse_file_name(file_name: str) -> dict[str, object]:
    """Split a VNAT capture file name into application, category and VPN flag.

    File names look like ``vpn_youtube_capture2.pcap`` or
    ``nonvpn_skype-chat_capture14.pcap``: a VPN prefix, then the application,
    then a capture identifier. The application determines the label, so this
    one function is the only place a label is derived from a file name.
    """
    vpn = file_name.startswith("vpn_")
    rest = file_name.removeprefix("vpn_").removeprefix("nonvpn_")
    app = rest.split("_", 1)[0]
    if app not in APP_TO_CATEGORY:
        raise ValueError(f"unknown application {app!r} in {file_name!r}")
    return {"app": app, "category": APP_TO_CATEGORY[app], "vpn": vpn}
