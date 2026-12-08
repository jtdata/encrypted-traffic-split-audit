"""Recompute the paper's window features from packets, so they can be perturbed.

Notebook 07 asks what happens to each model when traffic is padded or delayed.
For the packet-sequence CNN that only means re-encoding perturbed packets. The
feature-based models need the 129 features recomputed from perturbed packets,
and the release ships the features, not the code that made them. This module
reimplements them. Every definition below was checked against the released
values on linked windows (notebook 07 reports the agreement per feature):

* **Wavelet features** use bytes per 10 ms bin over the 4,096 bins of a
  40.96-second window, per direction, with a stationary Haar transform to
  level 12 (`pywt.swt` with ``norm=True``, ``trim_approx=True``). Band 0 is the
  level-12 approximation and bands 1 to 12 the details from coarsest to
  finest. Per band: relative energy, Shannon entropy in bits of the normalised
  squared coefficients, and the log of the mean absolute value and of the
  standard deviation of the coefficients.
* **Inter-arrival times** in seconds, per direction and for the whole flow:
  minimum, maximum, mean and population standard deviation.
* **Active and idle periods** split the window's packets at gaps longer than
  5 seconds. Each idle period is its gap minus 5 seconds; each active period
  is the time from its first to its last packet.
* **Counts.** ``log_total_*_packets`` is the log packet count per direction;
  ``log_bytes_per_sec`` the log of total bytes over 40.96 s. The released
  ``log_total_*_bytes`` columns equal the packet counts in every row (dataset
  card), and are reproduced that way here, not as bytes.

The paper's padding test (sizes set to 1500 bytes before feature generation)
is `perturb` with ``pad_to=1500``.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pywt

from etaudit.config import WINDOW_SECONDS

#: 10 ms bins, 4,096 per window.
BIN_SECONDS = 0.01
N_BINS = 4096
LEVELS = 12
#: Gaps longer than this end an active period.
IDLE_THRESHOLD = 5.0
#: Floor applied before taking logs, matching the released value for a
#: zero standard deviation (log 1e-4).
LOG_FLOOR = 1e-4


def _stats(values: np.ndarray) -> list[float]:
    if len(values) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [values.min(), values.max(), values.mean(), values.std()]


def _wavelet_features(series: np.ndarray, prefix: str) -> dict[str, float]:
    bands = pywt.swt(series, "haar", level=LEVELS, trim_approx=True, norm=True)
    energy = np.array([np.sum(b**2) for b in bands])
    total = energy.sum()
    out = {}
    for k, (band, e) in enumerate(zip(bands, energy, strict=True)):
        out[f"{prefix}_rel_eng_{k}"] = e / total if total > 0 else 0.0
        if e > 0:
            p = band**2 / e
            p = p[p > 0]
            out[f"{prefix}_shannon_entropy_{k}"] = float(-np.sum(p * np.log2(p)))
        else:
            out[f"{prefix}_shannon_entropy_{k}"] = 0.0
        out[f"{prefix}_log_mean_abs_detail_coeffs_{k}"] = float(
            np.log(max(np.mean(np.abs(band)), LOG_FLOOR))
        )
        out[f"{prefix}_log_std_dev_detail_coeffs_{k}"] = float(np.log(max(np.std(band), LOG_FLOOR)))
    return out


def window_features(times: np.ndarray, sizes: np.ndarray, outgoing: np.ndarray) -> dict[str, float]:
    """All features of one window.

    Args:
        times: packet times in seconds relative to the window start, sorted,
            all in ``[0, 40.96)``.
        sizes: packet sizes in bytes.
        outgoing: True for packets in the connection's forward direction.
    """
    out: dict[str, float] = {}
    for name, mask in (("out", outgoing), ("in", ~outgoing)):
        t = times[mask]
        bins = np.clip((t / BIN_SECONDS).astype(int), 0, N_BINS - 1)
        series = np.bincount(bins, weights=sizes[mask], minlength=N_BINS).astype(float)
        out.update(_wavelet_features(series, name))
        gaps = np.diff(t)
        for stat, v in zip(("min", "max", "mean", "std_dev"), _stats(gaps), strict=True):
            out[f"{name}_iat_{stat}"] = float(v)
    flow_gaps = np.diff(times)
    for stat, v in zip(("min", "max", "mean", "std_dev"), _stats(flow_gaps), strict=True):
        out[f"flow_iat_{stat}"] = float(v)
    cuts = np.concatenate([[0], np.flatnonzero(flow_gaps > IDLE_THRESHOLD) + 1, [len(times)]])
    active = np.array([times[b - 1] - times[a] for a, b in pairwise(cuts)])
    idle = flow_gaps[flow_gaps > IDLE_THRESHOLD] - IDLE_THRESHOLD
    for kind, values in (("active", active), ("idle", idle)):
        for stat, v in zip(("min", "max", "mean", "std_dev"), _stats(values), strict=True):
            out[f"{kind}_{stat}"] = float(v)
    n_out, n_in = int(outgoing.sum()), int((~outgoing).sum())
    out["log_total_outgoing_packets"] = float(np.log(max(n_out, LOG_FLOOR)))
    out["log_total_incoming_packets"] = float(np.log(max(n_in, LOG_FLOOR)))
    out["log_total_outgoing_bytes"] = out["log_total_outgoing_packets"]
    out["log_total_incoming_bytes"] = out["log_total_incoming_packets"]
    out["log_bytes_per_sec"] = float(np.log(max(sizes.sum(), LOG_FLOOR) / WINDOW_SECONDS))
    return out


def perturb(
    times: np.ndarray,
    sizes: np.ndarray,
    rng: np.random.Generator | None = None,
    pad_to: float | None = None,
    jitter: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Padding and timing jitter applied to one window's packets.

    Args:
        times: sorted packet times relative to the window start.
        sizes: packet sizes.
        rng: needed when ``jitter > 0``.
        pad_to: if given, every packet becomes this many bytes (the paper's
            padding test uses 1500).
        jitter: each packet is delayed by an independent uniform draw from
            ``[0, jitter]`` seconds, and packets keep their order (a packet
            cannot overtake the one before it, as in a FIFO queue). Times are
            kept inside the window.

    Returns:
        New ``(times, sizes)``.
    """
    new_sizes = np.full_like(sizes, pad_to, dtype=float) if pad_to else sizes.astype(float)
    if jitter > 0:
        if rng is None:
            raise ValueError("jitter needs a random generator")
        delayed = times + rng.uniform(0.0, jitter, size=len(times))
        times = np.minimum(np.maximum.accumulate(delayed), WINDOW_SECONDS - 1e-9)
    return times, new_sizes
