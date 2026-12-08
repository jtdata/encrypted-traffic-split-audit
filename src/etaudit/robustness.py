"""Perturbed model inputs and train-clean, test-perturbed evaluation (notebook 07).

`build_perturbed_inputs` reads every analysed window's packets once, applies
each perturbation in `PERTURBATIONS`, and returns both kinds of model input
for each: the recomputed feature table (`etaudit.features`) and the packet
sequences (`etaudit.sequences`). The result is cached in
``data/processed/vnat_perturbed.npz`` because reading the packets takes about
6 GB of memory once.

`run_shift` then fits each model on clean training windows and scores the same
test windows under every perturbation, using exactly the splits
`etaudit.experiment.run_protocol` uses, so the clean column reproduces the
model's ordinary capture-protocol score.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from etaudit.config import CLASSES, N_TRIALS, PATHS, SEED, TEST_FRACTION, WINDOW_SECONDS
from etaudit.evaluation import score
from etaudit.experiment import trial_test_mask
from etaudit.features import perturb, window_features
from etaudit.models import class_index
from etaudit.sequences import SEQUENCE_LENGTH, encode_packets
from etaudit.splits import Protocol

logger = logging.getLogger(__name__)

PERTURBED_NPZ = PATHS.processed / "vnat_perturbed.npz"


@dataclass(frozen=True)
class Perturbation:
    """One way of changing traffic: padding, jitter, or neither."""

    name: str
    pad_to: float | None = None
    jitter: float = 0.0


#: The conditions notebook 07 tests. Padding to 1500 bytes is the paper's own
#: test; jitter is the maximum of a uniform per-packet delay, in seconds.
PERTURBATIONS = (
    Perturbation("clean"),
    Perturbation("padded_1500", pad_to=1500.0),
    Perturbation("jitter_1ms", jitter=0.001),
    Perturbation("jitter_10ms", jitter=0.010),
    Perturbation("jitter_50ms", jitter=0.050),
)


def build_perturbed_inputs(
    feature_names: list[str],
    perturbations: tuple[Perturbation, ...] = PERTURBATIONS,
    seed: int = SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Recomputed features and sequences for every analysed window, per perturbation.

    Rows follow the analysis table. In-and-out orientation follows the
    linkage: for windows whose released features were computed with the
    directions swapped (`etaudit.linkage`), the recomputed features swap them
    too, so the clean features are comparable with the released ones. The
    sequences keep the connection's own orientation, as in notebook 05.

    Returns:
        ``{perturbation name: {"features": (n, len(feature_names)),
        "sequences": (n, SEQUENCE_LENGTH, 3)}}``.
    """
    key = repr((feature_names, perturbations, seed))
    if PERTURBED_NPZ.exists():
        cached = np.load(PERTURBED_NPZ, allow_pickle=False)
        if str(cached["key"]) == key:
            return {
                p.name: {
                    "features": cached[f"{p.name}__features"],
                    "sequences": cached[f"{p.name}__sequences"],
                }
                for p in perturbations
            }
    from etaudit.io import load_distilled, load_features
    from etaudit.prepare import build_links, build_windows

    windows = build_windows()
    links = build_links(load_features(), windows)
    distilled = load_distilled()
    n = len(links)
    out = {
        p.name: {
            "features": np.zeros((n, len(feature_names)), dtype=np.float32),
            "sequences": np.zeros((n, SEQUENCE_LENGTH, 3), dtype=np.float32),
        }
        for p in perturbations
    }
    rng = np.random.default_rng([seed, 7])
    order = np.argsort(links["conn_id"].to_numpy(), kind="stable")
    current, packets = -1, None
    for count, i in enumerate(order):
        link = links.iloc[i]
        conn = int(link["conn_id"])
        if conn != current:
            row = distilled.iloc[conn]
            ts = np.asarray(row["timestamps"], dtype=float)
            sort = np.argsort(ts, kind="stable")
            dirs = np.asarray(row["directions"])[sort]
            packets = (ts[sort], np.asarray(row["sizes"], dtype=float)[sort], dirs == dirs[0])
            current = conn
        ts, sizes, forward = packets
        start = float(windows.iloc[int(link["window_row"])]["window_start"])
        lo = np.searchsorted(ts, start, side="left")
        hi = np.searchsorted(ts, start + WINDOW_SECONDS, side="left")
        times, w_sizes, w_forward = ts[lo:hi] - start, sizes[lo:hi], forward[lo:hi]
        released_forward = w_forward if link["orientation"] == "recorded" else ~w_forward
        for p in perturbations:
            p_times, p_sizes = perturb(times, w_sizes, rng, p.pad_to, p.jitter)
            feats = window_features(p_times, p_sizes, released_forward)
            out[p.name]["features"][i] = [feats[name] for name in feature_names]
            out[p.name]["sequences"][i], _ = encode_packets(
                p_times, p_sizes, w_forward, SEQUENCE_LENGTH
            )
        if count % 2000 == 0:
            logger.info("perturbed %d of %d windows", count, n)
    arrays = {"key": np.array(key)}
    for name, parts in out.items():
        arrays[f"{name}__features"] = parts["features"]
        arrays[f"{name}__sequences"] = parts["sequences"]
    np.savez_compressed(PERTURBED_NPZ, **arrays)
    return out


def run_shift(
    analysis: pd.DataFrame,
    protocol: Protocol,
    model_factory: Callable[[int], object],
    train_inputs: np.ndarray,
    test_inputs: dict[str, np.ndarray],
    n_trials: int = N_TRIALS,
    seed: int = SEED,
    test_fraction: float = TEST_FRACTION,
) -> pd.DataFrame:
    """Fit on ``train_inputs``, score the test windows under each of ``test_inputs``.

    Splits and model seeds are those of `etaudit.experiment.run_protocol`, so a
    test input identical to the training input reproduces its scores.

    Returns:
        One row per trial and test condition: ``trial``, ``condition`` and the
        metrics of `etaudit.evaluation.score`.
    """
    y = class_index(analysis["category"], CLASSES)
    rows = []
    for t in range(n_trials):
        test = trial_test_mask(analysis, protocol, t, seed, test_fraction)
        model = model_factory(seed + t)
        model.fit(train_inputs[~test], y[~test])
        for name, inputs in test_inputs.items():
            proba = model.predict_proba(inputs[test])
            metrics = score(y[test], proba.argmax(axis=1), proba, CLASSES)
            rows.append({"trial": t, "condition": name, **metrics})
        logger.info("%s trial %d done", protocol, t)
    return pd.DataFrame(rows)
