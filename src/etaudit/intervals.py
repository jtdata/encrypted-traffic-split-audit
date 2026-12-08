"""Confidence intervals that respect how the data was generated.

Windows from one recording are not independent observations: notebook 03
showed they share a fingerprint. An interval computed by resampling windows
would treat 10,000 Chat windows as 10,000 independent draws and come out far
too narrow. The independent unit is the capture file, so intervals here
resample capture files (within each trial), recompute the metric on every
resample, and take percentiles (ADR-0011).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def f1_scores(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[float, float]:
    """Micro- and macro-F1 from integer codes, without scikit-learn's overhead.

    Written out because the bootstrap calls it thousands of times. Macro-F1 is
    the unweighted mean of per-class F1, with F1 taken as 0 for a class that is
    neither present nor predicted in a resample, matching scikit-learn's
    ``zero_division=0`` over a fixed label set.
    """
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    tp = np.diag(cm).astype(float)
    predicted = cm.sum(axis=0)
    actual = cm.sum(axis=1)
    denom = predicted + actual
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)
    return float(tp.sum() / cm.sum()), float(f1.mean())


def group_bootstrap(
    predictions: pd.DataFrame,
    groups: pd.Series,
    n_classes: int,
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Resample capture files, with replacement, and rescore.

    Args:
        predictions: ``trial``, ``row``, ``y_true``, ``y_pred`` from
            `etaudit.experiment.run_protocol`.
        groups: the capture file of every analysis-table row, indexed by row.
        n_classes: number of classes.
        n_boot: number of resamples.
        rng: random generator.

    Returns:
        One row per resample with ``micro_f1`` and ``macro_f1``. Each resample
        draws, for every trial, as many of that trial's test files as it has,
        with replacement, and keeps all their windows, so trials keep their
        own size and every file's windows move together.
    """
    frame = predictions.assign(group=groups.to_numpy()[predictions["row"].to_numpy()])
    blocks = []
    for _, trial in frame.groupby("trial", sort=True):
        by_group = {
            g: (part["y_true"].to_numpy(), part["y_pred"].to_numpy())
            for g, part in trial.groupby("group", sort=True)
        }
        blocks.append(list(by_group.values()))
    draws = []
    for _ in range(n_boot):
        true_parts, pred_parts = [], []
        for block in blocks:
            for i in rng.integers(0, len(block), size=len(block)):
                true_parts.append(block[i][0])
                pred_parts.append(block[i][1])
        draws.append(f1_scores(np.concatenate(true_parts), np.concatenate(pred_parts), n_classes))
    return pd.DataFrame(draws, columns=["micro_f1", "macro_f1"])


def percentile_interval(values: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Two-sided percentile interval."""
    tail = (1 - level) / 2
    return float(values.quantile(tail)), float(values.quantile(1 - tail))


def paired_group_bootstrap(
    predictions: dict[str, pd.DataFrame],
    groups: pd.Series,
    n_classes: int,
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """`group_bootstrap` for several models scored on the same splits, paired.

    Every model must have been run on identical test sets (same protocol, same
    seeds), which is checked. Each resample draws one set of capture files and
    rescores every model on it, so the difference between two models is
    computed on the same recordings in every resample. That pairing removes the
    variation that comes from which recordings happen to be drawn, which
    unpaired intervals would count twice.

    Returns:
        One row per resample and model: ``draw``, ``model``, ``micro_f1``,
        ``macro_f1``.
    """
    names = list(predictions)
    reference = predictions[names[0]][["trial", "row", "y_true"]].reset_index(drop=True)
    for name in names[1:]:
        other = predictions[name][["trial", "row", "y_true"]].reset_index(drop=True)
        if not reference.equals(other):
            raise ValueError(f"{name} was not scored on the same test sets as {names[0]}")
    frame = reference.assign(group=groups.to_numpy()[reference["row"].to_numpy()])
    for name in names:
        frame[name] = predictions[name]["y_pred"].to_numpy()
    blocks = []
    for _, trial in frame.groupby("trial", sort=True):
        blocks.append(
            [
                (part["y_true"].to_numpy(), part[names].to_numpy())
                for _, part in trial.groupby("group", sort=True)
            ]
        )
    rows = []
    for draw in range(n_boot):
        true_parts, pred_parts = [], []
        for block in blocks:
            for i in rng.integers(0, len(block), size=len(block)):
                true_parts.append(block[i][0])
                pred_parts.append(block[i][1])
        y_true = np.concatenate(true_parts)
        y_pred = np.concatenate(pred_parts)
        for j, name in enumerate(names):
            micro, macro = f1_scores(y_true, y_pred[:, j], n_classes)
            rows.append({"draw": draw, "model": name, "micro_f1": micro, "macro_f1": macro})
    return pd.DataFrame(rows)
