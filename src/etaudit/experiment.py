"""Run one split protocol over repeated trials, with its leakage measured.

Every protocol comparison in the repo goes through `run_protocol`, so the
three protocols differ in exactly one thing: which rows `split_test_mask`
holds out together. Each trial also records how much of its test set shares a
connection or a capture file with its training set, which is the mechanism the
project is about, measured rather than asserted.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from etaudit.config import CLASSES, MLFLOW_TRACKING_URI, N_TRIALS, SEED, TEST_FRACTION
from etaudit.evaluation import confusion_counts, score
from etaudit.models import class_index
from etaudit.splits import (
    GROUP_COLUMN,
    Protocol,
    assert_groups_disjoint,
    forward_test_mask,
    split_test_mask,
)

logger = logging.getLogger(__name__)


@dataclass
class ProtocolResult:
    """Per-trial metrics, summed confusion counts, and every test prediction.

    ``predictions`` has one row per test window per trial: ``trial``, ``row``
    (position in the analysis table), ``y_true`` and ``y_pred`` as class codes,
    and the predicted probability of each class as ``p_0`` onwards.
    It is what group-bootstrap intervals and per-application breakdowns are
    computed from.
    """

    protocol: Protocol
    trials: pd.DataFrame
    confusion: np.ndarray
    predictions: pd.DataFrame


def shared_group_share(analysis: pd.DataFrame, test_mask: np.ndarray, column: str) -> float:
    """Share of test windows whose ``column`` value also occurs in training.

    For ``conn_id`` this is the share of test windows with a sibling window
    from the same session in training; for ``file_name``, from the same
    recording. A grouped split drives the matching share to zero by design.
    """
    train_values = set(analysis.loc[~test_mask, column])
    return float(analysis.loc[test_mask, column].isin(train_values).mean())


def trial_test_mask(
    analysis: pd.DataFrame,
    protocol: Protocol,
    trial: int,
    seed: int = SEED,
    test_fraction: float = TEST_FRACTION,
) -> np.ndarray:
    """The test rows of one trial, as `run_protocol` draws them.

    Trial ``t`` uses ``default_rng([seed, t])``; ``Protocol.FORWARD`` ignores
    the trial and always returns its single fixed split. Grouped protocols
    assert that no group is on both sides.
    """
    group_col = GROUP_COLUMN.get(protocol)
    groups = None if group_col is None else analysis[group_col]
    if protocol is Protocol.FORWARD:
        test = forward_test_mask(
            analysis["category"], analysis["file_name"], analysis["capture_start"], test_fraction
        )
    else:
        test = split_test_mask(
            analysis["category"], groups, np.random.default_rng([seed, trial]), test_fraction
        )
    if groups is not None:
        assert_groups_disjoint(groups, test)
    return test


def run_protocol(
    analysis: pd.DataFrame,
    features: list[str],
    protocol: Protocol,
    model_factory: Callable[[int], object],
    n_trials: int = N_TRIALS,
    seed: int = SEED,
    test_fraction: float = TEST_FRACTION,
    mlflow_experiment: str | None = None,
    inputs: np.ndarray | None = None,
    model_name: str | None = None,
) -> ProtocolResult:
    """Fit and score a fresh model on each of ``n_trials`` splits.

    Trial ``t`` uses the generator ``default_rng([seed, t])`` for its split and
    ``seed + t`` for its model, so any single trial can be reproduced alone.
    Grouped protocols assert after every split that no group is on both sides.
    ``Protocol.FORWARD`` has a single fixed split, so its trials differ only in
    the model seed; call it with ``n_trials=1``.

    Args:
        analysis: the linked analysis table (`etaudit.prepare`).
        features: feature columns to use (`etaudit.models.feature_columns`).
        protocol: which rows are held out together.
        model_factory: builds an unfitted scikit-learn style classifier from a seed.
        n_trials: number of repeated splits.
        seed: base seed.
        test_fraction: share of each class held out.
        mlflow_experiment: if given, each trial is logged as an MLflow run.
        inputs: model inputs aligned row for row with ``analysis``, used in
            place of ``analysis[features]``; any array indexed on its first
            axis (notebook 05 passes packet sequences). Splits still come from
            ``analysis``, so every model sees the same splits.
        model_name: recorded on MLflow runs, to tell model families apart.
    """
    y = class_index(analysis["category"], CLASSES)
    X = analysis[features].to_numpy(dtype=float) if inputs is None else inputs
    if len(X) != len(analysis):
        raise ValueError("inputs must have one row per analysis-table row")
    rows = []
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    predictions = []
    for t in range(n_trials):
        test = trial_test_mask(analysis, protocol, t, seed, test_fraction)
        model = model_factory(seed + t)
        model.fit(X[~test], y[~test])
        proba = model.predict_proba(X[test])
        pred = proba.argmax(axis=1)
        metrics = score(y[test], pred, proba, CLASSES)
        metrics.update(
            trial=t,
            n_train=int((~test).sum()),
            n_test=int(test.sum()),
            test_share_same_connection_in_train=shared_group_share(analysis, test, "conn_id"),
            test_share_same_capture_in_train=shared_group_share(analysis, test, "file_name"),
        )
        rows.append(metrics)
        confusion += confusion_counts(y[test], pred, len(CLASSES))
        frame = pd.DataFrame(
            {"trial": t, "row": np.flatnonzero(test), "y_true": y[test], "y_pred": pred}
        )
        frame[[f"p_{k}" for k in range(proba.shape[1])]] = proba
        predictions.append(frame)
        if mlflow_experiment:
            _log_trial(mlflow_experiment, protocol, metrics, model_name)
        logger.info("%s trial %d: micro-F1 %.4f", protocol, t, metrics["micro_f1"])
    return ProtocolResult(
        protocol, pd.DataFrame(rows), confusion, pd.concat(predictions, ignore_index=True)
    )


def _log_trial(experiment: str, protocol: Protocol, metrics: dict, model_name: str | None) -> None:
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment)
    prefix = f"{model_name}-" if model_name else ""
    with mlflow.start_run(run_name=f"{prefix}{protocol}-trial{metrics['trial']}"):
        params = {"protocol": str(protocol), "trial": metrics["trial"]}
        if model_name:
            params["model"] = model_name
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "trial"})


def summarise(result: ProtocolResult) -> pd.Series:
    """Mean and standard deviation of every metric across trials."""
    stats = result.trials.drop(columns="trial").agg(["mean", "std"])
    flat = {f"{metric}_{stat}": stats.loc[stat, metric] for metric in stats for stat in stats.index}
    return pd.Series(flat, name=str(result.protocol))
