"""Why the random window split scores so high, measured three ways.

Notebook 02 showed that a random window split puts most test windows next to
training windows from the same session. This module turns that observation
into three measurements:

* `nearest_neighbour_audit`: for each test window, how far away is the closest
  training window, and does it come from the same connection or recording?
* `capture_identification`: can the features say which recording a window
  came from? If they can, a random split rewards memorising recordings rather
  than learning applications.
* `adversarial_auc`: can a model tell the test windows from the training
  windows at all? Under a split that mimics deployment it should be able to,
  because new recordings differ from old ones; under a random split it should
  not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from etaudit.splits import split_test_mask


def nearest_neighbour_audit(
    X: np.ndarray, meta: pd.DataFrame, test_mask: np.ndarray
) -> pd.DataFrame:
    """Closest training window to every test window, and where it came from.

    Distances are Euclidean on features standardised with means and standard
    deviations fitted on the training rows only, so every feature counts
    equally and nothing about the test rows shapes the scale.

    Args:
        X: feature matrix, one row per window.
        meta: aligned frame with ``conn_id``, ``file_name`` and ``category``.
        test_mask: ``True`` for test rows.

    Returns:
        One row per test window: ``distance`` to its nearest training window,
        and whether that neighbour shares the test window's connection,
        capture file and class.
    """
    scaler = StandardScaler().fit(X[~test_mask])
    train, test = scaler.transform(X[~test_mask]), scaler.transform(X[test_mask])
    distance, index = NearestNeighbors(n_neighbors=1).fit(train).kneighbors(test)
    neighbour = meta.loc[~test_mask].iloc[index[:, 0]].reset_index(drop=True)
    query = meta.loc[test_mask].reset_index(drop=True)
    return pd.DataFrame(
        {
            "distance": distance[:, 0],
            "same_connection": (neighbour["conn_id"] == query["conn_id"]).to_numpy(),
            "same_capture": (neighbour["file_name"] == query["file_name"]).to_numpy(),
            "same_class": (neighbour["category"] == query["category"]).to_numpy(),
        }
    )


def capture_identification(
    X: np.ndarray,
    meta: pd.DataFrame,
    seed: int,
    min_windows: int = 20,
    test_fraction: float = 0.2,
) -> pd.DataFrame:
    """Can a window's recording be named from its features, class by class?

    Recordings with at least ``min_windows`` windows are split at random by
    window (stratified by recording, which is the paper's split applied one
    level down), and each test window is assigned the recording of its nearest
    training window (`nearest_neighbour_audit`). That nearest-neighbour guess
    is compared with the best a model could do knowing the class but nothing
    about recordings: always guess the class's largest recording.

    A nearest-neighbour rule is used rather than a trained classifier because
    with over a hundred recordings, several with only a few dozen windows, a
    learned multi-class model is mostly measuring its own fitting difficulties.
    The nearest-neighbour rule has nothing to fit.

    Returns:
        One row per class: recordings used, test windows, the nearest-neighbour
        identification rate and the class-known baseline.
    """
    counts = meta["file_name"].value_counts()
    keep = meta["file_name"].isin(counts[counts >= min_windows].index).to_numpy()
    X, meta = X[keep], meta.loc[keep].reset_index(drop=True)
    test = split_test_mask(meta["file_name"], None, np.random.default_rng(seed), test_fraction)
    audit = nearest_neighbour_audit(X, meta, test)
    train_meta, test_meta = meta.loc[~test], meta.loc[test].reset_index(drop=True)
    largest = train_meta.groupby("category")["file_name"].agg(lambda s: s.value_counts().idxmax())
    audit["category"] = test_meta["category"]
    audit["class_known_guess"] = test_meta["category"].map(largest) == test_meta["file_name"]
    table = audit.groupby("category").agg(
        test_windows=("same_capture", "size"),
        nearest_neighbour_identifies=("same_capture", "mean"),
        class_known_baseline=("class_known_guess", "mean"),
    )
    table.insert(0, "recordings", meta.groupby("category")["file_name"].nunique())
    return table


def adversarial_auc(X: np.ndarray, test_mask: np.ndarray, seed: int, folds: int = 5) -> float:
    """Cross-validated AUC of a model trained to tell test rows from training rows.

    An AUC near 0.5 means the two sides of the split are indistinguishable, as
    they should be when the split is random. A high AUC means the test set
    looks systematically different from training, which is exactly what new
    recordings should look like if recordings have fingerprints.
    """
    target = test_mask.astype(int)
    scores = np.zeros(len(target))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit_idx, score_idx in cv.split(X, target):
        model = LGBMClassifier(
            n_estimators=200, learning_rate=0.05, random_state=seed, n_jobs=1, verbose=-1
        )
        model.fit(X[fit_idx], target[fit_idx])
        scores[score_idx] = model.predict_proba(X[score_idx])[:, 1]
    return float(roc_auc_score(target, scores))


def neighbour_table(
    analysis: pd.DataFrame, features: list[str], n_trials: int, seed: int
) -> pd.DataFrame:
    """Run `nearest_neighbour_audit` for every random protocol over repeated splits.

    Uses exactly the splits `etaudit.experiment.run_protocol` would use for the
    same seed (trial ``t`` draws from ``default_rng([seed, t])``), so these
    neighbours describe the same test sets the models are scored on.

    Returns:
        One row per test window per trial, with ``protocol``, ``trial`` and
        ``category`` alongside the audit columns.
    """
    from etaudit.splits import GROUP_COLUMN, RANDOM_PROTOCOLS

    X = analysis[features].to_numpy(dtype=float)
    meta = analysis[["conn_id", "file_name", "category"]]
    frames = []
    for protocol in RANDOM_PROTOCOLS:
        column = GROUP_COLUMN.get(protocol)
        groups = None if column is None else analysis[column]
        for t in range(n_trials):
            test = split_test_mask(analysis["category"], groups, np.random.default_rng([seed, t]))
            audit = nearest_neighbour_audit(X, meta, test)
            audit["category"] = analysis.loc[test, "category"].to_numpy()
            audit["protocol"] = str(protocol)
            audit["trial"] = t
            frames.append(audit)
    return pd.concat(frames, ignore_index=True)
