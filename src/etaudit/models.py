"""The model family shared by every split-protocol comparison.

Notebooks 02 to 04 compare protocols, not models, so they must use one model
with fixed settings: if the model changed between protocols, the gap would mix
a modelling effect into a validation effect. LightGBM is that model (ADR-0009).
Notebook 05 is where model families are compared.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

#: Columns of the analysis table that are identity or label, never features.
META_COLUMNS = (
    "feature_row",
    "labels",
    "conn_id",
    "file_name",
    "app",
    "category",
    "vpn",
    "capture_start",
)


def feature_columns(analysis: pd.DataFrame) -> list[str]:
    """The released numeric features, minus any that are constant.

    Constant columns carry no information and are dropped here, once, so every
    notebook uses the same feature list. In the linked VNAT population four of
    the 129 are constant (`docs/data/vnat.md`).
    """
    candidates = [c for c in analysis.columns if c not in META_COLUMNS]
    numeric = analysis[candidates].astype(float)
    return [c for c in candidates if numeric[c].std() > 0]


def make_lgbm(seed: int) -> LGBMClassifier:
    """LightGBM with fixed, untuned settings.

    Deliberately untuned: tuning on a random window split would tune to the
    leak this project measures. The settings are LightGBM's defaults except a
    smaller learning rate with more trees (a standard, robust pairing) and
    one thread per fit so results do not depend on the machine's core count.
    """
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def class_index(labels: pd.Series, classes: tuple[str, ...]) -> np.ndarray:
    """Integer codes for labels in a fixed class order, so every model agrees on columns."""
    codes = pd.Categorical(labels, categories=list(classes)).codes
    if (codes < 0).any():
        raise ValueError("a label is not one of the known classes")
    return codes.astype(int)
