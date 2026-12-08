"""Fingerprint measurements behave correctly on data with known structure."""

import numpy as np
import pandas as pd

from etaudit.fingerprints import adversarial_auc, capture_identification, nearest_neighbour_audit


def test_nearest_neighbour_finds_the_sibling_window_of_the_same_connection():
    # Two connections far apart in feature space, two windows each; one window
    # of each is in test, so its nearest training window is its own sibling.
    X = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]])
    meta = pd.DataFrame(
        {"conn_id": [1, 1, 2, 2], "file_name": ["a", "a", "b", "b"], "category": ["X"] * 4}
    )
    audit = nearest_neighbour_audit(X, meta, np.array([False, True, False, True]))
    assert audit["same_connection"].all()
    assert audit["same_capture"].all()


def test_nearest_neighbour_scaler_is_fitted_on_training_rows_only():
    # Training rows span 0..2 on feature 0. A test row at 100 is far away, and
    # stays far away: if the scaler had seen it, the distance would shrink.
    X = np.array([[0.0], [1.0], [2.0], [100.0]])
    meta = pd.DataFrame({"conn_id": [1, 2, 3, 4], "file_name": list("abcd"), "category": ["X"] * 4})
    audit = nearest_neighbour_audit(X, meta, np.array([False, False, False, True]))
    train_sd = np.std([0.0, 1.0, 2.0])
    assert np.isclose(audit.loc[0, "distance"], (100.0 - 2.0) / train_sd)


def test_adversarial_auc_is_near_half_for_a_random_split_and_high_for_a_shifted_one():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    random_mask = rng.random(600) < 0.3
    assert abs(adversarial_auc(X, random_mask, seed=0) - 0.5) < 0.1
    shifted = X.copy()
    shifted[random_mask, 0] += 5.0
    assert adversarial_auc(shifted, random_mask, seed=0) > 0.95


def test_capture_identification_separates_fingerprinted_from_lookalike_recordings():
    rng = np.random.default_rng(1)
    # Class A: two recordings far apart (fingerprinted). Class B: two recordings
    # drawn from the same distribution (look-alikes).
    files = np.repeat(["a0", "a1", "b0", "b1"], 50)
    cats = np.repeat(["A", "A", "B", "B"], 50)
    centre = {"a0": 0.0, "a1": 5.0, "b0": 20.0, "b1": 20.0}
    X = np.array([[centre[f] + rng.normal(0, 0.3)] for f in files])
    meta = pd.DataFrame({"conn_id": np.arange(200), "file_name": files, "category": cats})
    out = capture_identification(X, meta, seed=0, min_windows=20)
    assert out.loc["A", "nearest_neighbour_identifies"] > 0.95
    assert out.loc["A", "class_known_baseline"] == 0.5
    assert out.loc["A", "recordings"] == 2
    assert 0.2 < out.loc["B", "nearest_neighbour_identifies"] < 0.8
