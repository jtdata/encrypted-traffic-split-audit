"""The protocol runner is reproducible and measures shared groups correctly."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from etaudit.config import CLASSES
from etaudit.experiment import run_protocol, shared_group_share
from etaudit.splits import Protocol


def _toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for ci, cls in enumerate(CLASSES):
        for f in range(4):
            for k in range(3):
                for _ in range(5):
                    rows.append(
                        {
                            "category": cls,
                            "file_name": f"{cls}_f{f}",
                            "conn_id": f"{cls}_f{f}_k{k}",
                            "x": ci + rng.normal(0, 0.1),
                        }
                    )
    return pd.DataFrame(rows)


def test_capture_protocol_shares_no_connection_or_capture_with_training():
    toy = _toy()
    res = run_protocol(
        toy, ["x"], Protocol.CAPTURE, lambda s: DummyClassifier(strategy="prior"), n_trials=3
    )
    assert (res.trials["test_share_same_capture_in_train"] == 0).all()
    assert (res.trials["test_share_same_connection_in_train"] == 0).all()


def test_window_protocol_leaks_sessions_into_training():
    toy = _toy()
    res = run_protocol(
        toy, ["x"], Protocol.WINDOW, lambda s: DummyClassifier(strategy="prior"), n_trials=3
    )
    assert (res.trials["test_share_same_connection_in_train"] > 0.5).all()


def test_trials_are_reproducible_from_the_seed():
    toy = _toy()
    a = run_protocol(toy, ["x"], Protocol.CONNECTION, lambda s: DummyClassifier(), n_trials=2)
    b = run_protocol(toy, ["x"], Protocol.CONNECTION, lambda s: DummyClassifier(), n_trials=2)
    pd.testing.assert_frame_equal(a.trials, b.trials)


def test_shared_group_share_hand_case():
    df = pd.DataFrame({"g": ["a", "a", "b", "c"]})
    test = np.array([False, True, True, False])
    assert shared_group_share(df, test, "g") == 0.5


def test_alternative_inputs_get_the_same_splits_and_probabilities_are_kept():
    toy = _toy()
    factory = lambda s: DummyClassifier(strategy="prior")  # noqa: E731
    by_feature = run_protocol(toy, ["x"], Protocol.CAPTURE, factory, n_trials=2)
    inputs = np.zeros((len(toy), 4, 3))
    by_input = run_protocol(toy, [], Protocol.CAPTURE, factory, n_trials=2, inputs=inputs)
    assert by_feature.predictions["row"].equals(by_input.predictions["row"])
    probs = by_input.predictions[[f"p_{k}" for k in range(len(CLASSES))]]
    assert np.allclose(probs.sum(axis=1), 1)


def test_inputs_must_align_with_the_analysis_table():
    toy = _toy()
    with pytest.raises(ValueError, match="one row per"):
        run_protocol(toy, [], Protocol.CAPTURE, DummyClassifier, inputs=np.zeros((3, 2)))


def test_shift_with_identical_inputs_reproduces_run_protocol():
    from etaudit.robustness import run_shift

    toy = _toy()
    factory = lambda s: DummyClassifier(strategy="prior")  # noqa: E731
    base = run_protocol(toy, ["x"], Protocol.CAPTURE, factory, n_trials=2)
    X = toy[["x"]].to_numpy(dtype=float)
    shift = run_shift(toy, Protocol.CAPTURE, factory, X, {"same": X}, n_trials=2)
    assert np.allclose(shift["micro_f1"], base.trials["micro_f1"])
