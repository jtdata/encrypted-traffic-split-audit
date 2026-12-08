import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from etaudit.intervals import (
    f1_scores,
    group_bootstrap,
    paired_group_bootstrap,
    percentile_interval,
)


def test_fast_f1_matches_scikit_learn_including_absent_classes():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 4, 300)
    y_pred = np.where(rng.random(300) < 0.7, y_true, rng.integers(0, 4, 300))
    y_true[y_true == 3] = 2  # class 3 absent from truth, may still be predicted
    micro, macro = f1_scores(y_true, y_pred, 5)  # class 4 absent from both
    assert np.isclose(micro, f1_score(y_true, y_pred, average="micro"))
    assert np.isclose(
        macro, f1_score(y_true, y_pred, labels=range(5), average="macro", zero_division=0)
    )


def test_bootstrap_keeps_a_files_windows_together():
    # Two files: file x all correct, file y all wrong. Any resample is a mix of
    # whole files, so micro-F1 can only be 0, 0.5 or 1 when the files are equal size.
    preds = pd.DataFrame(
        {"trial": 0, "row": range(4), "y_true": [0, 0, 1, 1], "y_pred": [0, 0, 0, 0]}
    )
    groups = pd.Series(["x", "x", "y", "y"])
    draws = group_bootstrap(preds, groups, 2, 200, np.random.default_rng(0))
    assert set(np.round(draws["micro_f1"], 6)) <= {0.0, 0.5, 1.0}


def test_percentile_interval():
    lo, hi = percentile_interval(pd.Series(np.arange(101.0)), 0.9)
    assert np.isclose(lo, 5.0) and np.isclose(hi, 95.0)


def test_paired_bootstrap_scores_models_on_the_same_files():
    preds = pd.DataFrame(
        {"trial": 0, "row": range(4), "y_true": [0, 0, 1, 1], "y_pred": [0, 0, 1, 1]}
    )
    wrong = preds.assign(y_pred=[1, 1, 1, 1])
    groups = pd.Series(["x", "x", "y", "y"])
    draws = paired_group_bootstrap(
        {"right": preds, "half": wrong}, groups, 2, 100, np.random.default_rng(0)
    )
    wide = draws.pivot_table(index="draw", columns="model", values="micro_f1")
    assert (wide["right"] == 1.0).all()
    # "half" is right on file y only, so its score is the share of drawn windows from y.
    assert set(np.round(wide["half"], 6)) <= {0.0, 0.5, 1.0}


def test_paired_bootstrap_refuses_different_test_sets():
    preds = pd.DataFrame({"trial": 0, "row": range(2), "y_true": [0, 1], "y_pred": [0, 1]})
    other = preds.assign(row=[2, 3])
    groups = pd.Series(["x", "x", "y", "y"])
    with pytest.raises(ValueError, match="same test sets"):
        paired_group_bootstrap({"a": preds, "b": other}, groups, 2, 5, np.random.default_rng(0))
