"""The grouped protocols keep groups whole and never empty a class's training set."""

import numpy as np
import pandas as pd
import pytest

from etaudit.splits import assert_groups_disjoint, split_test_mask


def _frame() -> pd.DataFrame:
    # Class A: 10 groups of 10 rows. Class B: 2 groups of 5 rows.
    a = pd.DataFrame({"label": "A", "group": np.repeat([f"a{i}" for i in range(10)], 10)})
    b = pd.DataFrame({"label": "B", "group": np.repeat(["b0", "b1"], 5)})
    return pd.concat([a, b], ignore_index=True)


def test_window_split_holds_out_the_exact_fraction_of_each_class():
    df = _frame()
    mask = split_test_mask(df["label"], None, np.random.default_rng(0), test_fraction=0.2)
    assert mask[df["label"] == "A"].sum() == 20
    assert mask[df["label"] == "B"].sum() == 2


def test_grouped_split_keeps_every_group_on_one_side():
    df = _frame()
    for seed in range(20):
        mask = split_test_mask(df["label"], df["group"], np.random.default_rng(seed), 0.2)
        assert_groups_disjoint(df["group"], mask)


def test_grouped_split_reaches_the_target_with_whole_groups():
    df = _frame()
    mask = split_test_mask(df["label"], df["group"], np.random.default_rng(1), 0.2)
    assert mask[df["label"] == "A"].sum() == 20  # exactly two groups of ten


def test_grouped_split_never_holds_out_every_group_of_a_class():
    df = _frame()
    for seed in range(20):
        mask = split_test_mask(df["label"], df["group"], np.random.default_rng(seed), 0.9)
        assert (~mask[df["label"] == "B"]).sum() == 5  # one of the two groups stays in training


def test_disjointness_check_catches_a_shared_group():
    groups = pd.Series(["g1", "g1", "g2"])
    with pytest.raises(AssertionError):
        assert_groups_disjoint(groups, np.array([True, False, False]))


def test_forward_split_holds_out_the_latest_files_of_each_class():
    from etaudit.splits import forward_test_mask

    df = pd.DataFrame(
        {
            "label": ["A"] * 10 + ["B"] * 4,
            "file": ["a1"] * 4 + ["a2"] * 4 + ["a3"] * 2 + ["b1"] * 2 + ["b2"] * 2,
            "start": [1.0] * 4 + [3.0] * 4 + [2.0] * 2 + [5.0] * 2 + [9.0] * 2,
        }
    )
    mask = forward_test_mask(df["label"], df["file"], df["start"], test_fraction=0.2)
    # Class A: latest file a2 (4 windows) reaches 20% of 10. Class B: b2 is latest.
    assert set(df.loc[mask, "file"]) == {"a2", "b2"}


def test_forward_split_keeps_one_file_of_each_class_for_training():
    from etaudit.splits import forward_test_mask

    df = pd.DataFrame({"label": ["A"] * 4, "file": ["a1", "a1", "a2", "a2"], "start": [1, 1, 2, 2]})
    mask = forward_test_mask(df["label"], df["file"], df["start"].astype(float), test_fraction=0.99)
    assert set(df.loc[~mask, "file"]) == {"a1"}
