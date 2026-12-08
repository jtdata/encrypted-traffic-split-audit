"""Train/test split protocols, from the paper's to the strictest.

Every protocol holds out about `TEST_FRACTION` of *each class*, so they differ
only in what is held out together:

* ``WINDOW``: individual windows at random (stratified by class). This is the
  paper's protocol. Windows of one connection land on both sides of the split.
* ``CONNECTION``: whole connections. No session contributes to both sides.
* ``CAPTURE``: whole capture files. The test traffic comes from recordings the
  model never saw, which is the closest of the three to deployment.
* ``FORWARD``: whole capture files again, but the *latest* recordings of each
  class rather than random ones, so training is strictly earlier than test
  within every class. It is deterministic, so it has one split, not ten
  (ADR-0004 explains why it is an extra protocol rather than the default).

Grouped protocols cannot hit the target fraction exactly, because groups come
in fixed sizes. `split_test_mask` adds shuffled groups until the class reaches
the target, and always leaves at least one group of every class in training,
since a class with no training data cannot be scored at all.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
import pandas as pd

from etaudit.config import TEST_FRACTION


class Protocol(StrEnum):
    WINDOW = "window"
    CONNECTION = "connection"
    CAPTURE = "capture"
    FORWARD = "forward"


#: The protocols that draw a random split per trial.
RANDOM_PROTOCOLS = (Protocol.WINDOW, Protocol.CONNECTION, Protocol.CAPTURE)

#: Which column of the window table defines a group under each protocol.
GROUP_COLUMN = {
    Protocol.CONNECTION: "conn_id",
    Protocol.CAPTURE: "file_name",
    Protocol.FORWARD: "file_name",
}


def split_test_mask(
    labels: pd.Series,
    groups: pd.Series | None,
    rng: np.random.Generator,
    test_fraction: float = TEST_FRACTION,
) -> np.ndarray:
    """Boolean mask of test rows, stratified by class, optionally grouped.

    Args:
        labels: class of each row.
        groups: group of each row, or ``None`` for a plain stratified window
            split. Rows sharing a group always fall on the same side.
        rng: the random generator, passed explicitly so a trial is reproducible
            from its seed alone.
        test_fraction: target share of each class held out.

    Returns:
        ``True`` for test rows, aligned with ``labels``.
    """
    labels = labels.reset_index(drop=True)
    mask = np.zeros(len(labels), dtype=bool)
    for _, idx in labels.groupby(labels, sort=True).indices.items():
        if groups is None:
            n_test = round(test_fraction * len(idx))
            mask[rng.choice(idx, size=n_test, replace=False)] = True
            continue
        g = groups.reset_index(drop=True).iloc[idx]
        sizes = g.value_counts()
        order = rng.permutation(sizes.index.to_numpy())
        cumulative = sizes.loc[order].cumsum().to_numpy()
        # Smallest number of shuffled groups that reaches the target...
        n_groups = int(np.searchsorted(cumulative, test_fraction * len(idx))) + 1
        # ...but never every group of the class.
        n_groups = min(n_groups, len(order) - 1)
        held_out = set(order[:n_groups])
        mask[idx[g.isin(held_out).to_numpy()]] = True
    return mask


def assert_groups_disjoint(groups: pd.Series, test_mask: np.ndarray) -> None:
    """Raise if any group has rows on both sides of the split.

    Cheap enough to call after every grouped split, which turns the one
    property a grouped protocol exists to guarantee into a checked invariant.
    """
    train_groups = set(groups[~test_mask])
    leaked = train_groups.intersection(groups[test_mask])
    if leaked:
        raise AssertionError(f"{len(leaked)} groups appear in both train and test")


def forward_test_mask(
    labels: pd.Series,
    files: pd.Series,
    capture_start: pd.Series,
    test_fraction: float = TEST_FRACTION,
) -> np.ndarray:
    """Hold out each class's latest capture files, about ``test_fraction`` of its windows.

    Files are ordered by start time within each class and taken from the most
    recent backwards until the class reaches the target share, always leaving
    at least one file for training. Every training file of a class therefore
    started before every test file of that class. Classes are not compared
    with each other in time, because VNAT recorded them separately (ADR-0004).
    """
    labels = labels.reset_index(drop=True)
    files = files.reset_index(drop=True)
    starts = capture_start.reset_index(drop=True).groupby(files).min()
    mask = np.zeros(len(labels), dtype=bool)
    for _, idx in labels.groupby(labels, sort=True).indices.items():
        f = files.iloc[idx]
        sizes = f.value_counts()
        order = starts.loc[sizes.index].sort_values(ascending=False).index.to_numpy()
        cumulative = sizes.loc[order].cumsum().to_numpy()
        n_files = int(np.searchsorted(cumulative, test_fraction * len(idx))) + 1
        n_files = min(n_files, len(order) - 1)
        mask[idx[f.isin(set(order[:n_files])).to_numpy()]] = True
    return mask
