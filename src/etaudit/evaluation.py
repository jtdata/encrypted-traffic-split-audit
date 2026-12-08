"""The metric set every result in this repo reports.

`docs/standards/validation.md` requires micro-F1 (for comparison with the
paper), macro-F1 and per-class recall beside it, and a calibration metric for
any model whose probabilities are used. One function computes all of them, so
no notebook can report a subset by accident.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, log_loss, recall_score


def score(
    y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray, classes: tuple[str, ...]
) -> dict[str, float]:
    """Micro-F1, macro-F1, log loss and per-class recall for one test set.

    Args:
        y_true, y_pred: integer class codes in the order of ``classes``.
        proba: predicted probabilities, one column per class in that order.
        classes: class names, used to name the per-class recalls.

    Micro-F1 equals accuracy when every window has exactly one label, which is
    why the paper can report either. Macro-F1 averages over classes with equal
    weight, so a failing minority class shows up in it.
    """
    labels = np.arange(len(classes))
    out = {
        "micro_f1": float(f1_score(y_true, y_pred, labels=labels, average="micro")),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-15, 1), labels=labels)),
    }
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out.update({f"recall_{c}": float(r) for c, r in zip(classes, recalls, strict=True)})
    return out


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Raw confusion counts, rows = true class, columns = predicted class."""
    return confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))


def row_normalise(counts: np.ndarray) -> np.ndarray:
    """Share of each true class predicted as each class, as in the paper's Fig. 4."""
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
