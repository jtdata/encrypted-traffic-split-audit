import numpy as np

from etaudit.evaluation import confusion_counts, row_normalise, score

CLASSES = ("A", "B", "C")


def test_score_on_a_hand_computed_case():
    # 5 windows: A,A,B,B,C predicted A,B,B,B,A.
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 0])
    proba = np.eye(3)[y_pred] * 0.8 + 0.2 / 3
    s = score(y_true, y_pred, proba, CLASSES)
    assert s["micro_f1"] == 3 / 5
    assert s["recall_A"] == 0.5
    assert s["recall_B"] == 1.0
    assert s["recall_C"] == 0.0
    # F1: A = 2*0.5*0.5/(1) = 0.5; B = precision 2/3, recall 1 -> 0.8; C = 0.
    assert np.isclose(s["macro_f1"], (0.5 + 0.8 + 0.0) / 3)


def test_row_normalised_confusion_sums_to_one_per_present_class():
    counts = confusion_counts(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    norm = row_normalise(counts)
    assert norm[0].tolist() == [0.5, 0.5, 0.0]
    assert norm[2].tolist() == [0.0, 0.0, 0.0]  # absent class: zeros, not NaN
