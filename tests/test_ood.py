import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from etaudit.config import CLASSES
from etaudit.ood import (
    OodModel,
    cached_leave_one_app_out,
    calibrated_flag_rates,
    conformal_p_values,
    conformal_sets,
    conformal_table,
    detection_table,
    mahalanobis_scores,
    ood_roles,
    run_leave_one_app_out,
)


def _toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    apps = {
        "C2": ["ssh", "rdp"],
        "CHAT": ["chat"],
        "FILE_TRANSFER": ["scp"],
        "STREAMING": ["yt", "nf"],
        "VOIP": ["voip"],
    }
    for ci, cls in enumerate(CLASSES):
        for app in apps[cls]:
            for f in range(5):
                for _ in range(6):
                    rows.append(
                        {
                            "category": cls,
                            "app": app,
                            "file_name": f"{app}_f{f}",
                            "x0": ci + rng.normal(0, 0.2),
                            "x1": rng.normal(0, 0.2),
                        }
                    )
    return pd.DataFrame(rows)


def test_roles_hold_out_the_app_and_keep_recordings_apart():
    toy = _toy()
    role = ood_roles(toy, "yt", np.random.default_rng(1))
    assert set(role.unique()) == {"fit", "window_cal", "recording_cal", "id_test", "ood"}
    assert (role[toy["app"] == "yt"] == "ood").all()
    fit_files = set(toy.loc[role == "fit", "file_name"])
    for held in ("id_test", "recording_cal"):
        assert not fit_files & set(toy.loc[role == held, "file_name"])
    # window calibration shares recordings with the fit set, by design
    assert fit_files & set(toy.loc[role == "window_cal", "file_name"])


def test_conformal_p_values_hand_case():
    cal = np.array([1.0, 2.0, 3.0, 4.0])
    p = conformal_p_values(cal, np.zeros(4, int), np.array([0.5, 3.0, 9.0]), np.zeros(3, int))
    assert np.allclose(p, [5 / 5, 3 / 5, 1 / 5])


def test_conformal_sets_cover_exchangeable_data():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 3, n)
    proba = rng.dirichlet(np.ones(3), n)
    proba[np.arange(n), y] += 1.0
    proba /= proba.sum(axis=1, keepdims=True)
    sets = conformal_sets(proba[:2000], y[:2000], proba[2000:], 0.1)
    coverage = sets[np.arange(2000), y[2000:]].mean()
    assert 0.88 <= coverage <= 0.93


def test_mahalanobis_is_larger_far_from_the_classes():
    rng = np.random.default_rng(0)
    ref = np.vstack([rng.normal(0, 1, (200, 3)), rng.normal(5, 1, (200, 3))])
    labels = np.repeat([0, 1], 200)
    md, rmd = mahalanobis_scores(ref, labels, np.array([[0.0, 0, 0], [20.0, -20, 20]]))
    assert md[1] > md[0] and rmd[1] > rmd[0]


def test_end_to_end_on_toy_data():
    toy = _toy()
    X = toy[["x0", "x1"]].to_numpy()
    model = OodModel("logreg", lambda s: LogisticRegression(max_iter=500), X)
    results = run_leave_one_app_out(toy, [model], apps=["voip", "yt"], n_trials=1)
    assert set(results["role"]) == {"window_cal", "recording_cal", "id_test", "ood"}
    probs = results[[f"p_{k}" for k in range(len(CLASSES))]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1)
    voip = results[results["app"] == "voip"]
    assert (voip["p_4"] == 0).all()  # the held-out class gets no probability
    assert len(detection_table(results)) == 2
    assert len(calibrated_flag_rates(results)) == 4
    assert len(conformal_table(results)) == 4


def test_cache_reuses_results_and_reruns_when_the_key_changes(tmp_path):
    toy = _toy()
    X = toy[["x0", "x1"]].to_numpy()
    calls = []

    def factory(seed):
        calls.append(seed)
        return LogisticRegression(max_iter=500)

    model = OodModel("logreg", factory, X)
    path = tmp_path / "ood.parquet"
    first = cached_leave_one_app_out(toy, [model], path, apps=["voip"], n_trials=1)
    n = len(calls)
    second = cached_leave_one_app_out(toy, [model], path, apps=["voip"], n_trials=1)
    assert len(calls) == n
    pd.testing.assert_frame_equal(first, second)
    cached_leave_one_app_out(toy, [model], path, apps=["voip"], n_trials=2)
    assert len(calls) > n


def test_a_unit_holds_out_a_whole_class():
    toy = _toy()
    role = ood_roles(toy, "ssh+rdp", np.random.default_rng(1))
    assert (role[toy["category"] == "C2"] == "ood").all()
    assert (role[toy["category"] != "C2"] != "ood").all()
