import numpy as np
import pandas as pd
import pytest

from etaudit.cesnet import (
    N_PACKETS,
    model_inputs,
    run_month,
    score_present,
    server_test_mask,
)


def test_server_split_keeps_servers_whole():
    servers = pd.Series(np.random.default_rng(0).integers(0, 50, 2000).astype(str))
    mask = server_test_mask(servers, np.random.default_rng(1), 0.2)
    assert not set(servers[mask]) & set(servers[~mask])
    assert 0.15 < mask.mean() < 0.35


def test_score_ignores_absent_services_and_counts_unknown_predictions_wrong():
    y_true = np.array(["a", "a", "b", "b"])
    y_pred = np.array(["a", "a", "b", "z"])  # z is not in the test set
    micro, macro = score_present(y_true, y_pred)
    assert micro == pytest.approx(0.75)
    # F1(a) = 1, F1(b) = 2*1/(1+2) = 2/3
    assert macro == pytest.approx((1 + 2 / 3) / 2)


def _toy_sample(n=600):
    rng = np.random.default_rng(0)
    frame = {"APP": rng.choice(["x", "y"], n), "DST_IP": rng.integers(0, 30, n).astype(str)}
    frame["month"] = np.where(np.arange(n) < n // 2, 4, 5)
    for i in range(1, N_PACKETS + 1):
        frame[f"SIZE_{i}"] = rng.integers(40, 1500, n).astype(float)
        frame[f"DIR_{i}"] = rng.choice([-1.0, 1.0], n)
        frame[f"IPT_{i}"] = rng.integers(0, 100, n).astype(float)
    for c in ("BYTES", "PACKETS"):
        frame[c] = rng.integers(1, 1000, n).astype(float)
    return pd.DataFrame(frame)


def test_inputs_layout():
    sample = _toy_sample()
    X = model_inputs(sample)
    assert X.shape == (len(sample), N_PACKETS * 3 + 2)
    assert np.allclose(X[:, 1], sample["DIR_1"])  # packet-major: size, dir, gap


def test_random_protocol_also_scores_other_months():
    from sklearn.dummy import DummyClassifier

    sample = _toy_sample()
    X = model_inputs(sample)
    out = run_month(sample, X, 4, "random", lambda s: DummyClassifier(), n_trials=1)
    assert set(out["protocol"]) == {"random", "temporal"}
    assert (out.loc[out["protocol"] == "temporal", "month"] == 5).all()
    server = run_month(sample, X, 4, "server", lambda s: DummyClassifier(), n_trials=1)
    assert not server["seen_server"].any()


def test_server_bootstrap_is_exact_when_every_prediction_is_right():
    from etaudit.cesnet import server_bootstrap

    scored = pd.DataFrame(
        {"trial": 0, "row": range(6), "y_true": list("aabbcc"), "y_pred": list("aabbcc")}
    )
    servers = np.array(["s1", "s1", "s2", "s3", "s4", "s4"])
    draws = server_bootstrap(scored, servers, 20, np.random.default_rng(0))
    assert (draws["micro_f1"] == 1.0).all()


def test_server_bootstrap_centres_on_the_pooled_score_across_trials():
    from etaudit.cesnet import server_bootstrap

    rng = np.random.default_rng(0)
    n = 4000
    servers = rng.integers(0, 200, n).astype(str)
    y_true = rng.choice(list("abcd"), n)
    # trial 1 is perfect, trial 0 is always wrong: indexing mistakes would mix them up
    trial = np.repeat([0, 1], n // 2)
    y_pred = np.where(trial == 1, y_true, "z")
    scored = pd.DataFrame({"trial": trial, "row": np.arange(n), "y_true": y_true, "y_pred": y_pred})
    draws = server_bootstrap(scored, servers, 200, np.random.default_rng(1))
    assert abs(draws["micro_f1"].mean() - 0.5) < 0.02
