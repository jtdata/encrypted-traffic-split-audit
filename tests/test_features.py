import numpy as np
import pytest

from etaudit.features import perturb, window_features


def _window():
    times = np.array([0.0, 0.5, 1.0, 7.0, 7.2, 20.0])
    sizes = np.array([100.0, 1500.0, 60.0, 60.0, 900.0, 100.0])
    outgoing = np.array([True, False, True, True, False, True])
    return times, sizes, outgoing


def test_active_and_idle_split_at_five_second_gaps():
    f = window_features(*_window())
    # gaps 6.0 and 12.8 exceed 5 s: idle 1.0 and 7.8; active runs 0-1.0, 7.0-7.2, 20.0
    assert f["idle_min"] == pytest.approx(1.0)
    assert f["idle_max"] == pytest.approx(7.8)
    assert f["active_max"] == pytest.approx(1.0)
    assert f["active_min"] == pytest.approx(0.0)


def test_counts_iat_and_the_released_bytes_quirk():
    times, sizes, outgoing = _window()
    f = window_features(times, sizes, outgoing)
    assert f["log_total_outgoing_packets"] == pytest.approx(np.log(4))
    assert f["log_total_outgoing_bytes"] == f["log_total_outgoing_packets"]
    assert f["flow_iat_max"] == pytest.approx(12.8)
    assert f["log_bytes_per_sec"] == pytest.approx(np.log(sizes.sum() / 40.96))


def test_relative_energy_sums_to_one_per_direction():
    f = window_features(*_window())
    for d in ("in", "out"):
        assert sum(f[f"{d}_rel_eng_{k}"] for k in range(13)) == pytest.approx(1.0)


def test_padding_makes_wavelet_features_ignore_sizes():
    times, sizes, outgoing = _window()
    a = window_features(*perturb(times, sizes, pad_to=1500.0), outgoing)
    b = window_features(*perturb(times, sizes * 0.5, pad_to=1500.0), outgoing)
    assert a == b


def test_jitter_delays_without_reordering_and_stays_in_the_window():
    times = np.sort(np.random.default_rng(0).uniform(0, 40.95, 500))
    new, _ = perturb(times, np.ones(500), np.random.default_rng(1), jitter=0.05)
    assert np.all(np.diff(new) >= 0)
    assert np.all(new >= times) and np.all(new < 40.96)
    assert (new - times).max() <= 0.05 + 1e-12


def test_jitter_needs_a_generator():
    with pytest.raises(ValueError):
        perturb(np.zeros(3), np.ones(3), jitter=0.01)
