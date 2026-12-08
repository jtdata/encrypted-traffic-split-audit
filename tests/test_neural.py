import numpy as np
import pytest

torch = pytest.importorskip("torch")

from etaudit.neural import FeatureMLP, PacketSequenceCNN, PrototypicalNetwork  # noqa: E402


def _blobs(n=300, d=6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, d)) + y[:, None] * 3.0
    return X, y


@pytest.mark.parametrize(
    "model",
    [
        PrototypicalNetwork(0, episodes=200, queries=64),
        FeatureMLP(0, epochs=20),
    ],
)
def test_feature_models_learn_separable_classes(model):
    X, y = _blobs()
    proba = model.fit(X, y).predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    assert (proba.argmax(axis=1) == y).mean() > 0.9


def test_prototypical_network_is_reproducible_from_its_seed():
    X, y = _blobs()
    a = PrototypicalNetwork(3, episodes=50, queries=32).fit(X, y).predict_proba(X)
    b = PrototypicalNetwork(3, episodes=50, queries=32).fit(X, y).predict_proba(X)
    assert np.allclose(a, b)


def test_sequence_cnn_reads_packet_patterns():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    X = rng.normal(scale=0.1, size=(200, 16, 3)).astype(np.float32)
    X[y == 1, :, 0] += 1.0  # class 1 sends bigger packets
    proba = PacketSequenceCNN(0, epochs=5).fit(X, y).predict_proba(X)
    assert (proba.argmax(axis=1) == y).mean() > 0.9


def test_packet_and_flow_cnn_uses_both_inputs():
    from etaudit.neural import PacketAndFlowCNN

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    packets = rng.normal(size=(300, 4 * 3))
    stats = rng.uniform(1, 10, size=(300, 2))
    stats[y == 1, 0] *= 100  # class 1 moves more bytes
    X = np.concatenate([packets, stats], axis=1).astype(np.float32)
    model = PacketAndFlowCNN(0, n_packets=4, epochs=10).fit(X, y)
    assert (model.predict_proba(X).argmax(axis=1) == y).mean() > 0.9
