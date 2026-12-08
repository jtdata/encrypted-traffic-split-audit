"""Neural model families for notebook 05, with the same interface as LightGBM.

Each class has scikit-learn's ``fit(X, y)`` and ``predict_proba(X)``, so
`etaudit.experiment.run_protocol` treats them exactly as it treats LightGBM:
same splits, same seeds, same metrics. None is tuned. Their settings are fixed
here in advance, for the same reason LightGBM's are (ADR-0009, ADR-0012):
tuning on a leaky split tunes to the leak, and tuning per model would make the
comparison about tuning budgets.

* `PrototypicalNetwork` is the paper's model: an embedding network trained
  episodically, classifying by distance to class prototypes.
* `FeatureMLP` is the same embedding network trained as an ordinary softmax
  classifier. It separates "a neural network on these features" from
  "episodic prototype training", which the paper's model combines.
* `PacketSequenceCNN` reads the first packets of each window instead of the
  released features.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

#: Width of every hidden layer and of the embedding (the paper's E = 64).
HIDDEN = 64


def _encoder(n_features: int, dropout: float) -> nn.Sequential:
    """The paper's embedding network.

    Four fully connected hidden layers of 64 ReLU units, with 25% dropout
    between layers two and three and between three and four (Jorgensen et al.,
    Section V). The fourth layer's output is the 64-dimensional embedding.
    """
    return nn.Sequential(
        nn.Linear(n_features, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
    )


def _embed(net: nn.Module, X: np.ndarray, batch: int = 4096) -> torch.Tensor:
    """Run a network over ``X`` in evaluation mode, in batches, without gradients."""
    net.eval()
    with torch.no_grad():
        parts = [
            net(torch.as_tensor(X[i : i + batch], dtype=torch.float32))
            for i in range(0, len(X), batch)
        ]
    return torch.cat(parts)


def _probabilities(logits: torch.Tensor) -> np.ndarray:
    """Softmax in float64, so rows sum to one within scikit-learn's tolerance."""
    return torch.softmax(logits.double(), dim=1).numpy()


def _train_minibatch(
    net: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    generator: torch.Generator,
) -> None:
    """Standard minibatch cross-entropy training with Adam, a fixed number of epochs."""
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(Xt), generator=generator)
        for start in range(0, len(Xt), batch_size):
            idx = order[start : start + batch_size]
            optimiser.zero_grad()
            loss_fn(net(Xt[idx]), yt[idx]).backward()
            optimiser.step()


class PrototypicalNetwork:
    """The paper's classifier: prototypes in a learned embedding space.

    Training is episodic, as in the paper: each episode draws ``support``
    examples of every class, averages their embeddings into one prototype per
    class, and scores ``queries`` further training examples by softmax over
    negative squared Euclidean distance to the prototypes, with cross-entropy
    loss. The paper's counts are kept (20,000 episodes, 5 support examples per
    class, 512 queries). It does not state the optimiser, learning rate or
    feature scaling; Adam at 1e-3 and standardised features are used here.

    At prediction time each prototype is the mean embedding of all of that
    class's training windows rather than of five, so predictions do not depend
    on which five were drawn.

    Args:
        seed: seeds the episode sampling and the weight initialisation.
        episodes, support, queries: the episodic schedule.
        lr: Adam learning rate.
        dropout: dropout rate in the embedding network.
    """

    def __init__(
        self,
        seed: int,
        episodes: int = 20_000,
        support: int = 5,
        queries: int = 512,
        lr: float = 1e-3,
        dropout: float = 0.25,
    ) -> None:
        self.seed = seed
        self.episodes = episodes
        self.support = support
        self.queries = queries
        self.lr = lr
        self.dropout = dropout

    def fit(self, X: np.ndarray, y: np.ndarray) -> PrototypicalNetwork:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.scaler_ = StandardScaler().fit(X)
        Xt = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32)
        self.classes_ = np.unique(y)
        by_class = [np.flatnonzero(y == c) for c in self.classes_]
        y_index = np.searchsorted(self.classes_, y)
        self.net_ = _encoder(X.shape[1], self.dropout)
        optimiser = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        self.net_.train()
        for _ in range(self.episodes):
            support = np.concatenate(
                [
                    rng.choice(rows, self.support, replace=len(rows) < self.support)
                    for rows in by_class
                ]
            )
            query = rng.integers(0, len(Xt), self.queries)
            embedded = self.net_(Xt[np.concatenate([support, query])])
            prototypes = embedded[: len(support)].view(len(by_class), self.support, -1).mean(dim=1)
            logits = -torch.cdist(embedded[len(support) :], prototypes).pow(2)
            optimiser.zero_grad()
            loss_fn(logits, torch.as_tensor(y_index[query])).backward()
            optimiser.step()
        embedded = _embed(self.net_, self.scaler_.transform(X))
        self.prototypes_ = torch.stack(
            [embedded[torch.as_tensor(rows)].mean(dim=0) for rows in by_class]
        )
        return self

    def embed(self, X: np.ndarray) -> np.ndarray:
        """The 64-dimensional embedding, for the uncertainty work in notebook 06."""
        return _embed(self.net_, self.scaler_.transform(X)).numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        embedded = _embed(self.net_, self.scaler_.transform(X))
        logits = -torch.cdist(embedded, self.prototypes_).pow(2)
        return _probabilities(logits)


class FeatureMLP:
    """The paper's embedding network with a softmax layer, trained the ordinary way.

    Identical inputs and layers to `PrototypicalNetwork`, plus one linear
    output layer; minibatch cross-entropy with Adam at 1e-3, batch 256, for a
    fixed 30 epochs. If this matches the prototypical network, the paper's
    episodic training is not what drives its accuracy.
    """

    def __init__(self, seed: int, epochs: int = 30, batch_size: int = 256, lr: float = 1e-3):
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def fit(self, X: np.ndarray, y: np.ndarray) -> FeatureMLP:
        torch.manual_seed(self.seed)
        self.scaler_ = StandardScaler().fit(X)
        self.classes_ = np.unique(y)
        self.net_ = nn.Sequential(_encoder(X.shape[1], 0.25), nn.Linear(HIDDEN, len(self.classes_)))
        generator = torch.Generator().manual_seed(self.seed)
        _train_minibatch(
            self.net_,
            self.scaler_.transform(X),
            np.searchsorted(self.classes_, y),
            self.epochs,
            self.batch_size,
            self.lr,
            generator,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _probabilities(_embed(self.net_, self.scaler_.transform(X)))


class _SequenceNet(nn.Module):
    """Three 1-D convolutions over packets, then global max and mean pooling."""

    def __init__(self, channels: int, n_classes: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, HIDDEN), nn.ReLU(), nn.Dropout(0.25), nn.Linear(HIDDEN, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([h.amax(dim=2), h.mean(dim=2)], dim=1))


class PacketSequenceCNN:
    """A small 1-D CNN over each window's first packets (`etaudit.sequences`).

    Input is ``(n, length, 3)``: size, direction and gap per packet. Each
    channel is standardised with training-set statistics. Minibatch
    cross-entropy with Adam at 1e-3, batch 128, for a fixed 15 epochs. Global
    pooling makes the prediction depend on which packet patterns occur, not
    where in the window they occur.
    """

    def __init__(self, seed: int, epochs: int = 15, batch_size: int = 128, lr: float = 1e-3):
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> PacketSequenceCNN:
        torch.manual_seed(self.seed)
        self.mean_ = X.mean(axis=(0, 1))
        self.std_ = X.std(axis=(0, 1)) + 1e-6
        self.classes_ = np.unique(y)
        self.net_ = _SequenceNet(X.shape[2], len(self.classes_))
        generator = torch.Generator().manual_seed(self.seed)
        _train_minibatch(
            self.net_,
            self._scale(X),
            np.searchsorted(self.classes_, y),
            self.epochs,
            self.batch_size,
            self.lr,
            generator,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _probabilities(_embed(self.net_, self._scale(X), batch=1024))


class _PacketAndFlowNet(nn.Module):
    """`_SequenceNet` over the packets plus a small MLP over flow statistics."""

    def __init__(self, n_packets: int, channels: int, n_stats: int, n_classes: int) -> None:
        super().__init__()
        self.n_packets, self.channels = n_packets, channels
        self.packets = _SequenceNet(channels, 128)
        self.stats = nn.Sequential(
            nn.Linear(n_stats, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU()
        )
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.25), nn.Linear(256, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        split = self.n_packets * self.channels
        packets = x[:, :split].reshape(-1, self.n_packets, self.channels)
        return self.head(torch.cat([self.packets(packets), self.stats(x[:, split:])], dim=1))


class PacketAndFlowCNN:
    """Notebook 08's model: packet sequence and flow statistics together.

    Input is a flat float array per flow: the first ``n_packets * channels``
    columns are the packet sequence in packet-major order (packet 1's
    channels, then packet 2's), the rest are flow statistics. Packet channels
    are standardised with training statistics over all packets; flow
    statistics are ``log1p``-transformed (they are counts, bytes and
    durations) and standardised per column. The packet branch is notebook 05's
    CNN with a 128-unit output; the statistics branch two 128-unit layers; a
    linear layer over both makes the prediction. Minibatch cross-entropy with
    Adam at 1e-3, batch 256, a fixed 15 epochs, untuned (ADR-0016).
    """

    def __init__(
        self,
        seed: int,
        n_packets: int = 30,
        channels: int = 3,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
    ):
        self.seed = seed
        self.n_packets = n_packets
        self.channels = channels
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        split = self.n_packets * self.channels
        packets = X[:, :split].reshape(len(X), self.n_packets, self.channels)
        packets = (packets - self.packet_mean_) / self.packet_std_
        stats = (np.log1p(np.clip(X[:, split:], 0, None)) - self.stats_mean_) / self.stats_std_
        return np.concatenate([packets.reshape(len(X), -1), stats], axis=1).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> PacketAndFlowCNN:
        torch.manual_seed(self.seed)
        split = self.n_packets * self.channels
        packets = X[:, :split].reshape(len(X), self.n_packets, self.channels)
        self.packet_mean_ = packets.mean(axis=(0, 1))
        self.packet_std_ = packets.std(axis=(0, 1)) + 1e-6
        stats = np.log1p(np.clip(X[:, split:], 0, None))
        self.stats_mean_ = stats.mean(axis=0)
        self.stats_std_ = stats.std(axis=0) + 1e-6
        self.classes_ = np.unique(y)
        self.net_ = _PacketAndFlowNet(
            self.n_packets, self.channels, X.shape[1] - split, len(self.classes_)
        )
        generator = torch.Generator().manual_seed(self.seed)
        _train_minibatch(
            self.net_,
            self._prepare(X),
            np.searchsorted(self.classes_, y),
            self.epochs,
            self.batch_size,
            self.lr,
            generator,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _probabilities(_embed(self.net_, self._prepare(X), batch=4096))
