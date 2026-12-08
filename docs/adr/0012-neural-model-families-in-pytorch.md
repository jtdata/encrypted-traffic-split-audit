# ADR-0012: Notebook 05's neural models are fixed in advance and built in PyTorch

- **Status:** Accepted
- **Date:** 2026-12-04
- **Deciders:** JT Moeller

## Context

Notebook 05 asks whether the gap notebook 04 measured belongs to LightGBM or
to the task. That needs model families that differ from LightGBM in what they
read and how they learn: the paper's prototypical network (its own model), and
a model that reads packets instead of the released summary features. Both are
neural networks, which the project's dependencies cannot fit. The comparison
is also only fair if no model gets a tuning budget the others lack
(ADR-0009's argument, applied across families).

## Decision

1. **PyTorch** is added as a dependency, CPU only. It replaces nothing: no
   existing dependency fits neural networks with custom training loops.
2. **Three neural models** live in `etaudit.neural`, with scikit-learn's
   `fit` / `predict_proba` interface so `run_protocol` treats them like
   LightGBM:
   - `PrototypicalNetwork`: the paper's embedding network (four 64-unit ReLU
     layers, 25% dropout between layers two to four, 64-dimensional
     embedding) trained episodically with the paper's counts (20,000 episodes,
     5 support examples per class, 512 queries). The paper does not state the
     optimiser, learning rate or feature scaling; Adam at 1e-3 and
     standardised features are used. Prediction uses prototypes from all
     training windows, not five.
   - `FeatureMLP`: the same network with a softmax layer, trained by ordinary
     minibatch cross-entropy, to separate the architecture from the episodic
     training.
   - `PacketSequenceCNN`: a small 1-D CNN over the first 128 packets of each
     window (size, direction, gap), built by `etaudit.sequences` from the same
     rebuilt windows as the features.
3. **Settings are fixed in code before any result** and none is tuned: epoch
   counts, learning rates and widths are the values in `etaudit.neural`.
   There is no early stopping, because a validation set would have to be
   carved from training recordings and its size would become one more choice.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| scikit-learn `MLPClassifier` | No new dependency | Cannot train episodically or produce the embedding notebook 06 needs |
| JAX | Smaller CPU install on Linux | Less familiar to most readers; PyTorch is the field's default for traffic classification code |
| A transformer over packet sequences | Strongest recent results on large traffic datasets | Too little data in VNAT (162 linked recordings) to train one from scratch fairly; belongs with the larger CESNET data in notebook 08 |
| Use all packets of a window | Nothing discarded | Windows range from 20 packets to hundreds of thousands; truncating to the first packets is the convention (CESNET ships the first 30), and notebook 05 reports how many windows are truncated per class |
| Tune each model on a validation split of training recordings | Each family shown at its best | Makes the comparison about tuning effort; ADR-0009's reasoning applies |

## Consequences

**Good:** the model comparison changes one thing at a time (LightGBM vs the
same features in a network; episodic vs ordinary training; summary features vs
packets) on identical splits; the prototypical network's embedding is ready
for notebook 06's Mahalanobis scores.

**Bad:** on Linux, PyTorch from PyPI installs CUDA builds (several GB) even
though only the CPU is used; Windows gets a CPU build by default. Neural
results vary slightly with thread count, so they are reproducible on one
machine but not bit-identical across machines. Untuned networks may be
understated; that is stated where they are compared.

**Revisit if:** a model family loses to LightGBM only narrowly, where a modest
tuning budget given to every family equally could change the ranking.
