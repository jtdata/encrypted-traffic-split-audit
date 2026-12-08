# ADR-0009: One untuned LightGBM is held fixed for every protocol comparison

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** JT Moeller

## Context

Notebooks 02 to 04 compare split protocols. If the model also changed between
protocols, the measured gap would mix a modelling effect into the validation
effect it is meant to isolate. The paper's own model is a prototypical
network trained episodically, which is substantial to reimplement and is
compared properly in notebook 05. The churn project uses LightGBM as its single
shared model family (its ADR-0008).

## Decision

Notebooks 02 to 04 use one LightGBM configuration (`etaudit.models.make_lgbm`:
400 trees, learning rate 0.05, 31 leaves, otherwise defaults, one thread) with
no tuning, on the 125 non-constant released features. Notebook 05 is the only
place model families are compared.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| The paper's prototypical network | Exact reproduction of the paper | A large implementation before the core argument exists; and if a gap appeared, a reader could blame the reimplementation. Kept for notebook 05 |
| Random forest (used in the CIS 389 R analysis) | Already shown to match the paper's number | LightGBM is the portfolio's established tabular family and gives calibrated-enough probabilities for the log-loss and later OOD work |
| Tune hyperparameters per protocol | Each protocol gets its best model | Tuning on the window split tunes to the leak; tuning per protocol makes the comparison about tuning budgets |

## Consequences

**Good:** the protocol gap is attributable to the protocol alone; results are
reproducible from a seed; the comparison with the paper shows the headline is
not a property of its architecture (notebook 02).

**Bad:** absolute scores under the honest protocol may be lower than a tuned or
specialised model would reach. Notebook 05 measures how much.

**Revisit if:** notebook 05 shows another family closes most of the gap under
the capture protocol, which would make the choice of model part of the finding
rather than a fixed background.
