# ADR-0014: Perturbation tests recompute the paper's features from packets

- **Status:** Accepted
- **Date:** 2026-12-04
- **Deciders:** JT Moeller

## Context

Notebook 07 tests what padding and timing jitter do to each model. A
perturbation changes packets, so the feature-based models need features
recomputed from perturbed packets. The release ships the feature table but not
the code that produced it, so the definitions had to be recovered by probing
the released values.

Probing linked windows against the released values settled each definition:
the wavelet features are computed on bytes per 10 ms bin with a stationary
Haar transform to level 12; entropy is in bits of normalised squared
coefficients; a zero standard deviation is floored at 1e-4 before the log;
idle periods are gaps over 5 seconds minus 5 seconds, and active periods run
from first to last packet between them, within the window. The released
`log_total_*_bytes` columns equal the packet counts, so they are reproduced
as counts.

## Decision

1. `etaudit.features` reimplements all 125 non-constant features with those
   definitions. Notebook 07 reports, per feature, the share of windows where
   the recomputed value matches the released one (to 0.1% relative, 0.001
   absolute), and checks that LightGBM scores similarly on recomputed and
   released features under the capture protocol. Perturbation results rely
   on the reimplementation only after both checks.
2. Perturbations are applied to each window's packets, then both input kinds
   are rebuilt: recomputed features for the feature models and packet
   sequences for the CNN. The paper's padding test is reproduced exactly as
   described (every packet set to 1500 bytes before feature generation).
   Jitter delays each packet by an independent uniform draw up to 1, 10 or 50
   ms, keeping packet order (a FIFO path), inside the window.
3. Two questions are kept apart. **Retrained:** train and test on the same
   condition, the paper's procedure. **Shifted:** train on clean traffic,
   test the same windows under each perturbation, which is what a deployed
   model meets.
4. Perturbed inputs are cached in `data/processed/vnat_perturbed.npz`, keyed
   on the feature list, the perturbations and the seed, because building them
   reads the raw packets (about 6 GB of memory, about 13 minutes).

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Ablate features instead of perturbing packets (drop size-derived columns) | No reimplementation needed | Every wavelet feature mixes size and timing (bytes per bin), so there is no clean "size column" to drop; it would not be the paper's test either |
| Perturb only the CNN's inputs | Trivial | Leaves the paper's own model and features untested, which is the point of the notebook |
| Use the released features for the clean condition and recomputed ones for perturbed | Clean scores match earlier notebooks exactly | Mixes two feature pipelines in one comparison; small definitional differences would be counted as the perturbation's effect |
| Jitter with reordering (independent delays, then sort) | Simpler | FIFO delays model a single queueing path and add no reordering, which is a separate effect worth its own test |

## Consequences

**Good:** the paper's robustness claim is tested with its own procedure and
features, on both protocols; the shifted evaluation adds the deployment case
the paper does not cover.

**Bad:** about 94% of windows match on every feature, and the worst single
feature matches on about 98% of windows, so the reimplementation is close but
not identical. Clean scores in notebook 07 therefore differ slightly from
notebooks 04 and 05, which used the released features.

**Revisit if:** the dataset's feature code is published, which would replace
the reimplementation.
