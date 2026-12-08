# Validation standards

This is the substantive standard of the portfolio, the others are hygiene. It
is copied from the first project (`churn-temporal-validation`) and adapted.
The one intentional divergence is the default split, recorded in
[ADR-0004](../adr/0004-grouped-validation-is-the-default.md).

## The default

**A model is validated on groups it has never seen.** In this project the
group is the capture file; connection-level grouping is reported alongside it.
A random split over windows is reported only as the uncorrected baseline,
never as a result.

Why not time, as in the rest of the portfolio: VNAT's traffic was generated one
category at a time, mostly by scripts, with nearly all captures in June and July
2019. There is no shared stream of traffic that later recordings follow, and any
date boundary falls between capture files, so a temporal split is just a
particular capture split. Time becomes the default again for any dataset where
traffic of every class is recorded continuously over the same period
(CESNET-TLS-Year22, notebook 08).

## Required elements of a grouped design

1. **A unit diagram.** Window, connection, capture file, application, class:
   which contains which, and which one a deployed model would never have seen.
   Drawn before any code is written.
2. **Group disjointness enforced in code.** Every grouped split is followed by
   `etaudit.splits.assert_groups_disjoint`. Not assumed, checked.
3. **Stratified by class.** Every protocol holds out about the same share of
   each class, so protocols differ only in *what* is held out together.
4. **Repeated splits.** At least `N_TRIALS` (10) per protocol. Grouped splits
   are high-variance when a class has few groups; one draw cannot show that.
5. **A group census.** Before any result, report windows, connections and
   capture files per class. A class with six groups cannot support a precise
   per-class estimate, and the reader has to know that.

## Metrics

- Report **micro-F1 (accuracy)** for comparison with the paper, and always
  **macro-F1** and **per-class recall** beside it. Micro-F1 alone hides the
  minority classes behind Chat, which is 70% of the windows.
- Report a **calibration** metric (log loss and expected calibration error)
  for any model whose probabilities are used, including for OOD scoring.
- Report the **uncorrected** (random window split) metric alongside every
  corrected one. The gap is the finding; hiding it hides the point.
- Intervals are computed by resampling **groups**, never windows, because
  windows of one group are not independent.

## Uncertainty and unknown traffic

- A confidence or OOD score is only meaningful if it is calibrated on data
  held out from training **at the group level**. Calibrating on windows from
  training connections leaks exactly as a random split does.
- An OOD claim needs a held-out *application*, not a held-out window of a
  known application.

## The audit

Before any result is reported, run the `leakage-audit` skill over the feature
set and the split. Record its findings in the notebook, including the ones that
came back clean. In this project, add one check the skill does not list:
**can the features identify the capture file?** If a model can tell which
recording a window came from, a random split rewards memorising recordings.
