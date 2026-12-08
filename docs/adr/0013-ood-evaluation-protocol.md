# ADR-0013: Out-of-distribution scores are tested per held-out application, calibrated two ways

- **Status:** Accepted
- **Date:** 2026-12-04
- **Deciders:** JT Moeller

## Context

The paper claims its model flags unfamiliar traffic: a relative Mahalanobis
distance on the prototypical network's embedding, turned into a p-value by a
kernel density estimate over held-out calibration windows, with p <= 0.05
flagged. Notebook 06 tests that claim. Three design questions decide whether
the test is fair:

1. What counts as unfamiliar traffic, and what is it compared against?
2. Where does calibration data come from? A p-value or a conformal guarantee
   holds only if calibration and test data are exchangeable. Notebooks 03 and
   04 showed that windows from a recording the model trained on are not
   exchangeable with windows from a new one.
3. How are p-values computed?

## Decision

1. **Leave one application out.** Each of the ten applications is held out
   entirely, three times, each time with a fresh capture-grouped split of the
   rest (`etaudit.ood.ood_roles`). The negatives for detection are `id_test`
   windows, whole recordings of known applications the model never saw, so a
   detector cannot score well by recognising training recordings. Results are
   reported separately for a held-out application whose class is new (Chat,
   VoIP) and one whose class is still known through another application. A
   third new-class case holds out C2 whole (RDP and SSH together), because
   only two classes have a single application.
2. **Calibrate twice, measure once.** Every condition carries two calibration
   sets withheld from fitting: `window_cal`, random windows from the training
   recordings (what a random window split provides, so what the paper's
   setting provides), and `recording_cal`, whole unseen recordings. Both are
   applied to the same `id_test` recordings, so the gap between the false-
   alarm rate promised and delivered is attributable to the calibration
   source alone. The same pair is used for split-conformal prediction sets.
3. **Conformal p-values instead of kernel density estimates.** The p-value of
   a score is the share of calibration windows with the same predicted class
   scoring at least as high, counting the test window
   (`etaudit.ood.conformal_p_values`). It is distribution-free and has no
   bandwidth to choose. The paper's construction (per-class KDE of
   calibration distances, p = upper tail at the predicted class) estimates
   the same quantity with a smoothing choice on top.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Compare held-out application against `fit` windows, or random known windows | Simpler; the common practice | Notebook 03: windows of training recordings are near-duplicates of training data, so every detector would likely look better than it is |
| Calibrate on recordings only | The honest choice | Without the window-calibrated twin, the notebook could not show what the paper's setting promises versus delivers |
| The paper's kernel-density p-values | Exact reproduction | Adds a bandwidth choice and estimation error at the tails, the region that matters at p = 0.05; conformal p-values target the same quantity without either |
| Hold out every class whole, or pairs of applications | More new-class evidence | Each hold-out costs about six minutes, mostly prototypical-network training; one whole-class hold-out (C2) is added to the two single-application classes, so new-class evidence rests on three cases, which the notebook states |
| Mahalanobis statistics from up to 100 windows per class, as in the paper | Exact reproduction | All fitted windows give a more stable covariance estimate; the paper does not say why it caps at 100 |

## Consequences

**Good:** detection and calibration are measured on unseen recordings, as
every other result in the repo is; the promised-versus-delivered comparison
separates the calibration question from the scoring question.

**Bad:** only three splits per hold-out, chosen for runtime, so per-
application numbers are noisy, and new-class conclusions rest on three
cases; Chat's hold-out leaves a small training set
and is a different regime from the others. Conformal guarantees here are
marginal over windows, which are not independent within a recording, so even
`recording_cal` coverage is an average over correlated windows, not a
per-recording guarantee.

Because the run takes about an hour, its window-level results are cached in
`data/interim` under a key that hashes the settings, the data and the source
of the modules that define models, roles and splits
(`etaudit.ood.cached_leave_one_app_out`). This is the first cached model
output in the repo; a stale cache is the risk it accepts, and the key is how
it is contained.

**Revisit if:** notebook 08 provides many more recordings per class, where
calibration by recording could be made per class and per recording.
