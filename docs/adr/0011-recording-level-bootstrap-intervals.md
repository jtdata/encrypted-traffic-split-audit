# ADR-0011: Confidence intervals resample capture files within each trial

- **Status:** Accepted
- **Date:** 2026-12-04
- **Deciders:** JT Moeller

## Context

Notebook 04 reports the headline gap and needs intervals around it. Notebook
03 showed that windows of one recording share a fingerprint, so they are not
independent observations. Chat alone has about 10,000 windows from about a
hundred recordings; an interval that treats each window as independent would
be far too narrow. The validation standard already requires intervals to
resample groups. The churn project resamples customers for the same reason
(its ADR-0017).

## Decision

For each protocol, test predictions from all trials are bootstrapped by
capture file: each resample redraws, for every trial, as many of that trial's
test files as it has, with replacement, keeping all of a file's windows
together, and recomputes micro- and macro-F1. Intervals are 2.5th to 97.5th
percentiles of 1,000 resamples (`etaudit.intervals`). The gap between two
protocols uses the difference of their resamples, drawn independently.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Resample windows | Standard bootstrap; simplest | Treats correlated windows as independent; intervals would be falsely tight, most of all for Chat |
| Mean +/- SD over the ten splits | Already computed; shows split-to-split variation | Describes how much one split varies, not how uncertain the mean is, and ignores that each split has few test recordings for small classes |
| Resample connections | Finer unit, more resamples per class | Notebook 03 showed connections of one recording are not independent either |
| Paired bootstrap of the gap on shared files | Tighter interval for the difference | The protocols' test sets differ (different files are held out), so there are no shared units to pair on |

## Consequences

**Good:** intervals reflect the real number of independent recordings; the
same machinery serves every later comparison.

**Bad:** classes with few recordings (VoIP, File Transfer) dominate the width,
and the single-split forward protocol gets a very wide interval. Both are
honest, but they make some per-class claims weak.

**Revisit if:** a dataset with many recordings per class is added (CESNET,
notebook 08), where a simpler window-level interval might be adequate and
should be compared.
