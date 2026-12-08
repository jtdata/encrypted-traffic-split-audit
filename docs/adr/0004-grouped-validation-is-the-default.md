# ADR-0004: Validation is grouped by capture file by default, not temporal

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** JT Moeller

## Context

The portfolio's validation standard says any model trained on data with a time
axis is validated by time. VNAT has timestamps, but its traffic was generated
one category at a time, each on its own subnetwork, mostly by scripts and bots
(Jorgensen et al. 2024, Section III-B/C). Capture start dates for all five
categories fall between June and July 2019, except six File Transfer capture
files recorded in June 2020. Time is therefore neither a clean deployment axis
(there is no shared stream that later traffic follows) nor a class proxy, and a
date boundary always falls between capture files, never inside one: a temporal
split here is a special case of a capture split.

The unit of prediction is a 40.96-second window. One connection produces up to
several hundred windows, and one capture file holds up to thousands of
connections. A random window split puts near-identical neighbouring windows of
the same session on both sides of the split.

## Decision

Every reported result is validated on held-out capture files, with
connection-level grouping reported alongside, stratified by class and repeated
over `N_TRIALS` splits, with group disjointness asserted in code
(`etaudit.splits`). The paper's random window split is reported only as the
uncorrected baseline, in a notebook that says so in a banner.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Temporal split by capture date (portfolio default) | The portfolio's standing rule; deployment is forward in time | Every date boundary falls between capture files, so it is a capture split with a fixed rather than random choice of files. The only late files are six 2020 File Transfer recaptures, so a forward split tests a recapture effect for one class only. Reported as an extra protocol in notebook 04, not the default |
| Random window split (the paper's) | Matches the published protocol exactly; maximises training data | Lets the model recognise sessions it has already seen. It is the thing being audited, so it is kept as the baseline, never the result |
| Connection-level grouping only | Less strict, so less variance with few files | One capture can hold many connections of the same scripted session pattern; holding out a connection while training on its siblings from the same recording still leaks the recording |
| Leave-one-capture-out | Uses every file as test once | For Chat (110 files) that is 110 fits per trial; the stratified 20% grouped split answers the same question at a fraction of the cost |

## Consequences

**Good:** the reported number answers the deployment question (new recordings
of known applications); the gap to the random split is measured, not argued.

**Bad:** higher variance than the paper's protocol, especially for classes with
few files (VoIP: six), and slightly less training data per fit.

**Revisit if:** a dataset in this project has every class recorded over the
same period (CESNET-TLS-Year22 in notebook 08), where a temporal split becomes
meaningful and the portfolio default applies again.
