# Validating an encrypted-traffic classifier: a checklist

Eight checks for anyone evaluating, reviewing or buying a classifier that
labels encrypted network traffic. Each one names the failure it catches and
the notebook in this repo where that failure was measured. None needs this
repo's code: they apply to any traffic dataset built from captured sessions.

The common thread is that traffic data comes in clumps. Windows come from
connections, connections from capture sessions, sessions from a handful of
people, servers and days. A test set that shares a clump with the training set
measures recognition of that clump, not the task.

## 1. Find the unit that produced the data before you split it

**Catches:** a random split over windows or flows that puts pieces of one
session on both sides.

Ask what produced each row: a connection, a capture file, a user session, a
server. If the dataset does not ship that identifier, recover it before
modelling. In VNAT the window table carries no connection or recording ID;
`01_sessions_behind_the_windows` rebuilds them from the packets.

## 2. Measure how much the rows of one unit resemble each other

**Catches:** assuming rows are independent when they are near-duplicates.

Compare each test row's nearest training neighbour under a random split and
under a grouped split, and try to identify the recording a row came from. If
recordings are easy to identify, a random split rewards memory.
`03_recording_fingerprints` does both.

## 3. Hold out the unit, and report the gap

**Catches:** a headline score that is partly recognition.

Score the same model under the random split and under a split that holds out
whole recordings (or servers, or days). Report both and the difference, with
intervals. The difference is the part of the headline the deployment will not
see. `04_the_gap`.

## 4. Resample the unit, not the row, for intervals

**Catches:** confidence intervals that are far too narrow.

Rows of one recording are correlated, so bootstrapping rows overstates
precision. Resample recordings (or servers) within each split.
ADR-0011 and `04_the_gap`.

## 5. Use macro-F1 and per-class recall, not accuracy alone

**Catches:** a dominant class hiding the failure of a rare, important one.

When one class is most of the traffic, accuracy and micro-F1 mostly measure
that class. Report macro-F1 and recall per class, and look at what the rare
classes are confused with. In VNAT the remote-access class (C2) carries most
of the damage. `04_the_gap`, `05_models_under_honest_splits`.

## 6. Choose the model on the honest split

**Catches:** a model ranking that reverses once memory is removed.

Compare model families on the grouped split, with the same splits for every
model and no family tuned more than another. On the random split the models
differ by less than the split can resolve, and the ranking it gives can be
the wrong one. `05_models_under_honest_splits`.

## 7. Calibrate uncertainty on data the model has never seen

**Catches:** a "5% false-alarm" threshold that flags far more than 5% in
production.

A p-value or a conformal guarantee holds only if the calibration data is
exchangeable with what the model will meet. Calibration windows drawn from
training recordings are not. Calibrate on held-out recordings, and test
out-of-distribution scores against new recordings of known traffic, not
against training data. `06_knowing_when_it_does_not_know`.

## 8. Test what changes after deployment, and plan for drift

**Catches:** a model that is robust only to changes it was retrained on.

Separate "retrained on the changed traffic" from "trained before the change".
Test padding, timing jitter and a later time period, and watch the data
pipeline itself: a change in the flow exporter can break a model overnight.
`07_robustness`, `08_generalisation`.
