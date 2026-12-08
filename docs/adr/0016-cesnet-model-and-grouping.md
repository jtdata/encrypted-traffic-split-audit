# ADR-0016: Notebook 08 groups by server address and uses a packet-and-flow CNN

- **Status:** Accepted
- **Date:** 2026-12-07
- **Deciders:** JT Moeller

## Context

Notebook 08 repeats the protocol comparison on CESNET-TLS-Year22 (ADR-0015).
Two choices carried over from VNAT do not transfer directly.

**The grouping unit.** On VNAT the unit that leaks is the capture file: its
windows share one session's fingerprint (notebook 03). CESNET has no
recordings. Its flows carry the client address (anonymised), the server
address and its autonomous system, and the TLS server name (SNI) from which
the service label was derived.

**The model.** Notebooks 04 to 07 use LightGBM with fixed settings
(ADR-0009) and the packet CNN of notebook 05. CESNET has 180 classes instead
of five. On one April sample (60,000 flows, 179 services present, 80/20
random split), the fixed LightGBM took 326 seconds to fit on two cores and
reached micro-F1 0.20; the failure was not diagnosed, and a score that low
may be a numerical failure in training rather than a limit of the model. The
packet CNN alone
reached 0.63 on the same split in 44 seconds; adding flow statistics and
packet histograms to the CNN raised it to 0.81 (macro-F1 0.75) on a 150,000-
flow sample.

## Decision

1. **Group by server address (`DST_IP`).** Flows to one server share its TLS
   stack, certificate chain and network path, which is the CESNET analogue
   of a recording's fingerprint. The server split holds out whole addresses
   until about 20% of flows are held out, without stratifying by service,
   because notebook 08 finds about 30% of April's flows going to addresses
   shared by several services (CDNs) and a per-service draw could split an
   address. Services with no training flows are excluded from scoring and
   the excluded share is reported.
2. **Model: `PacketAndFlowCNN`.** Notebook 05's packet CNN over the first 30
   packets (size, direction, inter-packet time), plus a two-layer MLP over the
   flow statistics and packet histograms CESNET ships, joined by one linear
   layer. Fixed settings, untuned, as everywhere else.
3. **No LightGBM in notebook 08.** With the fixed settings it failed at 180
   classes (micro-F1 0.20, about five minutes per fit) and the failure was not
   diagnosed; adjusting it would break ADR-0009's rule for one notebook. The
   VNAT notebooks remain the LightGBM comparison.
4. **Intervals resample servers within trials** (the analogue of ADR-0011),
   reported as the estimate plus or minus 1.96 bootstrap standard errors.
   Macro-F1 over the services present drops in resamples that lose rare
   services, so the resampled distribution sits below the estimate and its
   percentiles (plain or reflected) can exclude the estimate itself; its
   spread still measures server-to-server uncertainty.
5. **Training month April**, the first full month after the flow exporter
   change in week 10 that the dataset's authors warn about; January is
   trained only to show the effect of crossing that change.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Group by client address | Closer to "a user's session" | Anonymised, and a client talks to many services; holding clients out does not stop the model meeting the same servers |
| Group by autonomous system | Coarser, stricter | Concentrated: notebook 08 finds five of April's 105 networks carrying 64% of its flows (one network alone 27%) and flows of 77 of the 180 services; holding one out removes a large block of traffic and many services at once, rather than testing new servers of known services |
| Group by SNI | Stricter: a service is matched by several server names, so holding some names out while keeping the label tests new domains of a known service | A fair test, left out for scope: it would be a fourth protocol, and the server split already tests new endpoints of known services |
| Tune LightGBM for 180 classes | Keeps the model constant across notebooks | Tuning on a leaky split tunes to the leak (ADR-0009); tuning on the server split makes notebook 08 a tuning study |
| The CESNET authors' published architecture | State of the art on this data | The question is the gap between protocols, not the best score on the dataset; a fixed, smaller model measures that gap, and matching the authors' setup was not attempted |

## Consequences

**Good:** the protocols mean the same thing as on VNAT (a random split, a
split by the unit that carries a fingerprint, and a split by time), with a
model that is competent at 180 classes.

**Bad:** notebook 08's model differs from notebook 04's, so the two
datasets' gaps are compared as patterns, not as numbers from one model.
Server addresses are an imperfect unit: one service rotates across many
addresses, so a held-out address can still belong to a familiar server
fleet, which may make the server split milder than VNAT's capture split
(not measured).

**Revisit if:** notebook 08 is extended to the authors' training scale, where
their architecture and a grouping by server fleet (address prefix or
certificate) would be worth comparing.
