# ADR-0003: Start on VNAT; add CESNET-TLS-Year22 for the temporal question; reject ISCXVPN2016

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** JT Moeller

## Context

The project audits how encrypted-traffic classifiers are evaluated, starting
from a reproduction of Jorgensen et al. (2024). An audit needs data where every
classification unit can be traced to the session and the recording that
produced it, so that grouped splits are possible, and needs the original
paper's numbers to compare against.

## Decision

We build the core argument (notebooks 00 to 07) on VNAT, using the distilled
dataframe (per-connection packet timestamps, sizes, directions, file names)
and the released 129-feature table. We add CESNET-TLS-Year22 in notebook 08 to
test the one question VNAT cannot answer: what happens when time, not the
recording, separates training from test. We do not use ISCXVPN2016.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| ISCXVPN2016 | The most used VPN benchmark; most published results use it | Its VPN captures contain unencrypted payloads and multiple connections per "VPN" file (Jorgensen et al. 2024, Section II-E), so results on it measure artefacts. Using it would undercut the audit |
| VNAT PCAPs (36 GB) instead of the distilled dataframe | Full packet detail, could recompute any feature | The distilled dataframe already holds every timestamp, size and direction; the PCAPs add only payloads, which this project does not use |
| CESNET-TLS22 or CESNET-QUIC22 alone | Real ISP backbone traffic, far larger | No paper to reproduce, and no VPN; better as the second dataset than the first |
| UTMobileNet2021 | The paper also reports on it | Mobile app traffic outside a VPN; does not add a new validation question |

## Consequences

**Good:** the first result is a direct, checkable comparison against a
published number; VNAT is small enough to iterate on locally.

**Bad:** VNAT is a testbed dataset with scripted and bot-generated classes, so
it may be easier than real traffic, and it has few independent recordings for
some classes (six VoIP connections). Per-class conclusions for VoIP will be
imprecise and must be reported as such.

**Revisit if:** the census in notebook 01 shows a class with fewer than three
capture files, which would make a capture-level split impossible for it.
