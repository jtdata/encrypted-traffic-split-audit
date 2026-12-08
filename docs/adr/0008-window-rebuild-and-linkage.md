# ADR-0008: Session identity is recovered by rebuilding windows and linking them on exact shared values

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** JT Moeller

## Context

The released VNAT feature table has no connection or capture-file column, so
on its own it supports only a random window split. The paper's feature code is
not published, so the 129 features cannot be recomputed exactly and joined.
The distilled dataframe has every connection's packets and its file name.

## Decision

We rebuild 40.96-second windows (at least 20 packets) from the distilled
dataframe with boundaries counted from the first packet of each capture file,
and link each released feature row to a rebuilt window on the exact packet
count in each direction, the maximum inter-arrival time to four decimals, and
the category. Ties are paired by mean inter-arrival time. Unlinked rows are
dropped from the analysis population and reported, never guessed.

The alignment was chosen by measurement: on packet counts alone, aligning to
the capture-file start reproduced 14,750 of 15,093 released rows, against
13,477 for per-connection alignment and 12,408 for alignment to the epoch.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Recompute all 129 features from the distilled data | Would give identity for every window | The paper's exact feature code is unpublished; small differences would make this a different dataset from the one the paper scored |
| Use the row order of the released table | Free if the order follows connections | It does not: the label changes 5,787 times in 15,093 rows |
| Match on packet counts only | Simpler | Counts alone collide often; adding the maximum inter-arrival time makes matches near-unique |

## Consequences

**Good:** 14,539 of 15,093 rows (96.3%) are linked, and 99.5% of linked rows
also agree on a column they were not matched on, so the links can be trusted.

**Bad:** 3.7% of rows are dropped, unevenly by class (notebook 01 reports
which), so the analysis population differs slightly from the paper's.

**Revisit if:** the authors publish their feature code, which would allow
exact recomputation for every window.
