# ADR-0002: This repo vendors the portfolio standards from `churn-temporal-validation` and diverges only by ADR

- **Status:** Accepted
- **Date:** 2026-12-03
- **Deciders:** JT Moeller

## Context

The portfolio keeps one git repository per project, with the standards shipped
inside each repo so a reviewer who clones one project can read the rules it
follows (ADR-0002 in `churn-temporal-validation`). That project is the origin
copy of `docs/standards/`.

This project shares the engineering and notebook standards unchanged, but its
data does not fit the portfolio's default validation rule (validate by time),
for a reason specific to how VNAT was collected.

## Decision

`docs/standards/coding.md` and `docs/standards/notebooks.md` are copied
unchanged. `docs/standards/validation.md` is copied and adapted, and its one
intentional divergence, the default split, is recorded in ADR-0004. Any later
divergence gets its own ADR here.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Link to the churn repo's standards | No duplication | A reader of this repo would need a second repo to know its rules, which defeats publishing them |
| Rewrite the standards for this project | Could be tailored throughout | Throws away rules that already apply, and hides which parts actually differ |

## Consequences

**Good:** the repo is self-contained; a reviewer can see exactly where and why
this project departs from the portfolio default.

**Bad:** a fix to the shared standards has to be copied forward by hand.

**Revisit if:** a fix to `coding.md` or `notebooks.md` lands in another
project, at which point copy it here in the same week.
