# ADR-0017: The case-study site reuses the churn project's builder and CI pipeline

- **Status:** Accepted; decision 3 superseded by [ADR-0018](0018-own-title-and-framing.md)
- **Date:** 2026-12-08
- **Deciders:** JT Moeller

## Context

The project is published as a case-study site on GitHub Pages, like the
churn validation project (`why-random-splits-lie`). That project already has a
tested pipeline: `scripts/build_site.py` renders the executed notebooks into a
static site with chapters, folded code and a landing page whose numbers are
read from `reports/results_*.json`; GitHub Actions renders it from an
`executed` branch so no notebook runs in CI (churn ADR-0016).

A first outline proposed three pages written for three audiences (executive,
analyst, technical). Hand-written pages would restate numbers that the
notebooks already compute, and could drift from them.

## Decision

1. Copy the churn builder, template and workflow, and change only the
   project-specific parts: titles, chapters, the landing page's numbers and
   text, and the "finding" card (this repo's notebooks close with
   `## Finding` rather than `## Closing`).
2. Keep the audience layers inside that structure: the landing page is the
   executive summary, `docs/in_practice.md` is the practitioner page (no
   numbers, each point linked to its notebook), and the rendered notebooks
   are the technical deep dive.
3. The same series title, "Why random splits lie about ...", so the two
   projects read as one body of work.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Three hand-written audience pages | Mirrors segmented model documentation | Duplicates the notebooks' numbers in prose that can drift; the deep dive would be a second copy of the notebooks |
| Quarto or Jupyter Book | Standard notebook publishing tools | A second site toolchain beside an existing, tested one; the two portfolio sites would look and behave differently |
| A shared builder package across projects | One copy of the code | Couples two repos that are published independently; revisit if a third site appears |

## Consequences

**Good:** both case studies look and work the same; every landing-page
number is read from a results file and the build fails if one is missing.

**Bad:** the builder now exists in two repos and fixes must be copied by hand.

**Revisit if:** a third project adopts the same site, at which point the
builder should become a shared package.
