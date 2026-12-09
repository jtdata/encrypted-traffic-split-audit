# ADR-0018: The project has its own title and framing, not the churn project's series title

- **Status:** Proposed
- **Date:** 2026-12-09
- **Deciders:** JT Moeller
- **Supersedes:** decision 3 of ADR-0017 (the shared series title). The rest of
  ADR-0017 (reusing the builder, the template and the CI pipeline) stands.

## Context

ADR-0017 gave this project the churn project's series title, "Why random
splits lie about ...", so the two would read as one body of work. Published
side by side, they read instead as one project run twice: the same title
formula, the same kicker, two identical chapter names ("The illusion",
"Generalisation") and the same landing-page order.

The two projects make different arguments:

| | Churn (`why-random-splits-lie`) | This project |
|---|---|---|
| What leaks | Time: the future informs the past | Identity: windows of one recording sit on both sides |
| Starting point | A modelling convention | A published, peer-reviewed result, reproduced first |
| Consequences measured | Ranking and calibration of a business model | Model choice, promised false-alarm rates, evasion by padding and jitter, drift from a pipeline change |
| Audience | Data science teams | Security data science teams |

A shared title hides every row of that table behind the one thing the
projects have in common.

## Decision

1. The project takes its own title, subtitle and kicker, stated in
   `scripts/build_site.py` (`SITE_TITLE`, `SITE_SUBTITLE`, `SITE_KICKER`) and
   at the top of the README. The title names what the model actually learns;
   the subtitle names the work (an audit of a published classifier).
2. Chapter names describe each chapter's question in this project's terms
   and share no names with the churn project.
3. The landing page leads with the consequences specific to security work
   (the model ranking inversion and the false-alarm rate), puts the full
   argument directly after the chapters, and frames the skills section around
   security data science.
4. The churn project is linked once, in the footer, as a companion project
   that applies the same validation discipline to a different leak.
5. Titles avoid clickbait: no questions the page does not answer, no
   superlatives, no numbers that are not the project's own results.

## Alternatives considered

| Option | Why it was plausible | Why it was rejected |
|---|---|---|
| Keep the series title | Signals a consistent body of work | It is the main reason this project reads as a copy |
| Series title as a subtitle only | Keeps the link visible | Still frames the project as an instance of the churn argument |
| No mention of the churn project | Cleanest separation | Hides a real and useful connection; one footer link costs nothing |

## Consequences

**Good:** each project is judged on its own argument; the security framing
matches the roles the portfolio targets.

**Bad:** the repo name (`encrypted-traffic-split-audit`) and the title no
longer share words. Accepted: the repo name describes the work for someone
browsing GitHub; the title is for someone reading the case study.

**Revisit if** a third validation project makes a series worth naming, in
which case the series name goes in a shared index page, not in each title.
