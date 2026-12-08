# What it means in practice

For people who would build, buy or run a classifier for encrypted traffic.
The numbers behind each point are in the notebook named next to it; this page
carries none, so it cannot drift from them.

## Ask how the vendor or paper split the data

A score from a random split over windows or flows is a score on traffic the
model has partly seen. Ask for the score on held-out recordings, users or
servers, and for the gap between the two. If only the random-split number
exists, treat it as an upper bound. *Notebooks 02 to 04.*

## Look past accuracy to the classes you care about

When one traffic type dominates, overall accuracy mostly measures that type.
The remote-access class (SSH and RDP) carries most of the damage here, and
unseen SSH sessions are mistaken for streaming while unseen RDP sessions are
mistaken for voice calls. Ask for recall on the classes that matter to you.
*Notebook 04.*

## Choose models on unseen recordings

The model that looks best on a random split can be the worst on new
recordings. Here, a CNN reading the first packets of each window generalised
best, and the paper's own model sat in the middle. Averaging the two strongest
views did not help. *Notebook 05.*

## Treat "unknown traffic" alerts with care

Traffic from an application the model never saw is often absorbed into a known
class with high confidence rather than flagged. Thresholds calibrated on
random windows raise several times the promised false-alarm rate on new
recordings; calibrating on held-out recordings brings it close to what was
promised. Plain Mahalanobis distance did better here than the paper's relative
version. *Notebook 06.*

## Expect padding and drift, and retrain for them

Padding every packet to the same size costs little if the model is retrained
on padded traffic, as the paper reported, but a model trained before padding
was switched on loses a large share of its accuracy. Timing jitter matters
far less. On real ISP traffic the random-split score held for about a month,
and a change in how flows were exported broke an older model completely.
Monitor the input pipeline, not only the predictions. *Notebooks 07 and 08.*

## What this project does not show

- It audits evaluation protocols; it does not ship a production detector.
- The VNAT recordings are lab sessions from a small number of people, and the
  CESNET results come from monthly samples with one model family.
- No model was tuned, so absolute scores are not the best achievable; the
  comparisons hold the tuning budget equal at zero.
