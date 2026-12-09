# Same traffic, different split

**Re-testing a published VPN traffic classifier on recordings it has never
seen.** How much of the
accuracy reported for classifying VPN traffic comes from recognising
recordings the model has already seen, and what the gap costs a security
team: the model it picks, the false-alarm rate it is promised, and what
padding, timing jitter and a year of drift do once it is deployed.

By [JT Moeller](https://github.com/jtdata).

> **Status:** all nine notebooks (`00` to `08`) are drafted and run end to
> end. Every number in this README is copied from a `reports/results_*.json`
> file that a notebook wrote.

## The claim, and the result

Jorgensen et al. (2024) report a micro-F1 of 0.982 for classifying
VPN-encrypted traffic into five application categories on the MIT Lincoln
Laboratory VNAT dataset, using a random 80/20 split over 40.96-second windows.
One connection produces up to hundreds of near-identical windows, so a random
window split tests the model on sessions it trained on. This repo measures the
same models when whole connections, and whole capture files, are held out.

| Evaluation | Micro-F1 (95% interval) | Macro-F1 (95% interval) |
|---|---|---|
| Random window split (the paper's protocol; paper reports 0.982) | 0.996 (0.995 to 0.997) | 0.990 (0.988 to 0.992) |
| Held-out connections | 0.983 (0.974 to 0.990) | 0.952 (0.931 to 0.970) |
| **Held-out capture files (the result)** | **0.925 (0.888 to 0.955)** | **0.876 (0.825 to 0.919)** |
| Latest capture files per class (one split) | 0.954 (0.918 to 0.986) | 0.833 (0.568 to 0.938) |

Untuned LightGBM on the 125 non-constant released features, ten stratified
splits per protocol, intervals from 1,000 resamples of capture files. Copied
from `reports/results_04.json`, written by `notebooks/04_the_gap`.

### Which models hold up

| Model | Macro-F1, random windows | Macro-F1, held-out capture files (95% interval) | Gap |
|---|---|---|---|
| LightGBM on the released features | 0.990 | 0.876 (0.823 to 0.921) | 0.114 |
| Prototypical network (the paper's model) | 0.988 | 0.900 (0.871 to 0.928) | 0.088 |
| Same network, ordinary softmax training | 0.980 | 0.895 (0.862 to 0.920) | 0.085 |
| 1-D CNN on each window's first 128 packets | 0.981 | 0.936 (0.925 to 0.952) | 0.045 |
| Average of LightGBM and the CNN | 0.992 | 0.928 (0.899 to 0.956) | 0.064 |

The best single model under the paper's protocol is the worst on unseen
recordings. Same splits for every model, none tuned. Copied from
`reports/results_05.json`, written by `notebooks/05_models_under_honest_splits`.

### Does the model know when it does not know?

Share of new recordings of *known* applications flagged as unfamiliar at
p <= 0.05, which promises 5%:

| Score | Calibrated on random windows | Calibrated on unseen recordings |
|---|---|---|
| Relative Mahalanobis on the prototypical embedding (the paper's) | 13.8% | 6.1% |
| Mahalanobis on the same embedding | 14.9% | 6.2% |
| Prototypical network, max probability | 13.4% | 6.4% |
| Packet CNN, max probability | 11.2% | 6.7% |
| LightGBM, max probability | 19.9% | 6.7% |

Calibration data drawn the way a random split draws it breaks the guarantee;
drawn from unseen recordings it nearly holds. Ten applications, then the
whole C2 class, held out in turn, three splits each. Copied from
`reports/results_06.json`, written by `notebooks/06_knowing_when_it_does_not_know`.

### What survives padding and jitter?

The paper's padding claim holds, but only for a model retrained on padded
traffic. **Retrained on traffic padded to 1500 bytes, LightGBM's macro-F1 on
unseen recordings moves from 0.881 to 0.862. The same LightGBM trained on
clean traffic and then given padded traffic falls to 0.680.** A deployed
model meets the change before anyone retrains it. Trained on clean traffic
and tested on changed traffic, macro-F1 on unseen recordings is:

| Model | Clean | Jitter up to 10 ms | Jitter up to 50 ms | Padded to 1500 B |
|---|---|---|---|---|
| LightGBM (features) | 0.881 | 0.854 | 0.812 | 0.680 |
| Prototypical network (the paper's) | 0.910 | 0.906 | 0.876 | 0.578 |
| Packet-sequence CNN | 0.936 | 0.930 | 0.901 | 0.718 |

Features recomputed from packets by a reimplementation checked against the
release (ADR-0014). Copied from `reports/results_07.json`, written by
`notebooks/07_robustness`.

### Does it hold on real traffic, over time?

CESNET-TLS-Year22 (TLS flows from an ISP backbone, 180 web services), a
packet-and-flow CNN trained on April:

| Test set | Micro-F1 | Macro-F1 (interval) |
|---|---|---|
| April, random split | 0.814 | 0.749 (0.739 to 0.758) |
| April, held-out servers | 0.641 | 0.543 (0.514 to 0.573) |
| May (one month on) | 0.796 | 0.735 (0.726 to 0.745) |
| December (eight months on) | 0.641 | 0.504 (0.492 to 0.516) |

A random split of one month says what the model does for about a month on
servers it already knows. A model trained in January instead collapses
after March: the dataset's flow exporter changed in week 10, which shifted
the inputs without any change in the traffic. Copied from `reports/results_08.json`, written by
`notebooks/08_generalisation`.

## Reproducing

Windows, PowerShell, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
uv sync
.\make.ps1 setup
# downloads ~1.06 GB from MIT LL, then builds the cached tables (~6 GB RAM once)
.\make.ps1 data
.\make.ps1 test
# or run each notebook in Jupyter, then .\make.ps1 collect
.\make.ps1 nb
# renders reports\_site, the case-study site
.\make.ps1 site
```

## How the repo is organised

- `notebooks/` the argument, in order; see `docs/timeline.md`
- `src/etaudit/` the logic the notebooks import, tested in `tests/`
- `docs/adr/` every decision that closed off an alternative, and why
- `docs/data/vnat.md` the dataset card
- `docs/standards/` the rules the code follows

## Data

VNAT is fetched from MIT Lincoln Laboratory and never committed. Its page
states no licence, so nothing beyond aggregate statistics is redistributed.

## Licence

Code: MIT (see `LICENSE`).
