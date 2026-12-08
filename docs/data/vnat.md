# VNAT: VPN/non-VPN Network Application Traffic dataset

- **Source:** MIT Lincoln Laboratory,
  https://www.ll.mit.edu/r-d/datasets/vpnnonvpn-network-application-traffic-dataset-vnat
- **Paper:** Jorgensen et al., "Extensible Machine Learning for Encrypted Network
  Traffic Application Labeling via Uncertainty Quantification", IEEE Transactions
  on Artificial Intelligence 5(1), 2024, doi:10.1109/TAI.2023.3244168
- **Licence / terms:** None stated on the dataset page. Treated as not
  redistributable: nothing from the dataset is committed or published beyond
  aggregate statistics.
- **Retrieved:** 2026-12-03
- **Files used:**
  - `VNAT_Dataframe_release_1.h5`, 1,045,436,008 bytes (the "distilled" dataframe)
  - `VNAT_Feature_Dataframe_release_1.h5`, 9,005,973 bytes (the released features)
  - Not used: `VNAT_release_1.zip`, 36 GB of PCAPs
- **Redistributed in this repo:** No, fetched by `etaudit fetch vnat`

## Shape

Computed by `etaudit` on 2026-12-03; notebook 01 recomputes and writes them to
`reports/results_01.json`.

| Table | Rows | Columns | Notes |
|---|---|---|---|
| Distilled dataframe | 33,711 connections | 5 | `connection` (five-tuple), `timestamps`, `sizes`, `directions` (Python lists per row), `file_names` |
| Feature dataframe | 15,093 windows | 130 | 129 numeric features plus `labels` |
| Capture files | 165 | | 82 VPN, 83 non-VPN |
| Packets | 38,103,270 | | |

Capture files per category: C2 18 (SSH 10, RDP 8), Chat 110 (Skype chat),
File Transfer 19 (SFTP 9, rsync 5, SCP 5), Streaming 12 (YouTube 7, Netflix 3,
Vimeo 2), VoIP 6 (Zoiper).

## Temporal coverage

- Timestamps are Unix epoch seconds per packet (capture time, not an event
  recorded later). Timezone: UTC by construction of epoch time.
- Earliest packet 2019-06-12, latest 2020-06-16.
- All categories have capture start dates between 2019-06-12 and 2019-07-29,
  except six File Transfer capture files (rsync, SCP and SFTP "newcapture" and
  later VPN captures) recorded in June 2020.

## Label

The category is determined by the application in the capture file name
(Table VI of the paper), parsed by `etaudit.io.parse_file_name`. The released
`labels` column uses the same five strings (`C2`, `CHAT`, `FILE_TRANSFER`,
`STREAMING`, `VOIP`) and agrees with the file name for every linked row
(asserted in `etaudit.prepare`).

## Known quirks

- **No session identity in the feature table.** The released features carry no
  connection or file column, and their row order does not follow connections
  (the label changes 5,787 times in 15,093 rows). Identity is recovered by
  linkage (ADR-0008): 14,539 rows (96.3%) linked.
- **Feature definitions, recovered.** The release has no feature code.
  `etaudit.features` reimplements the 125 non-constant features from packets
  and matches the released values on about 94% of windows for every feature
  at once (ADR-0014). The wavelet features use bytes per 10 ms bin, so packet
  sizes do enter the released features, through the wavelets only.
- **Packet-count and byte-count features are identical.**
  `log_total_outgoing_bytes` equals `log_total_outgoing_packets` (and likewise
  incoming) in every row, so the "bytes" features are not bytes.
- **Most connections are tiny.** 30,788 of 33,711 connections have fewer than
  20 packets in total and can never produce a window.
- **Few independent sessions for some classes.** All linked VoIP windows come
  from six connections, one per capture file.
- **Unsorted timestamps.** A few connections list packets out of time order;
  `etaudit.windows` sorts within each connection before windowing.
- **Constant features.** `in_log_std_dev_detail_coeffs_0` and
  `out_log_std_dev_detail_coeffs_0` are constant in every row.
  `in_shannon_entropy_0` and `out_shannon_entropy_0` are 12.0 in every row
  except 31 VoIP rows where they are 0.0, and none of those 31 rows can be
  linked to a rebuilt window, so in the linked population all four are
  constant and 125 features remain. The 31 rows look degenerate (a wavelet
  band with no energy) and account for about half of VoIP's unlinked rows.
- **Window lengths in packets vary enormously.** Rebuilt windows hold from 20
  packets to hundreds of thousands (median about 60). Packet-sequence inputs
  (`etaudit.sequences`) keep the first 128 packets of each window, which
  truncates almost every VoIP window and most File Transfer windows but very
  few Chat windows; notebook 05 reports the share per class.
- **Scripted and bot-generated traffic.** Chat replays public chat logs through
  bots; SSH and file transfers are scripted with random waits. Patterns may be
  more regular than real users'.

## Fitness for this project

Yes, with the linkage. Every released feature row that links (96.3%) can be
traced to its connection and capture file, so connection- and capture-grouped
splits are possible, and the paper gives a published number to compare
against. There is no shared time axis independent of the label: traffic was
generated category by category, so a temporal split is only a particular
capture split (ADR-0004). The six VoIP sessions limit any per-class claim for
VoIP, which must be reported with that caveat.
