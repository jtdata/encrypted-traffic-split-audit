# Dataset card: CESNET-TLS-Year22 (as used in notebook 08)

## Source

TLS flows captured on the CESNET2 backbone across 2022, labelled with one of
180 web services from the TLS server name (SNI). Distributed through the
`cesnet-datazoo` package, which downloads one HDF5 file per size from
`liberouter.org` (redirected to `s3.cl4.du.cesnet.cz`). This repo uses size
XS (10 million flows across the year; the file is about 2.5 GB).

## What notebook 08 uses

- A seeded sample per calendar month: 150,000 flows for January and April
  (the training months), 40,000 for every other month, 700,000 in total
  (`etaudit.cesnet.load_monthly_sample`, cached in `data/interim`).
- Inputs: the first 30 packets (size, direction, inter-packet time), flow
  statistics and packet histograms.
- Never inputs: `TLS_SNI` (the label's source), JA3, IP addresses, ports.
- Grouping and timing fields: `DST_IP` (server address) and the month.

## Quirks that matter

- **Flow exporter change in week 10 (7 to 13 March 2022).** The dataset's
  authors warn about it. In the sample, the flow-end-reason fields END and
  IDLE are zero in every January flow and populated from April, and early
  packet directions and sizes shift. A model trained before the change fails
  completely after it (notebook 08).
- **Server addresses are shared.** About 30% of April's sampled flows go to
  addresses that carry more than one service (CDNs), so server splits cannot
  be stratified by service.
- **Servers rotate.** The share of a month's flows going to servers seen in
  April falls from 95% in May to 76% in December.
- **Rare services.** Monthly samples miss some services; scores average only
  over services present in the test set.
