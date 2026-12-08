"""CESNET-TLS-Year22 for notebook 08: sampling, inputs, splits and scoring.

The dataset is read through `cesnet-datazoo` (ADR-0015), one calendar month
at a time, with a fixed number of flows sampled per month. Each flow carries
its service label (``APP``, 180 web services), the server it talked to
(``DST_IP``), its first-packet time, the first 30 packets (size, direction,
inter-packet time in ms) and flow statistics.

Three protocols mirror notebooks 03 and 04, with the server standing in for
the recording:

* ``random``: flows of the training month split at random (the usual setup).
* ``server``: whole servers of the training month held out.
* ``temporal``: the ``random`` model, scored on every other month.

The dataset's authors warn that the flow exporter changed in week 10 (7 to 13
March 2022), shifting the packet-sequence distribution. Notebook 08 therefore
trains on April, the first full month after the change, and runs January
only to show what crossing the change does.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

from etaudit.config import PATHS, SEED, TEST_FRACTION

logger = logging.getLogger(__name__)

DATA_ROOT = PATHS.raw / "cesnet" / "CESNET-TLS-Year22"
SAMPLE_PARQUET = PATHS.interim / "cesnet_monthly_sample.parquet"
SIZE = "XS"
MONTHS = tuple(range(1, 13))
#: Flows sampled per month: more for the two months models are trained on.
TRAIN_MONTHS = (1, 4)
TRAIN_SAMPLE = 150_000
OTHER_SAMPLE = 40_000

N_PACKETS = 30
PACKET_COLUMNS = [
    f"{channel}_{i}" for i in range(1, N_PACKETS + 1) for channel in ("SIZE", "DIR", "IPT")
]
STAT_COLUMNS_BASE = [
    "BYTES",
    "BYTES_REV",
    "PACKETS",
    "PACKETS_REV",
    "DURATION",
    "PPI_LEN",
    "PPI_ROUNDTRIPS",
    "PPI_DURATION",
    "FLOW_ENDREASON_IDLE",
    "FLOW_ENDREASON_ACTIVE",
    "FLOW_ENDREASON_END",
    "FLOW_ENDREASON_OTHER",
]
META_COLUMNS = ["APP", "DST_IP", "DST_ASN", "TIME_FIRST", "month"]
#: Never model inputs: the label was derived from the server name (TLS SNI),
#: and the others identify hosts or clients rather than traffic behaviour.
EXCLUDED = ["TLS_SNI", "TLS_JA3", "SRC_IP", "DST_IP", "DST_ASN", "DST_PORT", "ID"]


def _month_sample(dataset, month: int, size: int, seed: int) -> pd.DataFrame:
    from cesnet_datazoo.config import DatasetConfig

    config = DatasetConfig(
        dataset=dataset,
        train_period_name=f"M-2022-{month}",
        need_val_set=False,
        need_test_set=False,
        train_size=size,
        return_other_fields=True,
        disable_label_encoding=True,
        use_packet_histograms=True,
        min_train_samples_per_app=0,
        train_workers=0,
        random_state=seed,
    )
    with warnings.catch_warnings():
        # The week-10 exporter warning is handled by the choice of training month.
        warnings.simplefilter("ignore")
        dataset.set_dataset_config_and_initialize(config)
    frame = dataset.get_train_df(flatten_ppi=True)
    return frame.assign(month=month)


def _sample_month_to_parquet(month: int, size: int, seed: int, path: str) -> None:
    """One month's sample, written to ``path``. Runs in a child process."""
    from cesnet_datazoo.datasets import CESNET_TLS_Year22

    dataset = CESNET_TLS_Year22(str(DATA_ROOT), size=SIZE, silent=True)
    part = _month_sample(dataset, month, size, seed)
    numeric = PACKET_COLUMNS + stat_columns(part)
    part = part[META_COLUMNS + numeric].astype({c: "float32" for c in numeric})
    part["DST_IP"] = part["DST_IP"].astype(str)
    part.to_parquet(path, index=False)


def load_monthly_sample(seed: int = SEED) -> pd.DataFrame:
    """Sampled flows for every month of 2022, cached as parquet.

    The first call downloads the XS file (about 2.5 GB) if it is missing.
    Each month is sampled in its own child process and cached on its own:
    DataZoo keeps per-configuration indexes in memory, and sampling twelve
    months in one process exceeded 7 GB. Numeric columns are float32.
    """
    if SAMPLE_PARQUET.exists():
        return pd.read_parquet(SAMPLE_PARQUET)
    import multiprocessing

    month_dir = PATHS.interim / "cesnet_months"
    month_dir.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    for month in MONTHS:
        path = month_dir / f"month_{month:02d}.parquet"
        if path.exists():
            continue
        size = TRAIN_SAMPLE if month in TRAIN_MONTHS else OTHER_SAMPLE
        worker = context.Process(
            target=_sample_month_to_parquet, args=(month, size, seed % 2**31 + month, str(path))
        )
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise RuntimeError(f"sampling month {month} failed (exit code {worker.exitcode})")
        logger.info("month %d sampled", month)
    sample = pd.concat(
        [pd.read_parquet(month_dir / f"month_{m:02d}.parquet") for m in MONTHS], ignore_index=True
    )
    sample.to_parquet(SAMPLE_PARQUET, index=False)
    return sample


def stat_columns(frame: pd.DataFrame) -> list[str]:
    """Flow statistics and packet histograms present in ``frame``, in a fixed order."""
    histograms = sorted(c for c in frame.columns if "_BIN" in c)
    return [c for c in STAT_COLUMNS_BASE if c in frame.columns] + histograms


def model_inputs(sample: pd.DataFrame) -> np.ndarray:
    """Packets (size, direction, inter-packet time, packet-major) then flow statistics.

    Packet sizes become ``log1p(size) / log1p(1500)`` and inter-packet times
    ``log1p`` of milliseconds, as for VNAT's sequences; direction is kept as
    given (+1, -1, 0 for padding). Laid out for `etaudit.neural.PacketAndFlowCNN`.
    """
    sizes = sample[[f"SIZE_{i}" for i in range(1, N_PACKETS + 1)]].to_numpy(dtype=np.float32)
    dirs = sample[[f"DIR_{i}" for i in range(1, N_PACKETS + 1)]].to_numpy(dtype=np.float32)
    gaps = sample[[f"IPT_{i}" for i in range(1, N_PACKETS + 1)]].to_numpy(dtype=np.float32)
    packets = np.stack(
        [np.log1p(sizes) / np.log1p(1500.0), dirs, np.log1p(np.clip(gaps, 0, None))], axis=2
    )
    stats = sample[stat_columns(sample)].to_numpy(dtype=np.float32)
    return np.concatenate([packets.reshape(len(sample), -1), stats], axis=1).astype(np.float32)


def server_test_mask(
    servers: pd.Series, rng: np.random.Generator, fraction: float = TEST_FRACTION
) -> np.ndarray:
    """Hold out whole servers until about ``fraction`` of flows are held out.

    Not stratified by service: one server address can serve several services
    (shared CDN addresses), so a per-service draw could put one server on
    both sides. Services whose every server lands in the test set cannot be
    learned and are left out of scoring (`score_present`).
    """
    sizes = servers.value_counts()
    order = rng.permutation(sizes.index.to_numpy())
    cumulative = sizes.loc[order].cumsum().to_numpy()
    n_servers = int(np.searchsorted(cumulative, fraction * len(servers))) + 1
    held_out = set(order[:n_servers])
    mask = servers.isin(held_out).to_numpy()
    if set(servers[mask]) & set(servers[~mask]):
        raise AssertionError("a server is on both sides of the split")
    return mask


def score_present(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Micro- and macro-F1, macro averaged over services present in ``y_true``.

    Unlike `etaudit.intervals.f1_scores`, which averages over a fixed class
    list, this ignores services absent from the test rows: with 180 services
    and monthly samples, many services are absent from any one test set, and
    counting them as zero would measure sampling, not the model.
    """
    labels, true_codes = np.unique(y_true, return_inverse=True)
    n = len(labels)
    pred_codes = pd.Index(labels).get_indexer(y_pred)
    pred_codes[pred_codes < 0] = n  # predicted a service absent from y_true
    cm = np.bincount(true_codes * (n + 1) + pred_codes, minlength=n * (n + 1)).reshape(n, n + 1)
    tp = np.diag(cm[:, :n]).astype(float)
    predicted = cm[:, :n].sum(axis=0)
    actual = cm.sum(axis=1)
    f1 = 2 * tp / (predicted + actual)
    return float(tp.sum() / cm.sum()), float(f1.mean())


def run_month(
    sample: pd.DataFrame,
    inputs: np.ndarray,
    train_month: int,
    protocol: str,
    model_factory: Callable[[int], object],
    n_trials: int,
    seed: int = SEED,
) -> pd.DataFrame:
    """Train on one month under ``random`` or ``server``; score held-out and other months.

    Each trial draws its split from ``default_rng([seed, 8, train_month, t])``
    (the same draws for both protocols' generators, used differently), fits
    on the training flows, and predicts the held-out flows of the training
    month. ``random`` models also predict every flow of every other month,
    which is the temporal protocol.

    Returns:
        One row per scored flow: ``trial``, ``protocol`` (``random``,
        ``server`` or ``temporal``), ``row``, ``month``, ``y_true``,
        ``y_pred``, ``seen_service`` (the service occurs in the training
        flows) and ``seen_server`` (the server address does).
    """
    in_month = np.flatnonzero(sample["month"].to_numpy() == train_month)
    month_frame = sample.iloc[in_month]
    labels = sample["APP"].to_numpy()
    servers = sample["DST_IP"].to_numpy()
    parts = []
    for t in range(n_trials):
        rng = np.random.default_rng([seed, 8, train_month, t])
        if protocol == "random":
            test_local = rng.random(len(in_month)) < TEST_FRACTION
        elif protocol == "server":
            test_local = server_test_mask(month_frame["DST_IP"].reset_index(drop=True), rng)
        else:
            raise ValueError(f"unknown protocol {protocol}")
        train_rows, test_rows = in_month[~test_local], in_month[test_local]
        model = model_factory(seed + t)
        model.fit(inputs[train_rows], labels[train_rows])
        trained_services = set(labels[train_rows])
        trained_servers = set(servers[train_rows])
        scored = [(protocol, test_rows)]
        if protocol == "random":
            other = np.flatnonzero(sample["month"].to_numpy() != train_month)
            scored.append(("temporal", other))
        for name, rows in scored:
            proba = model.predict_proba(inputs[rows])
            parts.append(
                pd.DataFrame(
                    {
                        "trial": t,
                        "protocol": name,
                        "row": rows,
                        "month": sample["month"].to_numpy()[rows],
                        "y_true": labels[rows],
                        "y_pred": np.asarray(model.classes_)[proba.argmax(axis=1)],
                        "seen_service": pd.Series(labels[rows]).isin(trained_services).to_numpy(),
                        "seen_server": pd.Series(servers[rows]).isin(trained_servers).to_numpy(),
                    }
                )
            )
        logger.info("month %d, %s, trial %d done", train_month, protocol, t)
    return pd.concat(parts, ignore_index=True).assign(train_month=train_month)


def server_bootstrap(
    scored: pd.DataFrame, servers: np.ndarray, n_boot: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Resample servers within each trial, rescore with `score_present`.

    The analogue of ADR-0011 for CESNET: flows to one server address share
    its behaviour, so the server is the resampled unit. ``scored`` holds the
    rows of one protocol (and one test month, if temporal).

    Returns:
        One row per resample with ``micro_f1`` and ``macro_f1``.
    """
    frame = scored.assign(server=servers[scored["row"].to_numpy()]).reset_index(drop=True)
    y_true = frame["y_true"].to_numpy()
    y_pred = frame["y_pred"].to_numpy()
    blocks = []
    for _, trial in frame.groupby("trial", sort=True):
        positions = trial.index.to_numpy()
        # .indices are positions within the trial; map them back to the frame
        blocks.append([positions[i] for i in trial.groupby("server", sort=False).indices.values()])
    draws = []
    for _ in range(n_boot):
        picked = [
            block[i] for block in blocks for i in rng.integers(0, len(block), size=len(block))
        ]
        idx = np.concatenate(picked)
        draws.append(score_present(y_true[idx], y_pred[idx]))
    return pd.DataFrame(draws, columns=["micro_f1", "macro_f1"])


RUNS_PARQUET = PATHS.interim / "cesnet_runs.parquet"


def cached_runs(
    sample: pd.DataFrame, n_trials: int, compute: Callable[[], pd.DataFrame]
) -> pd.DataFrame:
    """Notebook 08's predictions, reused while the code and settings behind them are unchanged.

    The key hashes this module, `etaudit.neural`, the sample's shape and labels,
    and ``n_trials``, as `etaudit.ood.cached_leave_one_app_out` does for
    notebook 06 (ADR-0013). Deleting the file forces a rerun.
    """
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()
    here = Path(__file__).parent
    for name in ("cesnet.py", "neural.py"):
        digest.update((here / name).read_bytes())
    digest.update(repr((sample.shape, n_trials)).encode())
    digest.update(pd.util.hash_pandas_object(sample[["APP", "DST_IP", "month"]]).to_numpy())
    key = digest.hexdigest()
    key_file = RUNS_PARQUET.with_suffix(".key")
    if RUNS_PARQUET.exists() and key_file.exists() and key_file.read_text().strip() == key:
        logger.info("reusing cached predictions from %s", RUNS_PARQUET.name)
        return pd.read_parquet(RUNS_PARQUET)
    runs = compute()
    runs.to_parquet(RUNS_PARQUET, index=False)
    key_file.write_text(key + "\n")
    return runs
