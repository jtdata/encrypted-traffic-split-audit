"""Leave-one-application-out evaluation of uncertainty and out-of-distribution scores.

The paper's second claim is that its model knows when it does not know: a
relative Mahalanobis score on the prototypical network's embedding, turned into
a p-value against held-out calibration data, flags traffic from applications
the model never trained on. This module tests that claim the way the rest of
the repo tests accuracy: on recordings the model has never seen.

One *condition* holds out one application entirely and draws one split of the
remaining applications' capture files. Every window ends up in exactly one
role:

* ``fit``: windows the model is trained on.
* ``window_cal``: random windows withheld from the fit recordings. Their
  sibling windows are in ``fit``. This is calibration as a random window split
  provides it, the paper's setting.
* ``recording_cal``: whole recordings withheld from fitting.
* ``id_test``: whole recordings of known applications, withheld from
  everything. A detector should *not* flag these.
* ``ood``: every window of the held-out application. A detector should flag
  these, at least when the application belongs to a class the model has not
  seen.

Comparing what the two calibration sets promise with what happens on
``id_test`` is the point of ADR-0013: a p-value or a conformal guarantee is
only as good as the exchangeability between calibration and test data.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from etaudit.config import CLASSES, SEED
from etaudit.models import class_index
from etaudit.splits import assert_groups_disjoint, split_test_mask

logger = logging.getLogger(__name__)

#: Roles a window can take in one condition.
ROLES = ("fit", "window_cal", "recording_cal", "id_test", "ood")

#: Share of each class taken at each stage of `ood_roles`.
STAGE_FRACTION = 0.2


def held_out_apps(unit: str) -> list[str]:
    """The applications a hold-out unit names: ``"rdp+ssh"`` holds out both."""
    return unit.split("+")


def ood_roles(
    analysis: pd.DataFrame,
    held_out: str,
    rng: np.random.Generator,
    fraction: float = STAGE_FRACTION,
) -> pd.Series:
    """Assign every window a role for one leave-one-application-out condition.

    ``held_out`` is one application, or several joined by ``+`` to hold out a
    whole class (``"rdp+ssh"`` removes C2 entirely).

    The known applications are split in three stages, each stratified by
    class: whole recordings for ``id_test``, then whole recordings of the
    remainder for ``recording_cal``, then random windows of what is left for
    ``window_cal``. The rest is ``fit``. Recording-level disjointness is
    asserted for ``id_test`` and ``recording_cal`` against everything fitted.

    Returns:
        One role per row of ``analysis``, aligned with its index.
    """
    category = analysis["category"].reset_index(drop=True)
    files = analysis["file_name"].reset_index(drop=True)
    role = np.full(len(analysis), "fit", dtype=object)
    role[analysis["app"].isin(held_out_apps(held_out)).to_numpy()] = "ood"
    for name, grouped in (("id_test", True), ("recording_cal", True), ("window_cal", False)):
        pool = np.flatnonzero(role == "fit")
        mask = split_test_mask(
            category.iloc[pool], files.iloc[pool] if grouped else None, rng, fraction
        )
        role[pool[mask]] = name
    for name in ("id_test", "recording_cal"):
        involved = np.isin(role, ["fit", "window_cal", name])
        assert_groups_disjoint(files[involved].reset_index(drop=True), role[involved] == name)
    return pd.Series(role, index=analysis.index, name="role")


def mahalanobis_scores(
    reference: np.ndarray, labels: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mahalanobis and relative Mahalanobis distances to the nearest class.

    Class means come from ``reference`` per label, with one covariance shared
    across classes (the usual choice for Mahalanobis OOD scores). The relative
    version subtracts the distance under a single Gaussian fitted to all of
    ``reference`` (Ren et al., 2021), which the paper adopts: it discounts
    directions in which everything, in-distribution or not, is far from the
    class means. Pseudoinverses are used, as in the paper.

    Returns:
        ``(md, rmd)``: for each point the minimum over classes of the squared
        Mahalanobis distance, and of the relative distance. Larger means more
        unusual.
    """
    classes = np.unique(labels)
    means = np.stack([reference[labels == c].mean(axis=0) for c in classes])
    centred = reference - means[np.searchsorted(classes, labels)]
    shared = np.linalg.pinv(np.cov(centred, rowvar=False))
    background_mean = reference.mean(axis=0)
    background = np.linalg.pinv(np.cov(reference, rowvar=False))

    def squared(diff: np.ndarray, precision: np.ndarray) -> np.ndarray:
        return np.einsum("ij,jk,ik->i", diff, precision, diff)

    per_class = np.stack([squared(points - m, shared) for m in means], axis=1)
    base = squared(points - background_mean, background)
    return per_class.min(axis=1), (per_class - base[:, None]).min(axis=1)


def conformal_p_values(
    cal_scores: np.ndarray, cal_pred: np.ndarray, scores: np.ndarray, pred: np.ndarray
) -> np.ndarray:
    """Conformal p-values of OOD scores, per predicted class.

    For a test window predicted as class k, the p-value is the share of
    calibration windows also predicted as k whose score is at least as large,
    counting the test window itself: ``(1 + #{cal >= s}) / (n_k + 1)``. This
    is the distribution-free counterpart of the paper's kernel-density
    p-value (ADR-0013). Classes with no calibration predictions get p = 1.
    """
    out = np.ones(len(scores))
    for k in np.unique(pred):
        ref = np.sort(cal_scores[cal_pred == k])
        if len(ref) == 0:
            continue
        at = pred == k
        at_least = len(ref) - np.searchsorted(ref, scores[at], side="left")
        out[at] = (1 + at_least) / (len(ref) + 1)
    return out


def conformal_sets(
    cal_proba: np.ndarray, cal_y: np.ndarray, proba: np.ndarray, alpha: float
) -> np.ndarray:
    """Split-conformal prediction sets with the ``1 - p(true class)`` score.

    Calibration windows whose true class the model never saw cannot occur (the
    held-out application is not in either calibration set), so every
    calibration score is defined.

    Returns:
        Boolean array, rows = windows, columns = classes, ``True`` where the
        class is in the set. If calibration and test are exchangeable, the true
        class is in the set for at least ``1 - alpha`` of test windows.
    """
    scores = 1.0 - cal_proba[np.arange(len(cal_y)), cal_y]
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    threshold = np.quantile(scores, level, method="higher")
    return (1.0 - proba) <= threshold


@dataclass
class OodModel:
    """A model family to evaluate: how to build it and what it reads."""

    name: str
    factory: Callable[[int], object]
    inputs: np.ndarray
    has_embedding: bool = False


def run_condition(
    analysis: pd.DataFrame,
    role: pd.Series,
    model: OodModel,
    seed: int,
) -> pd.DataFrame:
    """Fit one model on the ``fit`` windows of one condition and score the rest.

    Returns:
        One row per non-fit window: ``row``, ``role``, ``y_true`` (code in
        `CLASSES`), ``y_pred``, ``msp`` (maximum predicted probability),
        ``p_0`` to ``p_4`` (probabilities over all five classes, 0 for a class
        absent from training), and for models with an embedding ``md`` and
        ``rmd`` (`mahalanobis_scores`, reference = the fit windows).
    """
    y = class_index(analysis["category"], CLASSES)
    roles = role.to_numpy()
    fit = roles == "fit"
    scored = ~fit
    est = model.factory(seed)
    est.fit(model.inputs[fit], y[fit])
    present = np.asarray(est.classes_)
    proba_present = est.predict_proba(model.inputs[scored])
    proba = np.zeros((scored.sum(), len(CLASSES)))
    proba[:, present] = proba_present
    frame = pd.DataFrame(
        {
            "row": np.flatnonzero(scored),
            "role": roles[scored],
            "y_true": y[scored],
            "y_pred": proba.argmax(axis=1),
            "msp": proba.max(axis=1),
        }
    )
    frame[[f"p_{k}" for k in range(len(CLASSES))]] = proba
    if model.has_embedding:
        md, rmd = mahalanobis_scores(
            est.embed(model.inputs[fit]), y[fit], est.embed(model.inputs[scored])
        )
        frame["md"] = md
        frame["rmd"] = rmd
    return frame


def run_leave_one_app_out(
    analysis: pd.DataFrame,
    models: list[OodModel],
    apps: list[str] | None = None,
    n_trials: int = 3,
    seed: int = SEED,
) -> pd.DataFrame:
    """Every model, every held-out application, ``n_trials`` splits each.

    Condition ``(app, t)`` draws its roles from ``default_rng([seed, 6, i, t])``
    where ``i`` is the application's position, and every model in that
    condition sees the same roles, so models are compared on identical data.
    Model seeds are ``seed + t``. An entry of ``apps`` may be a hold-out unit
    such as ``"rdp+ssh"`` (`held_out_apps`); its name goes in the ``app``
    column. Appending units leaves earlier conditions' splits unchanged.

    Returns:
        The concatenated `run_condition` frames with ``app``, ``trial`` and
        ``model`` columns added.
    """
    apps = apps or sorted(analysis["app"].unique())
    parts = []
    for i, app in enumerate(apps):
        for t in range(n_trials):
            role = ood_roles(analysis, app, np.random.default_rng([seed, 6, i, t]))
            for model in models:
                frame = run_condition(analysis, role, model, seed + t)
                parts.append(frame.assign(app=app, trial=t, model=model.name))
                logger.info("held out %s, trial %d, %s done", app, t, model.name)
    return pd.concat(parts, ignore_index=True)


#: OOD scores, each oriented so that larger means "more likely out of distribution".
SCORES = {
    "msp": lambda frame: 1.0 - frame["msp"].to_numpy(),
    "md": lambda frame: frame["md"].to_numpy(),
    "rmd": lambda frame: frame["rmd"].to_numpy(),
}


def _available(frame: pd.DataFrame, name: str) -> bool:
    """Whether a score exists for this model (embedding scores only for some)."""
    return name in frame and not frame[name].isna().all()


def _conditions(results: pd.DataFrame):
    yield from results.groupby(["app", "trial", "model"], sort=True)


def detection_table(results: pd.DataFrame) -> pd.DataFrame:
    """How well each score separates the held-out application from unseen known recordings.

    Per condition, model and score: AUROC with ``ood`` windows as positives
    and ``id_test`` windows as negatives, and the false-positive rate at the
    threshold that flags 95% of the ``ood`` windows. Threshold-free, so it
    measures the score itself, not its calibration.
    """
    from sklearn.metrics import roc_auc_score

    rows = []
    for (app, trial, model), frame in _conditions(results):
        frame = frame[frame["role"].isin(["id_test", "ood"])]
        positive = (frame["role"] == "ood").to_numpy()
        for name, fn in SCORES.items():
            if not _available(frame, name):
                continue
            s = fn(frame)
            threshold = np.quantile(s[positive], 0.05)
            rows.append(
                {
                    "app": app,
                    "trial": trial,
                    "model": model,
                    "score": name,
                    "auroc": roc_auc_score(positive, s),
                    "fpr_at_95tpr": float((s[~positive] >= threshold).mean()),
                }
            )
    return pd.DataFrame(rows)


def calibrated_flag_rates(results: pd.DataFrame, level: float = 0.05) -> pd.DataFrame:
    """What a p-value threshold promises and what it delivers, per calibration set.

    For each condition, model, score and calibration role, p-values come from
    `conformal_p_values` against that role's windows, and a window is flagged
    when ``p <= level``. If calibration were exchangeable with new recordings,
    about ``level`` of ``id_test`` windows would be flagged.

    Returns:
        ``false_alarm`` (share of ``id_test`` flagged) and ``detection`` (share
        of ``ood`` flagged), per condition, model, score and calibration role.
    """
    rows = []
    for (app, trial, model), frame in _conditions(results):
        for name, fn in SCORES.items():
            if not _available(frame, name):
                continue
            s = fn(frame)
            pred = frame["y_pred"].to_numpy()
            role = frame["role"].to_numpy()
            for cal in ("window_cal", "recording_cal"):
                ref = role == cal
                p = conformal_p_values(s[ref], pred[ref], s, pred)
                flagged = p <= level
                rows.append(
                    {
                        "app": app,
                        "trial": trial,
                        "model": model,
                        "score": name,
                        "calibration": cal,
                        "false_alarm": float(flagged[role == "id_test"].mean()),
                        "detection": float(flagged[role == "ood"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def conformal_table(results: pd.DataFrame, alpha: float = 0.1) -> pd.DataFrame:
    """Coverage and size of conformal prediction sets, per calibration set.

    Returns, per condition, model and calibration role: ``coverage`` on
    ``id_test`` (target ``1 - alpha``), the mean set size there, and on the
    held-out application the share of empty sets (the model rules out every
    class it knows) and the mean set size.
    """
    proba_cols = [f"p_{k}" for k in range(len(CLASSES))]
    rows = []
    for (app, trial, model), frame in _conditions(results):
        proba = frame[proba_cols].to_numpy()
        y = frame["y_true"].to_numpy()
        role = frame["role"].to_numpy()
        for cal in ("window_cal", "recording_cal"):
            ref = role == cal
            sets = conformal_sets(proba[ref], y[ref], proba, alpha)
            idt, ood = role == "id_test", role == "ood"
            rows.append(
                {
                    "app": app,
                    "trial": trial,
                    "model": model,
                    "calibration": cal,
                    "coverage": float(sets[idt, y[idt]].mean()),
                    "set_size": float(sets[idt].sum(axis=1).mean()),
                    "ood_empty": float((sets[ood].sum(axis=1) == 0).mean()),
                    "ood_set_size": float(sets[ood].sum(axis=1).mean()),
                }
            )
    return pd.DataFrame(rows)


#: Source files whose content decides what `run_leave_one_app_out` computes.
_CACHE_SOURCES = ("ood.py", "neural.py", "models.py", "splits.py", "sequences.py")


def cache_key(
    analysis: pd.DataFrame, models: list[OodModel], apps: list[str], n_trials: int, seed: int
) -> str:
    """A hash of everything the leave-one-application-out results depend on.

    Covers the run's settings, the shape and labels of the data, each model's
    inputs, and the source of the modules that define the models, roles and
    splits, so editing any of them invalidates the cache.
    """
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()
    here = Path(__file__).parent
    for name in _CACHE_SOURCES:
        digest.update((here / name).read_bytes())
    digest.update(repr((apps, n_trials, seed, analysis.shape)).encode())
    digest.update(pd.util.hash_pandas_object(analysis[["category", "app", "file_name"]]).to_numpy())
    for model in models:
        digest.update(model.name.encode())
        digest.update(np.ascontiguousarray(model.inputs).tobytes()[:1_000_000])
        digest.update(repr(model.inputs.shape).encode())
    return digest.hexdigest()


def cached_leave_one_app_out(
    analysis: pd.DataFrame,
    models: list[OodModel],
    path,
    apps: list[str] | None = None,
    n_trials: int = 3,
    seed: int = SEED,
) -> pd.DataFrame:
    """`run_leave_one_app_out`, stored at ``path`` and reused while `cache_key` matches.

    The full run takes about an hour on two cores. The cache lives in
    ``data/interim`` (never committed) next to a ``.key`` file; a changed key
    reruns everything and overwrites both. Deleting the file forces a rerun.
    """
    from pathlib import Path

    path = Path(path)
    apps = apps or sorted(analysis["app"].unique())
    key = cache_key(analysis, models, apps, n_trials, seed)
    key_file = path.with_suffix(".key")
    if path.exists() and key_file.exists() and key_file.read_text().strip() == key:
        logger.info("reusing cached results from %s", path.name)
        return pd.read_parquet(path)
    results = run_leave_one_app_out(analysis, models, apps, n_trials, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(path, index=False)
    key_file.write_text(key + "\n")
    return results
