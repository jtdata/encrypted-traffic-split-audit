"""Write the numbers a notebook reports, so prose is never hand-transcribed."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from etaudit.config import PATHS


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_results(notebook: str, results: dict[str, Any]) -> None:
    """Write ``reports/results_<notebook>.json`` with plain JSON types, sorted keys."""
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    path = PATHS.reports / f"results_{notebook}.json"
    path.write_text(json.dumps(_plain(results), indent=2, sort_keys=True) + "\n", encoding="utf-8")
