"""How many independent sessions stand behind each class.

A class with 10,000 windows from 390 sessions is not the same evidence as
10,000 windows from 10,000 sessions. These summaries make that visible before
any model is trained, as `docs/standards/validation.md` requires.
"""

from __future__ import annotations

import pandas as pd

from etaudit.config import CLASSES


def group_census(analysis: pd.DataFrame) -> pd.DataFrame:
    """Windows, connections and capture files per class, with concentration.

    ``top_connection_share`` is the share of a class's windows that come from
    its single largest connection, and ``top_capture_share`` the same for its
    largest capture file. Values near 1 mean the class is effectively one
    recording, however many windows it has.
    """
    rows = []
    for cls in CLASSES:
        sub = analysis[analysis["category"] == cls]
        per_conn = sub.groupby("conn_id").size()
        per_file = sub.groupby("file_name").size()
        if sub.empty:
            rows.append({"class": cls, "windows": 0, "connections": 0, "capture_files": 0})
            continue
        rows.append(
            {
                "class": cls,
                "windows": len(sub),
                "connections": per_conn.size,
                "capture_files": per_file.size,
                "applications": sub["app"].nunique(),
                "median_windows_per_connection": float(per_conn.median()),
                "max_windows_per_connection": int(per_conn.max()),
                "top_connection_share": float(per_conn.max() / len(sub)),
                "top_capture_share": float(per_file.max() / len(sub)),
            }
        )
    return pd.DataFrame(rows).set_index("class").fillna(0)


def link_coverage(features: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Released rows, linked rows and the linked share, per class and overall."""
    labels = features["labels"].astype(str)
    linked = labels.index.isin(links["feature_row"])
    table = (
        pd.DataFrame({"class": labels, "linked": linked})
        .groupby("class")["linked"]
        .agg(released="size", linked="sum")
        .reindex(list(CLASSES))
    )
    table.loc["ALL"] = table.sum()
    table["linked_share"] = table["linked"] / table["released"]
    return table
