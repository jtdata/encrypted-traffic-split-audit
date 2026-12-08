import pandas as pd

from etaudit.census import group_census, link_coverage


def test_census_counts_and_concentration():
    analysis = pd.DataFrame(
        {
            "category": ["VOIP"] * 4 + ["CHAT"] * 2,
            "conn_id": [1, 1, 1, 2, 3, 4],
            "file_name": ["f1", "f1", "f1", "f2", "f3", "f3"],
            "app": ["voip"] * 4 + ["skype-chat"] * 2,
        }
    )
    census = group_census(analysis)
    assert census.loc["VOIP", "connections"] == 2
    assert census.loc["VOIP", "capture_files"] == 2
    assert census.loc["VOIP", "top_connection_share"] == 0.75
    assert census.loc["CHAT", "top_capture_share"] == 1.0
    assert census.loc["C2", "windows"] == 0


def test_link_coverage_counts_linked_rows_per_class():
    features = pd.DataFrame({"labels": ["C2", "C2", "VOIP", "VOIP"]})
    links = pd.DataFrame({"feature_row": [0, 2, 3]})
    cov = link_coverage(features, links)
    assert cov.loc["C2", "linked"] == 1
    assert cov.loc["ALL", "linked"] == 3
    assert cov.loc["VOIP", "linked_share"] == 1.0
