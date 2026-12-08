"""Linkage pairs rows only on exact keys, handles orientation, and never guesses."""

import numpy as np
import pandas as pd

from etaudit.linkage import link_features_to_windows


def _features(rows: list[tuple[str, int, int, float, float]]) -> pd.DataFrame:
    f = pd.DataFrame(
        {
            "labels": [r[0] for r in rows],
            "log_total_outgoing_packets": np.log([r[1] for r in rows]),
            "log_total_incoming_packets": np.log([r[2] for r in rows]),
            "flow_iat_max": [r[3] for r in rows],
            "flow_iat_mean": [r[4] for r in rows],
        }
    )
    f.index.name = "feature_row"
    return f


def _windows(rows: list[tuple[int, str, int, int, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["conn_id", "file_name", "n_out", "n_in", "iat_max", "iat_mean"]
    )


def test_exact_match_in_recorded_orientation():
    f = _features([("C2", 30, 25, 1.2345, 0.5)])
    w = _windows([(7, "vpn_ssh_capture3.pcap", 30, 25, 1.2345, 0.5)])
    links = link_features_to_windows(f, w)
    assert links[["feature_row", "conn_id", "orientation"]].to_numpy().tolist() == [
        [0, 7, "recorded"]
    ]


def test_swapped_orientation_is_matched_second():
    f = _features([("VOIP", 40, 22, 0.02, 0.01)])
    w = _windows([(3, "vpn_voip_capture1.pcap", 22, 40, 0.02, 0.01)])
    links = link_features_to_windows(f, w)
    assert links["orientation"].tolist() == ["swapped"]


def test_never_links_across_categories():
    # Same counts and timing, but the window's file says SSH (C2) and the row says CHAT.
    f = _features([("CHAT", 30, 25, 1.0, 0.5)])
    w = _windows([(1, "vpn_ssh_capture1.pcap", 30, 25, 1.0, 0.5)])
    assert link_features_to_windows(f, w).empty


def test_ties_pair_in_order_of_mean_inter_arrival_time():
    # Two rows and two windows identical on every key; the check column decides.
    f = _features([("C2", 30, 25, 1.0, 0.9), ("C2", 30, 25, 1.0, 0.1)])
    w = _windows(
        [
            (10, "vpn_ssh_capture1.pcap", 30, 25, 1.0, 0.1),
            (20, "vpn_ssh_capture2.pcap", 30, 25, 1.0, 0.9),
        ]
    )
    links = link_features_to_windows(f, w).set_index("feature_row")
    assert links.loc[0, "conn_id"] == 20
    assert links.loc[1, "conn_id"] == 10
    assert (links["iat_mean_abs_diff"] == 0).all()


def test_each_window_is_used_at_most_once():
    f = _features([("C2", 30, 25, 1.0, 0.5), ("C2", 30, 25, 1.0, 0.5)])
    w = _windows([(1, "vpn_ssh_capture1.pcap", 30, 25, 1.0, 0.5)])
    links = link_features_to_windows(f, w)
    assert len(links) == 1


def test_count_key_coverage_ignores_orientation_and_counts_each_window_once():
    from etaudit.linkage import count_key_coverage

    f = _features([("C2", 30, 25, 9.9, 9.9), ("C2", 25, 30, 9.9, 9.9), ("C2", 30, 25, 9.9, 9.9)])
    w = _windows(
        [
            (1, "vpn_ssh_capture1.pcap", 25, 30, 0.0, 0.0),
            (2, "vpn_ssh_capture1.pcap", 30, 25, 0.0, 0.0),
        ]
    )
    assert count_key_coverage(f, w) == 2
