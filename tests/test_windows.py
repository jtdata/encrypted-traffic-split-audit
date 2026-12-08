"""Window boundaries, packet threshold and direction convention, on hand-built data."""

import numpy as np
import pandas as pd

from etaudit.windows import rebuild_windows


def _distilled(conns: list[tuple[list[float], list[int], str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamps": [c[0] for c in conns],
            "directions": [c[1] for c in conns],
            "file_names": [c[2] for c in conns],
        }
    )


def test_windows_align_to_capture_file_start_not_connection_start():
    # Connection 0 starts the file at t=0. Connection 1 starts at t=8, so with
    # 10-second windows aligned to the file its packets at 8 and 12 fall in
    # windows 0 and 1. Aligned to its own start they would share window 0.
    conn0 = ([0.0, 1.0, 2.0], [1, 0, 1], "vpn_ssh_capture1.pcap")
    conn1 = ([8.0, 8.5, 12.0, 12.5], [0, 0, 1, 1], "vpn_ssh_capture1.pcap")
    w = rebuild_windows(_distilled([conn0, conn1]), window_seconds=10.0, min_packets=2)
    got = w[w.conn_id == 1][["window", "n_packets"]].to_numpy().tolist()
    assert got == [[0, 2], [1, 2]]


def test_windows_below_min_packets_are_dropped():
    conn = ([0.0, 1.0, 2.0, 15.0], [1, 1, 1, 1], "vpn_voip_capture1.pcap")
    w = rebuild_windows(_distilled([conn]), window_seconds=10.0, min_packets=2)
    assert w["window"].tolist() == [0]  # the single packet in window 1 is dropped
    assert w["n_packets"].tolist() == [3]


def test_outgoing_is_the_direction_of_the_connections_first_packet():
    # First packet (after sorting by time) has direction 0, so direction 0 is "out".
    conn = ([2.0, 0.0, 1.0, 3.0], [1, 0, 1, 1], "nonvpn_rdp_capture1.pcap")
    w = rebuild_windows(_distilled([conn]), window_seconds=10.0, min_packets=2)
    assert (w.loc[0, "n_out"], w.loc[0, "n_in"]) == (1, 3)


def test_inter_arrival_statistics_use_time_sorted_packets():
    conn = ([3.0, 0.0, 1.0], [1, 1, 1], "vpn_ssh_capture1.pcap")
    w = rebuild_windows(_distilled([conn]), window_seconds=10.0, min_packets=2)
    assert w.loc[0, "iat_min"] == 1.0
    assert w.loc[0, "iat_max"] == 2.0
    assert np.isclose(w.loc[0, "iat_mean"], 1.5)


def test_connection_alignment_counts_from_the_connections_own_first_packet():
    conn0 = ([0.0, 1.0, 2.0], [1, 0, 1], "vpn_ssh_capture1.pcap")
    conn1 = ([8.0, 8.5, 12.0, 12.5], [0, 0, 1, 1], "vpn_ssh_capture1.pcap")
    w = rebuild_windows(
        _distilled([conn0, conn1]), window_seconds=10.0, min_packets=2, alignment="connection"
    )
    assert w[w.conn_id == 1][["window", "n_packets"]].to_numpy().tolist() == [[0, 4]]
