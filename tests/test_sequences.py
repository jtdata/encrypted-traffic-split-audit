import numpy as np
import pandas as pd

from etaudit.sequences import CHANNELS, build_sequence_array, encode_packets


def test_encode_pads_and_marks_direction():
    ts = np.array([0.0, 0.001, 0.003])
    seq, n = encode_packets(ts, np.array([100.0, 1500.0, 60.0]), np.array([True, False, True]), 5)
    assert seq.shape == (5, len(CHANNELS))
    assert n == 3
    assert np.allclose(seq[:3, 1], [1, -1, 1])
    assert np.isclose(seq[1, 0], 1.0)  # 1500 bytes is the top of the size scale
    assert np.isclose(seq[0, 2], 0.0) and np.isclose(seq[2, 2], np.log1p(2.0))
    assert not seq[3:].any()  # padding is all zeros


def test_encode_truncates_to_length():
    ts = np.arange(10, dtype=float)
    seq, n = encode_packets(ts, np.full(10, 100.0), np.ones(10, bool), 4)
    assert n == 4 and seq.shape == (4, 3)


def test_sequences_pick_each_windows_packets():
    # One connection, packets at 0..3 s and 10..12 s; windows of 5 s.
    distilled = pd.DataFrame(
        {
            "timestamps": [[0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0]],
            "sizes": [[10, 20, 30, 40, 50, 60, 70]],
            "directions": [[1, 0, 1, 0, 1, 0, 1]],
        }
    )
    windows = pd.DataFrame({"conn_id": [0, 0], "window_start": [0.0, 10.0]})
    seqs, counts = build_sequence_array(distilled, windows, np.array([1, 0]), 8, 5.0)
    assert list(counts) == [3, 4]
    expected = np.log1p(50.0) / np.log1p(1500)
    assert np.isclose(seqs[0, 0, 0], expected)  # rows come back in the order asked
