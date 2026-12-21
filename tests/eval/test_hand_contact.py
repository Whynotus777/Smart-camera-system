"""Tests for eval/hand_contact.py: window shape, SVM separation, zone windows inside person boxes."""

import numpy as np

from eval import hand_contact as hc


def test_zone_windows_keep_only_centres_inside_a_person_box() -> None:
    ws = hc.zone_windows((0, 0, 100, 50), [(0, 0, 40, 50)], stride=20)
    assert ws and all(x <= 40 for x, _ in ws)
    assert hc.zone_windows((0, 0, 100, 50), [], stride=20) == []


def test_fit_scores_a_bright_blob_window_above_a_flat_one() -> None:
    rng = np.random.default_rng(0)
    flat, blob = [], []
    for _ in range(30):
        g = rng.integers(90, 110, (120, 120)).astype(np.uint8)
        flat.append(hc.window(hc.padded(g), 60, 60))
        b = g.copy()
        b[45:75, 45:75] = 250
        blob.append(hc.window(hc.padded(b), 60, 60))
    svm = hc.fit(flat + blob, [False] * 30 + [True] * 30)
    s = hc.score(svm, np.array(flat + blob))
    assert s[:30].max() < 0 < s[30:].min()


def test_window_at_the_frame_edge_still_has_a_full_descriptor() -> None:
    g = np.zeros((60, 60), np.uint8)
    assert hc.window(hc.padded(g), 0, 0).shape == hc.window(hc.padded(g), 30, 30).shape
