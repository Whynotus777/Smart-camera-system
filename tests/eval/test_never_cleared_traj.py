"""Tests for eval/never_cleared_traj.py: trajectory features and the held-out-video cut."""

from eval import never_cleared_traj as nt

ZONE = (0.4, 0.3, 0.6, 0.5)
BOX = (0.3, 0.2, 0.7, 0.9)


def test_a_wrist_that_reaches_in_and_back_has_approach_retreat_and_dwell() -> None:
    ys = [0.9, 0.7, 0.45, 0.4, 0.45, 0.7, 0.9]
    frames = [(0.2 * i, BOX, [(0.5, y, 0.9)]) for i, y in enumerate(ys)]
    f = nt.features(frames, ZONE)
    assert f["dmin"] == 0 and f["inside"] == 3 / 7
    assert f["approach"] > 0.25 and f["retreat"] > 0.25 and f["dwell_s"] > 0.3


def test_frames_without_a_confident_wrist_give_the_far_default() -> None:
    f = nt.features([(0.0, BOX, [(0.5, 0.4, 0.1)])], ZONE)
    assert f["dmin"] == 1.0 and f["n_wrist"] == 0.0


def test_a_cut_is_fitted_without_the_held_out_video() -> None:
    rows = [{"video": f"v{i}", "label": "yes", "x": 1.0 + i} for i in range(4)]
    rows += [{"video": f"w{i}", "label": "no", "x": 0.1 * i} for i in range(4)]
    assert nt.lovo_cut(rows, "x") == {"no_removed": 3, "yes_lost": 0}
    assert nt.auc(rows, "x") == 1.0
