"""Tests for eval/never_cleared_lovo.py: the cut is fitted without the held-out video."""

from eval.never_cleared_lovo import fit, leave_one_video_out


def row(video: str, label: str, peak: float, dur: float) -> dict:
    return {"video": video, "label": label, "peak": peak, "dur": dur}


SEPARABLE = [
    row(v, label, peak, dur)
    for v in ("a", "b", "c")
    for label, peak, dur in (("no", 0.05, 4.0), ("no", 0.06, 3.0), ("yes", 0.30, 1.0), ("yes", 0.04, 0.5))
]


def test_fit_removes_the_no_events_without_losing_yes_ones_it_is_not_allowed_to() -> None:
    got, t1, t2 = fit(SEPARABLE, 0)
    assert got == 6 and t1 > 0.06 and t2 < 3.0
    assert not any(r["label"] == "yes" and r["peak"] < t1 and r["dur"] > t2 for r in SEPARABLE)


def test_leave_one_video_out_on_separable_data_removes_every_no_event() -> None:
    assert leave_one_video_out(SEPARABLE, 0) == {
        "no_removed": 6,
        "no_total": 6,
        "yes_lost": 0,
        "yes_total": 6,
    }


def test_a_cut_that_only_fits_one_video_does_not_carry_over() -> None:
    rows = [row("a", "no", 0.05, 4.0), row("b", "yes", 0.05, 4.0), row("c", "yes", 0.30, 1.0)]
    out = leave_one_video_out(rows, 0)
    assert out["no_removed"] == 0, "the only cut that removes the no event also removes a yes one"
