"""Tests for eval/gate_totals.py: the gate number is true and false positives, never recall."""

from eval.gate_totals import totals

LINES = [
    "USING /x/shelf.py",
    "7 base overhead pi=23:1.000/1.000 pu=18:1.000/0.500 to=19:0.947/1.000",
    "7 half overhead_linger pi=18:1.000/0.947 pu=12:0.917/1.000 to=29:1.000/1.000",
    "CELLS_DONE",
]


def test_the_gate_number_counts_precision_weighted_positives_over_every_cell() -> None:
    assert totals(LINES) == {"predictions": 119, "tp": 117, "fp": 2}


def test_lines_without_cells_add_nothing() -> None:
    assert totals(["CELLS_DONE"]) == {"predictions": 0, "tp": 0, "fp": 0}
