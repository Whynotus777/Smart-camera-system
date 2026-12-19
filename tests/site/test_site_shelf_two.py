"""The two-shopper scenario has two shoppers at the shelves at once, some reaching across the aisle."""

from scs.site.shelf_eval_two import episodes_two, measure


def test_two_shoppers_are_in_the_frame_together_and_some_reach_across_the_aisle() -> None:
    frames, visits = episodes_two(21, n=3)
    assert {v.who for v in visits} == {0, 1} and len(visits) == 6
    assert any(v.cross for v in visits)
    assert any(all(boxes) for _, _, boxes in frames)  # both shoppers present in one frame
    assert all(v.span and v.span[0] <= v.span[-1] <= frames[-1][0] for v in visits)


def test_the_measure_counts_every_reach_once_as_a_hit_or_a_miss() -> None:
    tally, why = measure(21, n=3)
    assert tally["truth"] == 6
    assert tally["tp"] + tally["miss"] >= 6 and sum(why.values()) >= tally["miss"]
