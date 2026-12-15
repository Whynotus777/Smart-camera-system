"""The pose wrist: an arm held out gives its wrist as the hand, a resting or unsure arm gives none."""

from __future__ import annotations

from scs.contracts import FrameRef, Pose
from scs.site.wrists import wrists_from_poses

REF = FrameRef(camera_id="c", epoch=0, seq=0, frame_idx=0, ts=0.0, width=640, height=360)


def pose(arm: dict[int, tuple[float, float, float]], track_id: int = 1) -> Pose:
    kps = [(100.0, 100.0, 0.9)] * 17
    for i, k in arm.items():
        kps[i] = k
    return Pose(frame=REF, track_id=track_id, keypoints=kps, model_id="stub")


OUT = {6: (100, 100, 0.9), 8: (160, 100, 0.9), 10: (220, 100, 0.9)}  # right arm straight out
DOWN = {6: (100, 100, 0.9), 8: (100, 160, 0.9), 10: (110, 100, 0.9)}  # right arm folded back to the shoulder


def test_the_arm_held_out_gives_its_wrist_as_a_fraction_of_the_frame() -> None:
    assert wrists_from_poses([pose(OUT)], 640, 360, 0.3) == {1: (220 / 640, 100 / 360)}


def test_a_folded_arm_and_an_unsure_wrist_give_none() -> None:
    sure = wrists_from_poses([pose(DOWN)], 640, 360, 0.3)
    unsure = wrists_from_poses([pose({**OUT, 10: (220, 100, 0.1)})], 640, 360, 0.3)
    assert sure == {1: None} and unsure == {1: None}


def test_the_arm_furthest_out_wins_and_each_person_gets_an_entry() -> None:
    left = {5: (100, 100, 0.9), 7: (130, 100, 0.9), 9: (160, 100, 0.9)}
    got = wrists_from_poses([pose({**OUT, **left}), pose(DOWN, track_id=2)], 640, 360, 0.3)
    assert got == {1: (220 / 640, 100 / 360), 2: None}


def test_extend_moves_the_hand_on_along_the_forearm_and_defaults_to_the_wrist() -> None:
    assert wrists_from_poses([pose(OUT)], 640, 360, 0.3, 0.5) == {1: (250 / 640, 100 / 360)}
    assert wrists_from_poses([pose(OUT)], 640, 360, 0.3, 0.0) == wrists_from_poses([pose(OUT)], 640, 360, 0.3)
