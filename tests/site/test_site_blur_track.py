"""IoU face tracker: a confident detection is blurred at once and kept for hold_frames after its last hit,
a weak one only once it recurs, a moving face is followed by its velocity, faces keep separate tracks."""

from __future__ import annotations

from scs.site.blur import Box
from scs.site.blur_track import FaceTracker

FACE: Box = (100, 100, 40, 40)


def test_a_confident_face_is_blurred_and_kept_for_hold_frames_after_its_last_hit():
    t = FaceTracker(hold_frames=3)
    assert t.update([(FACE, 0.9)], spawn_conf=0.2) == [FACE]
    assert [bool(t.update([], 0.2)) for _ in range(5)] == [True, True, True, False, False]
    assert t.tracks == []


def test_a_weak_detection_is_silent_until_it_recurs():
    t = FaceTracker(confirm_hits=2)
    assert t.update([(FACE, 0.1)], spawn_conf=0.2) == []
    assert t.update([(FACE, 0.1)], 0.2) == [FACE]
    assert t.update([(FACE, 0.1)], 0.2) == [FACE]


def test_a_weak_detection_that_never_recurs_is_dropped():
    t = FaceTracker()
    t.update([(FACE, 0.1)], 0.2)
    assert [t.update([], 0.2) for _ in range(3)] == [[], [], []] and t.tracks == []


def test_a_weak_detection_extends_a_confirmed_track():
    t = FaceTracker()
    t.update([(FACE, 0.9)], 0.2)
    assert t.update([((104, 100, 40, 40), 0.07)], 0.2) == [(104, 100, 40, 40)]


def test_a_moving_face_is_followed_through_a_miss_by_its_velocity():
    t = FaceTracker(hold_frames=2)
    for step in range(4):
        t.update([((100 + 10 * step, 100, 40, 40), 0.9)], 0.2)
    (x, y, w, h), = t.update([], 0.2)
    assert 135 <= x <= 145 and (y, w, h) == (100, 40, 40)  # the last box was at x=130, moving ~10 px/frame


def test_two_faces_keep_two_tracks_and_one_leaving_does_not_drop_the_other():
    t = FaceTracker(hold_frames=1)
    other: Box = (300, 100, 40, 40)
    assert sorted(t.update([(FACE, 0.9), (other, 0.9)], 0.2)) == [FACE, other]
    assert other in t.update([(other, 0.9)], 0.2)
    assert len(t.tracks) == 2  # the first face is still coasting
    t.update([(other, 0.9)], 0.2)
    assert len(t.tracks) == 1
