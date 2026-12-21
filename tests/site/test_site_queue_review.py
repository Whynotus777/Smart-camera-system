"""Tests never_cleared queue review: counts, label checks, the contact sheet, and the export."""

import json

import cv2
import numpy as np
import pytest

from scs.site import queue_review as qr


def queue(store, cam, ids, thumb=True):
    d = qr.root(store) / cam
    (d / "thumbs").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in ids:
        if thumb:
            cv2.imwrite(str(d / "thumbs" / f"{i}.jpg"), np.full((60, 90, 3), 120, np.uint8))
        rows.append(
            {
                "event_id": i,
                "camera": cam,
                "zone": "s1",
                "ts": 1.0,
                "t_end": 2.5,
                "track": 3,
                "duration_s": 1.5,
                "peak_zone_motion": 0.2,
                "median_wrist_speed": None,
                "thumbnail": f"{i}.jpg" if thumb else None,
                "label": None,
            }
        )
    (d / "queue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_labels_move_candidates_from_open_to_labelled_and_the_latest_label_wins(tmp_path):
    queue(tmp_path, "cam01", ["a", "b"])
    queue(tmp_path, "cam02", ["c"], thumb=False)
    assert qr.summary(tmp_path) == {
        "queued": 3,
        "open": 3,
        "yes": 0,
        "no": 0,
        "unclear": 0,
        "with_thumbnail": 2,
    }
    qr.label(tmp_path, "a", "no")
    qr.label(tmp_path, "a", "yes")
    s = qr.summary(tmp_path)
    assert s["open"] == 2 and s["yes"] == 1 and s["no"] == 0


def test_only_a_known_candidate_and_a_known_label_are_accepted(tmp_path):
    queue(tmp_path, "cam01", ["a"])
    with pytest.raises(ValueError):
        qr.label(tmp_path, "a", "maybe")
    with pytest.raises(KeyError):
        qr.label(tmp_path, "zz", "yes")
    assert not (qr.root(tmp_path) / "labels.jsonl").exists()


def test_the_contact_sheet_holds_only_candidates_with_a_finished_thumbnail(tmp_path):
    queue(tmp_path, "cam01", ["a", "b"])
    queue(tmp_path, "cam02", ["c"], thumb=False)
    out = tmp_path / "sheet.png"
    assert qr.sheet(qr.rows(tmp_path), out) == 2
    assert cv2.imread(str(out)).shape == (qr.TILE, 4 * qr.TILE, 3)


def test_the_export_holds_labelled_rows_with_features_and_no_pixels(tmp_path):
    queue(tmp_path, "cam01", ["a", "b"])
    qr.label(tmp_path, "b", "no")
    out = tmp_path / "labelled.jsonl"
    assert qr.export(tmp_path, out) == {"no": 1}
    (row,) = [json.loads(x) for x in out.read_text().splitlines()]
    assert row["event_id"] == "b" and row["label"] == "no" and row["duration_s"] == 1.5
    assert "thumbnail" not in row and "dir" not in row
