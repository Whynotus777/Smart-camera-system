"""The /metrics text: valid lines, escaped labels, None left out, alerts and clips carried through."""

import re

from scs.site.metrics import render

STATUS = {
    "store_id": 'st"1', "healthy": False,
    "alerts": [{"key": "camera:cam01", "text": "cam01 down"}], "live_snapshot_age_s": None,
    "disk": {"used_pct": 71.5, "free_gb": 120.0, "evict_above_pct": 85.0},
    "clock": {"ntp_offset_s": -0.02, "ntp_synced": True}, "clips": {"uploaded": 3, "pending": 1},
    "upload": {"backend": "off", "problem": None},
    "cameras": [{"camera_id": "cam01", "ok": False, "recording_age_s": 95.0, "decode_fps": None,
                 "reconnects": 2,
                 "clock_drift_s": 0.4, "events_1h": {"pickup": 4}}],
}
SAMPLE = re.compile(r'^[a-z_0-9]+\{[a-z_]+="([^"\\]|\\.)*"(,[a-z_]+="([^"\\]|\\.)*")*\} -?[0-9.e+-]+$')


def test_every_line_is_a_comment_or_a_valid_sample():
    text = render(STATUS)
    lines = text.splitlines()
    assert text.endswith("\n") and lines
    assert all(line.startswith("# ") or SAMPLE.match(line) for line in lines)


def test_values_labels_and_gaps():
    text = render(STATUS)
    assert 'scs_store_healthy{store="st\\"1"} 0' in text  # the quote in the id is escaped
    assert 'scs_camera_up{store="st\\"1",camera="cam01"} 0' in text
    assert 'scs_camera_events_1h{store="st\\"1",type="pickup",camera="cam01"} 4' in text
    assert 'scs_clips{store="st\\"1",status="pending"} 1' in text
    assert 'scs_alert_active{store="st\\"1",key="camera:cam01"} 1' in text
    assert "scs_camera_decode_fps" not in text and "scs_live_snapshot_age_seconds" not in text  # None: not 0
    assert "scs_upload" not in text  # backend off
    assert text.count("# TYPE scs_camera_up") == 1


def test_ingest_counters_are_typed_counter_and_absent_when_unknown():
    cam = {**STATUS["cameras"][0], "reconnects": 2, "errors": 1, "dropped": 7}
    text = render({**STATUS, "cameras": [cam]})
    assert "# TYPE scs_camera_decode_errors_total counter" in text
    assert "# TYPE scs_camera_frames_dropped_total counter" in text
    assert 'scs_camera_reconnects_total{store="st\\"1",camera="cam01"} 2' in text
    assert 'scs_camera_decode_errors_total{store="st\\"1",camera="cam01"} 1' in text
    assert 'scs_camera_frames_dropped_total{store="st\\"1",camera="cam01"} 7' in text
    assert "scs_camera_decode_errors_total{" not in render(STATUS)  # live role has not reported them
