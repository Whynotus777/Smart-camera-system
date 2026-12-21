"""Tests the dashboard line for the labelling queue and privacy: healthy, backlog, breach, missing queue."""

import json

from scs.site import preflight
from scs.site.config import StoreConfig
from scs.site.status import _queue_line, collect, render


def blurred(cfg: StoreConfig) -> StoreConfig:
    return cfg.model_copy(update={"privacy": cfg.privacy.model_copy(update={"blur_faces_on_export": True})})


def fill(cfg: StoreConfig, n: int) -> None:
    q = cfg.store_dir / "labelling" / "never_cleared" / "cam01"
    q.mkdir(parents=True, exist_ok=True)
    rows = [{"event_id": f"e{i}", "camera": "cam01", "zone": "s1", "ts": 50.0} for i in range(n)]
    (q / "queue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_a_healthy_store_shows_an_ok_queue_line_and_privacy_ok(cfg):
    page = render(collect(blurred(cfg)))
    assert "Labelling queue: 0 open" in page and "privacy: ok" in page
    assert "<p class=ok>Labelling queue" in page


def test_the_dashboard_agrees_with_healthz_fields_when_the_queue_is_full(cfg):
    c = blurred(cfg)
    fill(c, preflight.QUEUE_CAP)
    s = collect(c)
    page = render(s)
    assert s["queue"]["cap"] == "critical"
    assert "100% of the cap (critical)" in page and "<p class=bad>Labelling queue" in page


def test_a_privacy_breach_is_shown_as_bad(cfg):
    page = render(collect(cfg))
    assert "PRIVACY: blur before upload not enforced" in page and "<p class=bad>Labelling queue" in page


def test_a_missing_or_null_queue_renders_unavailable_without_breaking(cfg):
    s = collect(blurred(cfg))
    for q in (None, {}):
        page = render({**s, "queue": q})
        assert "Labelling queue: unavailable" in page and "privacy: ok" in page
    older = {k: v for k, v in s.items() if k not in ("queue", "privacy_ok")}
    assert "Labelling queue: unavailable. privacy: unknown" in render(older)
    assert "unavailable" in _queue_line({})


def test_the_dashboard_line_carries_no_paths_or_ids(cfg):
    c = blurred(cfg)
    fill(c, 3)
    line = _queue_line(collect(c))
    assert "labelling/" not in line and "e0" not in line and "thumbs" not in line
