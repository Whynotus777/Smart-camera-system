"""Quarantine retention: clips holding faces are purged after a short, capped time, counted in metrics, and
optionally re-blurred with whole-person blur and released only when the re-audit passes."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from scs.site.blur import FaceBlurrer
from scs.site.clips import clip_path, process_due, quarantine_path
from scs.site.config import StoreConfig
from scs.site.metrics import render
from scs.site.quarantine import stats, sweep_quarantine, whole_people
from scs.site.status import collect

pytest_plugins = ["test_site_audit"]  # the due fixture: a due clip showing a generated figure



def quarantined(due) -> tuple[StoreConfig, object, object, Path]:  # noqa: ANN001
    cfg, log, e = due
    process_due(cfg, log, time.time(), say=lambda _: None, blurrer=lambda: FaceBlurrer(lambda _: []))
    held = quarantine_path(cfg.store_dir, e)
    assert held.is_file()
    return cfg, log, e, held


def age(path: Path, hours: float) -> None:
    t = time.time() - hours * 3600
    os.utime(path, (t, t))


def test_quarantine_limits_default_to_a_day_and_are_capped_at_three(cfg: StoreConfig) -> None:
    assert cfg.retention.quarantine_hours == 24 and cfg.retention.quarantine_reblur is False
    with pytest.raises(ValidationError):
        type(cfg.retention).model_validate({**cfg.retention.model_dump(), "quarantine_hours": 73})


def test_a_quarantined_clip_is_kept_a_day_then_purged_and_counted(due) -> None:  # noqa: F811
    cfg, log, e, held = quarantined(due)
    assert stats(cfg.store_dir)["count"] == 1 and stats(cfg.store_dir)["bytes"] > 0
    age(held, 20)
    assert sweep_quarantine(cfg, time.time()).kept == 1 and held.exists()
    age(held, 25)
    res = sweep_quarantine(cfg, time.time())
    assert res.purged == 1 and not held.exists()
    s = stats(cfg.store_dir)
    assert s == {"count": 0, "bytes": 0, "purged_total": 1}
    text = render(collect(cfg))
    assert 'scs_quarantine_purged_total{store="store-test"} 1' in text
    assert 'scs_quarantine_clips{store="store-test"} 0' in text


def test_a_shorter_configured_limit_purges_sooner(due) -> None:  # noqa: F811
    cfg, log, e, held = quarantined(due)
    cfg = cfg.model_copy(update={"retention": cfg.retention.model_copy(update={"quarantine_hours": 2})})
    age(held, 3)
    assert sweep_quarantine(cfg, time.time()).purged == 1


def test_reblur_releases_a_clip_only_when_the_reaudit_passes(due) -> None:  # noqa: F811
    cfg, log, e, held = quarantined(due)
    cfg = cfg.model_copy(update={"retention": cfg.retention.model_copy(update={"quarantine_reblur": True})})
    res = sweep_quarantine(cfg, time.time(), say=lambda _: None, log=log, make=lambda: whole_people(cfg))
    released = clip_path(cfg.store_dir, e)
    print("REBLUR", res, log.clip_counts())
    assert res.released == 1 and released.is_file() and not held.exists() and log.clip_counts() == {"done": 1}
    again = sweep_quarantine(cfg, time.time(), say=lambda _: None, log=log, make=lambda: whole_people(cfg))
    assert again.released == 0  # one attempt per clip

