"""Offline preflight of store configs: privacy fail-closed, config, disk headroom, labelling-queue health."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from scs.site import budget, commission, queue_review
from scs.site.config import StoreConfig, check

SCHEMA = "scs.preflight/1"
QUEUE_CAP = 500  # CandidateQueue stops adding at this many lines per camera


def privacy(cfg: StoreConfig) -> dict[str, Any]:
    """Fails when the store could let unblurred faces leave, or when audio or face recognition is on."""
    bad = commission.refusals(cfg)
    bad += [] if cfg.privacy.audio is False else ["privacy.audio is on"]
    bad += [] if cfg.privacy.face_recognition is False else ["privacy.face_recognition is on"]
    return {
        "check": "privacy",
        "result": "fail" if bad else "pass",
        "detail": "; ".join(bad) or "blur enforced, no audio, no face recognition",
    }


def config(cfg: StoreConfig) -> dict[str, Any]:
    issues = check(cfg)
    return {
        "check": "config",
        "result": "fail" if issues else "pass",
        "detail": "; ".join(issues) or f"{len(cfg.cameras)} cameras, secrets named and present",
    }


def disk(cfg: StoreConfig) -> dict[str, Any]:
    root = cfg.store_dir
    while not root.exists() and root != root.parent:
        root = root.parent
    total, used, _ = shutil.disk_usage(root)
    need = budget.estimate(cfg).disk_tb_for_retention * 1024
    usable = total * cfg.retention.disk_low_pct / 100 / 1e9 - used / 1e9
    ok = usable >= need
    return {
        "check": "disk",
        "result": "pass" if ok else "fail",
        "detail": f"{usable:.0f} GB usable, retention needs {need:.0f} GB",
        "usable_gb": round(usable, 1),
        "need_gb": round(need, 1),
    }


def queue(cfg: StoreConfig) -> dict[str, Any]:
    """Warns when a camera's queue is at its cap, so new candidates drop, or it cannot be written."""
    root = queue_review.root(cfg.store_dir)
    probe = root if root.exists() else cfg.store_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    writable = os.access(probe, os.W_OK)
    full = [
        q.parent.name
        for q in sorted(root.glob("*/queue.jsonl"))
        if sum(1 for line in q.read_text().splitlines() if line.strip()) >= QUEUE_CAP
    ]
    s = queue_review.summary(cfg.store_dir)
    problems = ([] if writable else [f"{probe} is not writable"]) + (
        [f"at the {QUEUE_CAP} cap: {', '.join(full)}"] if full else []
    )
    enabled = cfg.interaction.queue_never_cleared
    return {
        "check": "labelling_queue",
        "result": "fail" if not writable and enabled else "warn" if problems or not enabled else "pass",
        "detail": "; ".join(problems + ([] if enabled else ["queue_never_cleared is off"]))
        or f"{s['queued']} queued, {s['open']} open",
        **s,
    }


def store(path: Path) -> dict[str, Any]:
    try:
        cfg = StoreConfig.load(path)
    except Exception as ex:  # noqa: BLE001 (an unreadable config is a failed store, not a crashed run)
        return {
            "config": str(path),
            "result": "fail",
            "checks": [{"check": "load", "result": "fail", "detail": f"{type(ex).__name__}: {ex}"[:300]}],
        }
    checks = [privacy(cfg), config(cfg), disk(cfg), queue(cfg)]
    verdict = (
        "fail"
        if any(c["result"] == "fail" for c in checks)
        else "warn"
        if any(c["result"] == "warn" for c in checks)
        else "pass"
    )
    return {"config": str(path), "site_id": cfg.site_id, "result": verdict, "checks": checks}


def preflight(paths: list[Path]) -> dict[str, Any]:
    stores = [store(p) for p in paths]
    ids = [s.get("site_id") for s in stores if s.get("site_id")]
    dup = sorted({str(i) for i in ids if ids.count(i) > 1})
    return {
        "schema": SCHEMA,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stores": stores,
        "duplicate_site_ids": dup,
        "passed": not dup and all(s["result"] != "fail" for s in stores),
    }
