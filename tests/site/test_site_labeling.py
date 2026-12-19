"""Auto-labeling: confidence routing, safety clips always to a human, audit sampling that never blocks, and
the Label Studio export/import round trip on 20 synthetic clips."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from site_helpers import store_dict

from scs.site.cli import main
from scs.site.clips import append_manifest, manifest_path, read_manifest
from scs.site.config import StoreConfig
from scs.site.labeling import audited, auto_label, enqueue, export_tasks, human_labels, merge, read_queue

T0 = 1_797_000_000.0


def rec(i: int, conf: float, event_type: str = "shelf_interaction",
        kind: str | None = "pickup_candidate") -> dict:
    return {"schema": "scs.site.manifest/2", "clip_id": f"clip{i:02d}", "event_type": event_type,
            "kind": kind, "confidence": conf, "sku_candidates": ["sku-cola-12oz"],
            "clip": f"clips/x/cam01_clip{i:02d}.mp4", "event_offset_s": 4.0, "end_offset_s": 5.0,
            "t_event": T0 + i}


def store(tmp_path: Path, **labeling: object) -> StoreConfig:
    lab = {"audit_sample_rate": 0.0, **labeling}
    return StoreConfig.model_validate(store_dict(tmp_path, labeling=lab))


def test_threshold_routes_uncertain_clips_to_humans(tmp_path: Path):
    cfg = store(tmp_path, auto_accept_min_conf=0.7)
    low, why_low = auto_label(cfg, rec(1, 0.69))
    high, why_high = auto_label(cfg, rec(2, 0.7))
    assert why_low == "uncertain" and low["label"]["status"] == "pending_review"
    assert why_high is None and high["label"] == {"action": "pickup", "sku": "sku-cola-12oz",
                                                  "labeler": "auto:event-v1", "source": "auto",
                                                  "confidence": 0.7, "status": "accepted"}


@pytest.mark.parametrize("event_type,kind",
                         [("conceal_candidate", None), ("shelf_interaction", "safety_concern")])
def test_safety_clips_always_go_to_humans(tmp_path: Path, event_type: str, kind: str | None):
    r, why = auto_label(store(tmp_path, audit_sample_rate=0.5), rec(3, 0.99, event_type, kind))
    assert why == "safety" and r["label"]["status"] == "pending_review"


def test_audit_sample_is_stable_sized_and_non_blocking(tmp_path: Path):
    ids = [f"evt{i}" for i in range(2000)]
    picked = [i for i in ids if audited(i, 0.05)]
    assert 60 < len(picked) < 140 and picked == [i for i in ids if audited(i, 0.05)]
    assert not any(audited(i, 0.0) for i in ids)
    cfg = store(tmp_path, audit_sample_rate=0.05)
    r, why = auto_label(cfg, {**rec(0, 0.95), "clip_id": picked[0]})
    assert why == "audit" and r["label"]["status"] == "accepted"  # still goes straight to training


@pytest.mark.parametrize("lab", [{"auto_accept_min_conf": 1.5}, {"audit_sample_rate": -0.1},
                                 {"human_review_types": ["conceal_candidate"]}])
def test_labeling_config_is_validated(tmp_path: Path, lab: dict):
    with pytest.raises(ValidationError):
        store(tmp_path, **lab)


def test_label_studio_round_trip_on_20_clips(tmp_path: Path):
    cfg = store(tmp_path, auto_accept_min_conf=0.8, audit_sample_rate=0.3)
    recs = [rec(i, 0.5 if i < 5 else 0.95) for i in range(18)] + [rec(18, 0.99, "conceal_candidate", None),
                                                                     rec(19, 0.9, kind="safety_concern")]
    for r in recs:
        labeled, why = auto_label(cfg, r)
        if why:
            enqueue(cfg.store_dir, labeled, why)
        append_manifest(manifest_path(cfg.store_dir, r["t_event"]), labeled)
    manifests = lambda: read_manifest(cfg.store_dir.glob("manifests/*.jsonl"))  # noqa: E731
    queue = read_queue(cfg.store_dir)
    audits = {c for c, why in queue.items() if why == "audit"}
    assert {c for c, why in queue.items() if why != "audit"} == {f"clip{i:02d}" for i in (*range(5), 18, 19)}
    assert audits and len(queue) < 20  # most clips never reach a human

    tasks = export_tasks(cfg.store_dir, manifests())
    assert {t["data"]["clip_id"] for t in tasks} == set(queue)
    pred = tasks[0]["predictions"][0]["result"]
    assert {p["from_name"] for p in pred} == {"action", "sku"}
    assert tasks[0]["data"]["sku_options"] == [{"value": "sku-cola-12oz"}]
    picks = [{"from_name": name, "to_name": "video", "type": "choices", "value": {"choices": [v]}}
             for name, v in (("action", "putback"), ("sku", "sku-cola-12oz"))]
    export = [{**t, "annotations": [{"completed_by": 7, "was_cancelled": False, "result": picks}]}
              for t in tasks]
    for r in merge(manifests(), human_labels(export)):
        append_manifest(manifest_path(cfg.store_dir, r["t_event"]), r)

    final = {r["clip_id"]: r["label"] for r in manifests()}
    assert len(final) == 20 and all(lab["status"] == "accepted" for lab in final.values())
    for clip_id, lab in final.items():
        expected = ("audit" if clip_id in audits else "human") if clip_id in queue else "auto"
        assert lab["source"] == expected
        assert (lab["action"], lab["labeler"]) == (("putback", "ls:7") if clip_id in queue
                                                   else ("pickup", "auto:event-v1"))
    assert export_tasks(cfg.store_dir, manifests()) == []  # labeled clips are not exported again


def test_cli_label_export_and_import(tmp_path: Path, capsys: pytest.CaptureFixture):
    cfg = store(tmp_path)
    conf = tmp_path / "store.yaml"
    conf.write_text(json.dumps(cfg.model_dump(mode="json")))
    labeled, why = auto_label(cfg, rec(1, 0.2))
    enqueue(cfg.store_dir, labeled, why)  # type: ignore[arg-type]
    append_manifest(manifest_path(cfg.store_dir, T0), labeled)
    out = tmp_path / "tasks.json"
    assert main(["label-export", str(conf), "--out", str(out)]) == 0
    tasks = json.loads(out.read_text())
    assert len(tasks) == 1 and "<Video" in out.with_suffix(".xml").read_text()
    tasks[0]["annotations"] = [{"completed_by": 1, "result": [
        {"from_name": "action", "type": "choices", "value": {"choices": ["none"]}}]}]
    (tmp_path / "export.json").write_text(json.dumps(tasks))
    assert main(["label-import", str(conf), str(tmp_path / "export.json")]) == 0
    (r,) = read_manifest(cfg.store_dir.glob("manifests/*.jsonl"))
    assert r["label"]["action"] == "none" and r["label"]["source"] == "human"
    assert "merged 1" in capsys.readouterr().out
