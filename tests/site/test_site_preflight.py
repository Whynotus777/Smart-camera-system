"""Tests the offline store preflight: privacy refusals, queue cap warning, duplicate site ids, bad config."""

import json

import yaml
from site_helpers import store_dict

from scs.site import preflight as pf


def cfg_file(tmp_path, name="a", **over):
    d = store_dict(tmp_path / "data", **over)
    d["privacy"] = {"blur_faces_on_export": True}
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def by_name(store):
    return {c["check"]: c for c in store["checks"]}


def test_privacy_fails_when_blur_on_export_is_off(tmp_path):
    p = cfg_file(tmp_path)
    d = yaml.safe_load(p.read_text())
    d["privacy"] = {"blur_faces_on_export": False}
    p.write_text(yaml.safe_dump(d))
    c = by_name(pf.store(p))["privacy"]
    assert c["result"] == "fail" and "blur_faces_on_export" in c["detail"]


def test_a_queue_at_its_cap_is_a_warning_not_a_pass(tmp_path):
    p = cfg_file(tmp_path)
    q = tmp_path / "data" / "store-test" / "labelling" / "never_cleared" / "cam01"
    q.mkdir(parents=True)
    (q / "queue.jsonl").write_text(
        "".join(json.dumps({"event_id": str(i)}) + "\n" for i in range(pf.QUEUE_CAP))
    )
    c = by_name(pf.store(p))["labelling_queue"]
    assert c["result"] == "warn" and "cap" in c["detail"] and c["queued"] == pf.QUEUE_CAP


def test_two_stores_with_one_site_id_fail_the_run(tmp_path):
    a, b = cfg_file(tmp_path, "a"), cfg_file(tmp_path, "b")
    rep = pf.preflight([a, b])
    assert rep["schema"] == pf.SCHEMA and rep["duplicate_site_ids"] == ["store-test"] and not rep["passed"]


def test_an_unreadable_config_is_a_failed_store_not_a_crash(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("site_id: [")
    rep = pf.preflight([bad])
    assert rep["stores"][0]["result"] == "fail" and not rep["passed"]
