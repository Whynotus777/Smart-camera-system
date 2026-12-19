"""Tests that models/MANIFEST.yaml parses, that every pinned download and built engine has a sha256, and that
the pins in code for the downloaded models are the ones the manifest records.
"""

import re
from pathlib import Path

import pytest
import yaml

from scs.perception import pose_rtmpose
from scs.site import blur, blur_people

MANIFEST = Path(__file__).resolve().parents[2] / "models" / "MANIFEST.yaml"
SHA = re.compile(r"[0-9a-f]{64}")
models = yaml.safe_load(MANIFEST.read_text())


def shas(node, path=""):
    """Every (path, value) whose key names a sha256, at any depth."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else []
    for k, v in items:
        if isinstance(v, (dict, list)):
            yield from shas(v, f"{path}/{k}")
        elif "sha256" in str(k):
            yield f"{path}/{k}", v


def test_every_model_has_a_task_license_use_and_source():
    assert models and all({"task", "license", "use", "source"} <= set(m) for m in models.values())


def test_every_sha256_is_a_full_hash():
    found = dict(shas(models))
    assert len(found) >= 13 and {p for p, v in found.items() if not SHA.fullmatch(str(v))} == set()


def test_every_downloaded_model_pins_its_bytes_and_every_engine_its_onnx_and_engine():
    for name, m in models.items():
        if isinstance(m["source"], dict) and "url" in m["source"]:
            assert SHA.fullmatch(m["source"].get("sha256", "")), f"{name} downloads a URL with no sha256"
        for e in m.get("engines", []) if isinstance(m.get("engines"), list) else []:
            assert SHA.fullmatch(e.get("onnx_sha256", "")) and SHA.fullmatch(e.get("engine_sha256", "")), name


@pytest.mark.parametrize(
    ("name", "url", "sha256"),
    [
        ("yunet-face", blur.MODEL_URL, blur.MODEL_SHA256),
        ("dfine-s-person", blur_people.PERSON_URL, blur_people.PERSON_SHA256),
        ("rtmpose-m-body7", pose_rtmpose.ZIP_URL, pose_rtmpose.ZIP_SHA256),
    ],
)
def test_the_pin_in_code_is_the_pin_in_the_manifest(name, url, sha256):
    assert models[name]["source"]["url"] == url and models[name]["source"]["sha256"] == sha256


def test_the_rtmpose_member_pin_matches_code():
    s = models["rtmpose-m-body7"]["source"]
    assert (s["member"], s["member_sha256"]) == (pose_rtmpose.ONNX_MEMBER, pose_rtmpose.ONNX_SHA256)
