"""Store config: the Store Zero example validates, privacy hard rules can't be switched on, secrets stay
out."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from site_helpers import STORE_ZERO, store_dict

from scs.contracts import SiteConfig, Zone
from scs.site.config import StoreConfig, check


def test_store_zero_example_is_valid_and_complete():
    cfg = StoreConfig.load(STORE_ZERO)
    assert cfg.site_id == "store-zero" and len(cfg.cameras) == 12
    assert {c.role for c in cfg.cameras} == {"overhead", "shelf", "entrance", "checkout"}
    shelves = [z for c in cfg.cameras for z in c.zones if z.type == "shelf"]
    aisles = {z.aisle for z in shelves if z.aisle and z.aisle.isdigit()}
    assert aisles == {str(i) for i in range(1, 9)}
    assert all(cfg.profile(c).main_stream.width == 3840 for c in cfg.cameras)
    assert isinstance(cfg, SiteConfig) and isinstance(cfg.cameras[0].zones[0], Zone)  # still the contracts
    assert not cfg.privacy.audio and not cfg.privacy.face_recognition


def test_store_zero_holds_no_secrets():
    text = STORE_ZERO.read_text().lower()
    assert "rtsp://" not in text and "password" not in text


@pytest.mark.parametrize("over", [{"privacy": {"audio": True}}, {"privacy": {"face_recognition": True}},
                                  {"retention": {"disk_low_pct": 90, "disk_high_pct": 80}},
                                  {"site_id": "Store Zero"}])
def test_rejects_forbidden_or_inconsistent_settings(tmp_path: Path, over: dict):
    with pytest.raises(ValidationError):
        StoreConfig.model_validate(store_dict(tmp_path, **over))


def test_rejects_bad_cameras(tmp_path: Path):
    d = store_dict(tmp_path)
    d["cameras"][1]["rtsp_main_env"] = d["cameras"][0]["rtsp_main_env"]
    with pytest.raises(ValidationError, match="rtsp_main_env"):
        StoreConfig.model_validate(d)
    d = store_dict(tmp_path)
    d["cameras"][0]["zones"].append(d["cameras"][0]["zones"][0])
    with pytest.raises(ValidationError, match="unique"):
        StoreConfig.model_validate(d)
    d = store_dict(tmp_path)
    d["cameras"][0]["analytics"] = False
    with pytest.raises(ValidationError, match="pose needs analytics"):
        StoreConfig.model_validate(d)


def test_check_reports_missing_secrets_profiles_and_zones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    d = store_dict(tmp_path)
    d["cameras"][1].update(profile_id="nope", pose=True)
    cfg = StoreConfig.model_validate(d)
    monkeypatch.setenv("SZT_CAM01", "rtsp://cam")
    monkeypatch.delenv("SZT_CAM02", raising=False)
    issues = check(cfg)
    assert any("SZT_CAM02 is not set" in i for i in issues)
    assert any("no camera profile 'nope'" in i for i in issues)
    assert any("cam02: pose is on but no" in i for i in issues)
    assert not any(i.startswith("cam01") for i in issues)


def test_check_flags_planogram_ids_missing_from_the_sku_sheet(tmp_path: Path):
    d = store_dict(tmp_path, planograms={"A9-R": ["sku-x"]})
    assert any("planogram 'A1-L' has no SKU list" in i for i in check(StoreConfig.model_validate(d)))
    unloaded = StoreConfig.model_validate(store_dict(tmp_path, planograms={}))
    assert not any("SKU list" in i for i in check(unloaded))  # no sheet yet: nothing to cross-check


def test_the_standby_config_extends_the_store_config_and_adds_no_secrets():
    path = STORE_ZERO.with_name("store-zero-standby.yaml")
    base, standby = StoreConfig.load(STORE_ZERO), StoreConfig.load(path)
    assert standby.cameras == base.cameras and standby.privacy == base.privacy  # same cameras, same privacy
    assert base.ha.mode == "primary" and standby.ha.mode == "standby" and standby.ha.peer_url
    assert "rtsp://" not in path.read_text()


def test_extends_puts_the_keys_on_top_of_the_base(tmp_path):
    (tmp_path / "base.yaml").write_text(STORE_ZERO.read_text())
    (tmp_path / "top.yaml").write_text("extends: base.yaml\ndashboard: {port: 9001}\n")
    assert StoreConfig.load(tmp_path / "top.yaml").dashboard.port == 9001

