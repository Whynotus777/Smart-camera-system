"""Fixture for the store kit tests: a validated two-camera store rooted in tmp_path."""

from __future__ import annotations

from pathlib import Path

import pytest
from site_helpers import store_dict

from scs.site.config import StoreConfig


@pytest.fixture
def cfg(tmp_path: Path) -> StoreConfig:
    return StoreConfig.model_validate(store_dict(tmp_path))
