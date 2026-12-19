"""The audit's decoder choice: NVDEC when present, else the CPU."""

from __future__ import annotations

from pathlib import Path

import pytest
from site_helpers import need_ffmpeg

from scs.site import audit
from scs.site.audit import audit_clip, hw_decode_path
from scs.site.hwvideo import CPU, VideoPath

CLIP = Path(__file__).parent.parent / "data" / "people" / "figure2.jpg"


def clip(tmp_path: Path) -> Path:
    import subprocess

    out = tmp_path / "c.mp4"
    subprocess.run([need_ffmpeg(), "-v", "error", "-y", "-loop", "1", "-framerate", "10", "-i", str(CLIP),  # noqa: S603
                    "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def test_without_nvdec_the_audit_decodes_on_the_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "hw_decode_path", lambda: None)
    a = audit_clip(clip(tmp_path), (), 1, 2.0)  # conf 2: never stops early, decodes every frame
    assert a.frames >= 8


def test_a_failing_nvdec_falls_back_to_the_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = VideoPath("nvidia", ("-hwaccel", "cuda", "-hwaccel_device", "99"))
    monkeypatch.setattr(audit, "hw_decode_path", lambda: broken)
    assert audit_clip(clip(tmp_path), (), 1, 2.0).frames >= 8


@pytest.mark.skipif(hw_decode_path() is None, reason="no NVDEC on this box")
def test_nvdec_decodes_the_same_frames_as_the_cpu(tmp_path: Path) -> None:
    c = clip(tmp_path)
    assert audit_clip(c, (), 1, 2.0).frames == audit_clip(c, (), 1, 2.0, video=CPU).frames

