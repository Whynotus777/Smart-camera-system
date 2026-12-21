"""Build a restore.sh config bundle for CI: Store Zero cut to two record-only cameras that point at a local
RTSP stub, so the whole restore path runs on a runner with no GPU and no secrets."""
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
RTSP = "rtsp://127.0.0.1:8554/"  # the stub cameras (mediamtx + ffmpeg) published by ci_restore.sh


def main(out: Path) -> None:
    raw = yaml.safe_load((REPO / "configs/stores/store-zero.yaml").read_text())
    cams = raw["cameras"][:2]
    for c in cams:
        c.update(onvif_host=None, analytics=False, pose=False, record=True)
    raw.update(site_id="ci-store", cameras=cams, upload={"backend": "off"})
    raw["recording"]["segment_s"] = 10
    out.mkdir(parents=True, exist_ok=True)
    (out / "store.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    env = ["SCS_STORE=ci-store"] + [f"{c['rtsp_main_env']}={RTSP}{c['camera_id']}" for c in cams]
    (out / "store.env").write_text("\n".join(env) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
