# Store Zero: deploy kit and runbook

How to install, run and extend the first in-store smart camera box (7-Eleven, Maryland). Everything
store-specific lives in one YAML file plus one env file, so store N is a config change, not a code change.

**Purpose, in order:** (1) collect training data for "which SKU did the shopper pick up": every
hand-in-shelf interaction becomes a clip plus a manifest line for labelers; (2) live analytics:
traffic, dwell and pickups per hour and per camera.

**Privacy hard rules, enforced in code:** no audio (recorder maps video only, `-an`; the config
schema rejects `audio: true`); no face recognition or biometric templates (schema rejects
`face_recognition: true`; nothing computes face embeddings); people are anonymous track IDs that reset
per camera; retention auto-deletes; exported clips are face-pixelated by default.

## 1. Architecture

```
 12 PoE cameras ──RTSP (H.265 4K15)──┬─> record     ffmpeg stream copy -> segments/<cam>/<cam>_<UTC>.ts   (no GPU)
                                      └─> live       NVDEC -> D-FINE (T03) -> tracker -> shelf gate
                                                     -> RTMPose (T04, batched across cameras) -> hand-in-polygon
                                                     -> events + clip jobs in db/events.sqlite, state/live.json
          clips      clip jobs -> cut from segments (no re-encode) -> optional face pixelation -> clips/ + manifests/
          retention  every 5 min: delete by age, evict oldest footage above the disk watermark
          upload     clips + manifests -> training bucket (resumable, verified, then local clip deleted)
          status     http://127.0.0.1:8780  (/  HTML, /api/status JSON, /metrics Prometheus gauges, /healthz 200/503, 503 on a clock > 1 s off)
```

One image, one config, six role processes (`python -m scs.site run <role> <config>`). They share nothing
but the disk: SQLite (WAL) is the system of record for events and clip jobs, and segment times come from
filenames, so any role can crash and restart without losing data. Only `live` touches the GPU.

| Module (`src/scs/site/`) | What it does |
|---|---|
| `config.py` | Store YAML schema, extends the frozen contracts (`SiteConfig`, `CameraInstall`, `Zone`) |
| `recorder.py` | Supervised ffmpeg per camera, clock-aligned MPEG-TS segments, stall watchdog |
| `live.py` | Ingest batches -> detect (throttled to `detect_fps`) -> track -> gate -> pose -> events |
| `interaction.py` | Hand point = wrist extended along the forearm; enter/exit hysteresis -> `pickup_candidate` events; zone dwell |
| `eventlog.py` | SQLite events + clip-job queue (idempotent inserts, retries) |
| `labeling.py` | Auto-label every clip, route uncertain/safety/audit clips to the review queue, Label Studio round trip |
| `clips.py` | Keyframe-exact stream-copy clip cuts and the labeling manifest |
| `blur.py` | Detection-only face pixelation (OpenCV YuNet, low confidence floor); fails closed on detector errors or dropped frames |
| `blur_track.py` | IoU/constant-velocity face tracker; measured against the plain hold on video and not shipped |
| `blur_video_eval.py` | Face-blur recall and false blur on AVA ActiveSpeaker clips under IR/low-light/motion; CI gate per variant |
| `blur_variants.py` | Store-condition degradations (IR, low light, motion, H.264, overhead, 4K) of the face eval photos |
| `blur_eval.py` | Face-blur recall, false blur and latency on a public labeled set (Open Images), gated in CI by `privacy.blur_min_recall` |
| `metrics.py` | The status snapshot as Prometheus gauges at `/metrics` (camera up/age/fps/drift, disk, clock offset, alerts, clips, upload); None is left out, never 0 |
| `retention.py` | Age policy + disk-pressure eviction (segments first, clips last, newest segment per camera never) |
| `onboard.py` | ONVIF WS-Discovery, RTSP port scan, stream health vs camera profile, zone preview images |
| `status.py` | Status page and health endpoint |
| `upload.py` | Resumable, checksum-verified upload of clips + manifests (never segments) to S3-compatible or a directory |
| `camconfig.py` | Read cameras' resolution/fps/bitrate/GOP/NTP over ONVIF, push only the differences, verify by re-reading; drift shown in `/api/status` |
| `clock.py` | chrony NTP offset and per-camera ONVIF clock drift for `status`; unhealthy above 1 s |
| `budget.py` | GPU / NVDEC / VRAM / disk estimate for a store config on a given GPU |
| `standby.py` | Warm-spare role (`ha.mode: standby`): polls the primary's /healthz, records for every camera only after it is confirmed down, hands back when it is healthy (lease + epoch fencing, `state/failover.jsonl`); `scs.site.backfill` merges the footage afterwards (automatically on handback with `ha.backfill_to`) |
| `fleet.py` | Central monitor over the VPN: alerts on a camera or store down > 1 min, disk > 85 % (`configs/fleet.example.yaml`) |
| `cli.py` | `validate, discover, health, preview, budget, sweep, label-export, label-import, camera-config, fetch-models, fleet, run <role>` |

### Data layout (`/srv/scs/<store-id>/`)

```
segments/cam01/cam01_20261213T150000Z.ts   continuous footage, 60 s each, UTC start in the name (72 h)
clips/20261213/cam01_<event_id>.mp4        one per pickup candidate, pre/post roll 4 s (30 d)
manifests/2026-12-13.jsonl                 one line per clip, schema scs.site.manifest/2 (30 d)
review/queue.jsonl                         clips a human must label: uncertain, safety, audit sample
db/events.sqlite                           events + clip jobs (90 d)
state/live.json                            live snapshot every 5 s (status page reads it)
```

A manifest line is self-contained: store, camera, role, zone id/type, aisle, planogram, `sku_candidates` (the
SKUs the store's `planograms:` map lists for that planogram id; empty until the sheet is loaded), anonymous track id,
hands, confidence, event time, clip path, clip start/end, event offset into the clip, `face_blurred`, and
`label: {action, sku, labeler, source, confidence, status}`. Readers dedupe by `clip_id` (the last line wins).

**Labeling is automatic by default** (`labeling.py`). The model labels every clip (`source: auto`), and labels at
or above `labeling.auto_accept_min_conf` (default 0.8) go straight into training data (`status: accepted`).
Humans see only clips in `review/queue.jsonl`: *uncertain* (below the threshold) and *safety* (event type or
kind in `labeling.human_review_types`, always reviewed, default and minimum `conceal_candidate`, `safety_concern`)
wait as `pending_review`; an *audit* sample (`labeling.audit_sample_rate`, default 2 %, stable per clip) of
accepted clips is queued too but never held back. `label-export CONFIG --out tasks.json` writes only queued, still
auto-labeled clips as Label Studio tasks prefilled with the model's label (plus `tasks.xml`, the labeling config);
`label-import CONFIG export.json` appends the human labels (`source: human`, or `audit` for spot checks).

## 2. GPU budget (12 x 4K15 H.265 cameras, 11 with pose)

`python -m scs.site budget configs/stores/store-zero.yaml --gpu rtx4070`

| | RTX 4090 | RTX 4070 |
|---|---|---|
| NVDEC (1 engine on both) | 43.9 % | 43.9 % |
| Detect, D-FINE-S @ 10 fps/camera | 11.6 % | 23.4 % |
| Pose, RTMPose-m, 3 people/camera | 16.5 % | 33.3 % |
| Compute total | 28.2 % | 56.7 % |
| VRAM | 5.4 GB | 5.4 GB (of 12) |
| Verdict (ok < 60 %, tight < 85 %) | ok | ok, near the line |

Recording is stream copy: 73.7 Mbps, 2.39 TB for 72 h. Fit a 4 TB data disk at `/srv/scs`.

Method: measured T03/T04 throughput on the RTX 5090 dev box (D-FINE-S 5.45 ms per batch of 10; RTMPose-m
8.45 ms per paced batch of 30) scaled by min(memory bandwidth, FP16 tensor) ratio, and NVIDIA's published NVDEC
rates per engine. **These are estimates until ticket 4 measures them on the real box.** Keep cameras on
H.265: H.264 at the same settings puts the single Ada NVDEC near 80 %. On a 4070, if the measured compute
is over 60 %, drop `detect_fps` to 8 first.

## 3. Install runbook (Store Zero)

Prereqs: Ubuntu 22.04/24.04 box with the GPU, a 4 TB disk mounted at `/srv/scs`, cameras on their own VLAN
(10.20.0.0/24 in the example), each camera set to H.265, 3840x2160, 15 fps, 1 s keyframe interval (GOP 15),
audio off, and a dedicated low-privilege RTSP user.

1. **Clone and install** (as root, from the checkout):
   `sudo deploy/store/install.sh store-zero`
   First run installs the NVIDIA driver and asks for a reboot; rerun it. It creates `/etc/scs/store.env`
   (root, 0600) from `deploy/store/store.env.example` and stops until every `CHANGE_ME` is replaced.
2. **Fill in camera URLs** in `/etc/scs/store.env`, then rerun step 1. It installs Docker + NVIDIA Container
   Toolkit, builds the image, runs `validate`, and starts all six roles. No Docker? add `--systemd`.
3. **Find and check cameras** (inside the image: `docker compose -f deploy/store/compose.yaml run --rm live <cmd>`,
   or with `python -m scs.site` from a venv):
   - `discover --cidr 10.20.0.0/24` lists ONVIF cameras and open RTSP ports.
   - `camera-config configs/stores/store-zero.yaml` compares every camera with the YAML (profile main stream,
     `camera_settings.keyframe_s`, `camera_settings.ntp_server`) over ONVIF; add `--apply` to push only the
     differences and verify by re-reading (idempotent). Cameras need ONVIF on, and `onvif_host` may carry the port
     (`10.20.0.101:8000` on Reolinks); the login is the user:password of the camera's RTSP URL.
   - `health configs/stores/store-zero.yaml --seconds 10` checks codec, resolution, fps, keyframe interval and time to
     first frame against each camera profile; credentials are redacted in all output.
4. **Draw zones.** The polygons in `store-zero.yaml` are placeholders. Run
   `preview configs/stores/store-zero.yaml --out /srv/scs/preview`, open the PNGs, and edit each camera's polygons
   (normalized 0..1, main-stream coordinates) until shelf polygons cover the shelf face where hands go in.
   Rerun `preview` to confirm, then restart: `docker compose -f deploy/store/compose.yaml restart live`.
5. **Build TensorRT engines** on this box (engines are tied to GPU and TensorRT version), into
   `/srv/scs/models`, inside the image:
   - D-FINE: `python -m scs.perception.detect_export dfine`, then copy `models/dfine-s/dfine_bf16_b16.engine` to
     `/srv/scs/models/dfine-s/` (recipe and hashes in `models/MANIFEST.yaml`, `docs/reports/T03-detect-track.md`).
   - RTMPose-m: `scripts/build_rtmpose_engine.sh` (trtexec FP16 from the sha256-pinned ONNX it downloads) writes
     `/srv/scs/models/rtmpose/rtmpose-m_body7_b32_fp16.engine`; `scripts/orin_selfcheck.sh` runs it, then times the pose path.
6. **Verify:** `ssh -L 8780:127.0.0.1:8780 <box>`, open http://127.0.0.1:8780. Every camera should show a fresh
   segment and decode fps near 15; walk an aisle and reach into a shelf: a pickup candidate appears within
   seconds, its clip 60–70 s later (waits for the segment to close). `curl -f 127.0.0.1:8780/healthz` is the
   probe the fleet monitor scrapes (`python -m scs.site fleet configs/fleet.example.yaml`, over Tailscale).

Operations: `docker compose -f deploy/store/compose.yaml logs -f live` (or `journalctl -u scs-site@live`);
manual retention pass: `sweep configs/stores/store-zero.yaml`. Retention and watermarks are in the YAML.

## 4. Adding store N

1. `cp configs/stores/store-zero.yaml configs/stores/<store-id>.yaml`; set `site_id` (lowercase, dashes), timezone,
   `gpu`, and one entry per camera: `camera_id`, `profile_id`, `rtsp_main_env` (unique env var name), role,
   `pose` (false for cameras that only count traffic) and zones with `aisle`/`planogram` on shelf zones.
2. New camera model? Add `configs/camera_profiles/<id>.yaml` (resolution, fps, codec, FOV).
3. `python -m scs.site validate configs/stores/<store-id>.yaml` and `budget ... --gpu <gpu>`; fix anything flagged.
4. Commit the YAML; on the box run `sudo deploy/store/install.sh <store-id>` and follow section 3.

No code changes. If a store needs one, the change belongs in the config schema so every store gets it.

## 5. Tests

`uv sync --frozen --extra dev --extra perception --extra upload` (exact versions from `uv.lock`) plus ffmpeg, then
`uv run pytest -m "not gpu and not data and not slow"` (what CI runs). After changing dependencies, run `uv lock`
and commit `uv.lock`.
`tests/site/` covers config rules, the interaction state machine, the live service end to end with fake
detector/pose through the real tracker and gate, the event log, real ffmpeg recording (audio input -> video-only
segments), keyframe-exact clip cuts and manifest, blur, retention and eviction, discovery parsing and stream
health on a real stream, the status endpoints, the budget, the CLI, and deploy file consistency.
`tests/site/test_site_gpu.py` runs the store's detector engine on the box and skips cleanly elsewhere.
`scripts/soak_store.py` soaks the real roles on real protocols: mediamtx RTSP cameras, a MinIO bucket behind a
throttled uplink, the fleet monitor, and faults (uplink black-holed mid-upload, RTSP restart, disk past the
eviction line). Every uploaded clip is pulled back and every labeled face re-scored. `--smoke` (720p, ~3 min)
runs in CI. Results are in `docs/reports/store-zero-soak.md`.
`scripts/bench_clip_export.py` times clip export per 4K clip and prints cameras per box for the auto-selected video path (NVDEC/NVENC,
VAAPI, QSV or CPU; `privacy.blur_video_path`) next to the CPU path: run it on the GPU box.
Face detection picks OpenCV CUDA, then ONNX Runtime CUDA (`pip install onnxruntime-gpu onnx`), else CPU
(`privacy.blur_detector`; shown as `detector` in /api/status); the bench also checks the GPU boxes match the CPU's.

## 6. Agent handoff: tickets

Each ticket is independent, sized for one agent, with the done-check stated.

1. **Land T04 pose in main.** The live role loads `scs.perception.pose_rtmpose:RTMPoseTRT` from PR #18
   (`agent/T04-pose`), not yet in main, and uses its cross-camera `estimate_many` when present (per-camera
   calls otherwise). Without #18 `run live` fails at startup (recording, clips, retention, status still work). Done: #18 merged, this branch
   rebased, `live` starts with `pose_backend` from the config.
2. **Draw real zones at Store Zero.** Use `preview` stills; one shelf polygon per shelf face, with aisle and
   planogram ids matching the store's planogram sheet. Done: preview PNGs reviewed, YAML committed.
3. **Interaction thresholds on real footage.** Record 1 h of shoppers, label 50 true reaches, tune
   `hand_extend`, `enter_frames`, `exit_frames`, `wrist_min_conf` for recall >= 0.9 on pickups.
   Done: numbers + clip list in a report under `docs/reports/`.
4. **Measure the GPU budget on the store box.** Run `scs.ingest.bench` (12 streams, NVDEC) and the live role
   under load; record NVDEC %, GPU util, VRAM, end-to-end latency. Replace the estimates in section 2 and the
   constants in `budget.py`. Done: measured table committed; 4070 decision made.
5. **Face blur recall.** Done on public photos: YuNet at confidence 0.2 hides **0.975** of faces >= 32 px (Haar was
   0.609); CI gates at `privacy.blur_min_recall` 0.97 and, per store condition (IR, low light, motion, H.264,
   overhead, 4K), at `privacy.blur_min_recall_by_variant` (0.95-0.99); dark and IR frames use a lower detector
   floor; boxes are held for `privacy.blur_hold_frames` frames (video gates `blur_min_video_recall_by_variant`, 0.96-0.98 on AVA clips); detector errors or dropped frames fail closed. Table and gaps in `docs/reports/store-zero-face-blur.md`. Still open: label 200 frames exported from the store's own
   cameras (overhead, 4K, IR night), add them to the eval and gate on that recall, and time `blur_eval score` on
   the store CPU.
6. **Auto-labeling with human review by exception.** The model labels every clip and confident labels go
   straight into training data. Only uncertain clips (below `labeling.auto_accept_min_conf`), safety clips
   (`labeling.human_review_types`, always, at any confidence) and a non-blocking audit sample
   (`labeling.audit_sample_rate`) go to the review queue; only the queue is exported to Label Studio, and human
   labels merge back over the auto labels with `source` auto/human/audit. Done: `labeling.py`, `label-export` /
   `label-import`; tests cover threshold routing, safety always to humans, audit sampling, round trip on 20 clips.
7. **Planogram -> SKU candidates.** Map `planogram` ids to the store's SKU list so each manifest line carries
   the candidate SKUs for its shelf. Done: field present, schema bumped to `scs.site.manifest/2`.
8. **Upload to central storage.** Push clips + manifests (never raw segments) to the training bucket with
   resumable uploads, delete locally only after a verified upload. Done: survives a network cut mid-upload.
9. **Fleet monitoring.** Scrape `/healthz` and `/api/status` from every store over a VPN (e.g. Tailscale); alert
   on a camera down > 1 min or disk > 85 %. Done: alert fires on an unplugged camera.
10. **Pin PyAV.** `tests/ingest/test_ingest_probe.py` fails with av 18 ("Container is not open"); pin a working
    range in the `perception` extra or fix `scripts/rtsp_probe.py`. Done: test passes with the pinned version.
11. **Camera config push.** Set codec/resolution/fps/GOP/audio-off on each camera via ONVIF instead of by hand.
    Done: `health` passes on a factory-reset camera after one command.
12. **Clock checks.** Add NTP offset (chrony) and per-camera clock drift to `status`; clips depend on box time.
    Done: status shows offset, turns unhealthy above 1 s.
