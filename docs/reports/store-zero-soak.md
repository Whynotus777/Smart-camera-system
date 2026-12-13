# Store Zero soak: real RTSP, real S3, real roles

`scripts/soak_store.py` (commit 62b9f94 and later). 8-core CPU box, no GPU. Cameras are mediamtx RTSP streams of the AVA face clips
letterboxed into 3840x2160 H.265 at 15 fps, 6 Mbps, with the source frame number drawn as a bit strip. The store runs the real
record, clips, upload, status and retention roles and the fleet monitor against a local MinIO (3 MB/s uplink relay). Events are
scripted into the event log (no GPU for the live role), one per camera every 30 s. Every uploaded clip is pulled back, each
frame's number read from the strip and each labeled face of at least 32 px compared with the original pixels.

## Sustained phases (4K, 240 s each, 15 fps cameras)

| Cameras | fps per camera (mean / worst segment) | record CPU per camera | clips role CPU | clips due / in bucket | latency event end to bucket p50 / p95 | faces pixelated |
|---|---|---|---|---|---|---|
| 1 | 15.0 / 15.0 | 0.004 cores | 0.64 cores | 5 / 2 | 148 / 158 s | 98.3% (461 faces) |
| 2 | 15.0 / 15.0 | 0.005 cores | 0.73 cores | 11 / 2 | 173 / 196 s | 98.0% (395) |
| 4 | 15.0 / 15.0 | 0.005 cores | 0.76 cores | 22 / 2 | 150 / 181 s | 100% (292) |

Ingest is not the limit (stream copy, 0.005 cores per camera). The **clips role is**: it blurs 4K on CPU in one worker, so with
more cameras clips queue up (22 due, 2 uploaded in 4 minutes at 4 cameras). Latency is only for clips that arrived, so it understates
the backlog. With a GPU encoder (`SCS_ENCODER=h264_nvenc`) and detector this changes; not measured here.
An earlier 360 s run (1/2/4 cameras) of the same code showed 1.7 / 2.1 / 2.5 clips-role cores and 9 / 7 / 9 clips uploaded, but its cameras 2-4
ran at 18-27 fps because of a publisher bug (`-ss` seek broke `-re` pacing), so its fps columns are void. Total sustained time at 4K: 12 min
(this table) + 6 min (void-fps run) + 12 min and 15 min fault runs = about 45 min; 1/2/4 camera numbers above are 12 min.

## Faults (2 cameras, 720 s run)

| Fault | Detected in /api/status and fleet | Recovery | Result |
|---|---|---|---|
| Uplink black-holed 90 s with 1 part of a multipart upload already stored | alert after 53.8 s ("upload role silent for 82 s") | object complete 5.4 s after restore; alert cleared 12.0 s after restore | same UploadId resumed (no orphan upload, ETag `-2` multipart), verified by ETag |
| RTSP server killed 45 s (camera reboot) | camera down alert after 30.0 s | cameras recording again, alert cleared 23.7 s after server up | recorder watchdog reconnected; gap of about 45 s in footage |
| Disk pushed 0.5% past eviction line (4 GB ballast) 60 s | disk alert after 1.7 s | 17 evictions; alert cleared 0.1 s after ballast removed | retention evicted oldest footage |

A 900 s run before the final code also passed the RTSP and disk faults (30.9 s / 24.6 s, 1.6 s / 21 evictions); its network fault never
triggered because the harness looked for multipart uploads by prefix (MinIO lists by exact key), fixed afterwards.
The upload alert reads "silent", not "failing": during a black hole the upload call blocks inside boto3's 60 s timeouts, so the pass
does not finish. Both alert on the same condition, but the text is less specific than it should be.

## Blur gate on uploaded clips (all runs, re-scored from the bucket)

- Objects in the bucket that no uploaded manifest vouches for as blurred: **0** (every run, including the fault run).
- No clip was ever at its final path before blurring finished (fixed in this work, see below).
- Fault run, 18 clips, 3352 labeled faces of at least 32 px: **98.7%** had visible pixelation, **94.4%** were fully hidden (detail correlation
  with the original under 0.75). The soak's pass rule is 98.7% against the 0.97 clean-video floor in store-zero.yaml.
- **Not "zero unblurred faces":** 1.3% of labeled faces were not pixelated at all. They are the detector's misses on the same source
  frames every run (e.g. clip frames 111-112 and 126-127 of the AVA set), the same ones the 0.97 video recall gate allows.
  These clips still left the box with `face_blurred: true` because the blur ran; the gate bounds detector recall, it does not prove each face.

## Bugs found by the soak and fixed

1. A clip being blurred was written at its final `.mp4` path, where the uploader could take the unblurred cut. Blur now writes from a
   dot-file and upload only sends clips a manifest line vouches for (`face_blurred`); fail closed.
2. `-avoid_negative_ts` with input seek kept the packets before the seek: a 10 s clip came out 50 s long. Removed, with a test.
3. Status had no upload or disk signal. `/api/status` now has `alerts`, fleet pages on a failing upload.

## Not done

- Live GPU role (events are scripted); CI smoke job is added but has not run in CI (the local smoke ran on earlier code).
- "Spool full": the disk fault pushes usage over the eviction line with a ballast file. It did not fill the disk, and did not test
  eviction of clips that are not yet uploaded while the uplink is down.
- Latency under backlog and 4-camera clip throughput at real capacity (needs the GPU box).
- Tool licenses are in docs/DATA.md.

## Follow-up: clips-role throughput and eviction of evidence

Profile of one 9.6 s 4K clip (144 frames, 4K H.265 in, face-dense AVA content), box load average 17-20 from other jobs, so absolute
times are inflated: decode 7.3 s, detect at work side 1280 15.5 s (640: 5.6 s), x264 veryfast encode 8.2 s (ultrafast 4.0 s), and
**pixelation 6 of 10 s in a 40-frame cProfile**: a face seen every frame was pixelated hold_frames + 1 = 7 times over (each held box
kept alongside the fresh one covering it). Fixes: a held box whose padded region a fresh box already covers is dropped (same area
hidden, recall gates unchanged since scoring unions the boxes), and the clips role now exports `privacy.blur_workers` (3) clips at once
(DB and manifest writes stay on one thread). Detection resolution and the recall gates were not touched.

| | before | after |
|---|---|---|
| blur_video, one 4K clip, wall | 69.5 s | 43.0 s |
| 1 camera, 240 s: due / uploaded, p50 latency | 5 / 2, 148 s | 5 / 3, 124 s |
| 2 cameras: due / uploaded, p50 latency | 11 / 2, 173 s | 11 / 4, 152 s |
| 4 cameras: due / uploaded, p50 latency | 22 / 2, 150 s | 22 / 11, 143 s |
| clips-role CPU at 4 cameras | 0.76 cores | 2.8 cores |
| faces pixelated on uploaded clips (1 / 2 / 4 cams) | 98.3 / 98.0 / 100% | 98.7 / 98.1 / 98.8% |
| uploaded objects without a vouching manifest line | 0 | 0 |

The 4-camera backlog still grows (11 of 22 due clips uploaded in 4 min) on this shared, heavily loaded box; it is 5x better, not solved.
The next hotspot is YuNet at 1280 on 4K (about 0.1 s per frame): detection needs about 19 frames/s for 4 cameras at one clip per camera
per 30 s, which the 4K detector reaches only with free cores or a GPU. The events here are denser than a store's.

Eviction under disk pressure no longer drops evidence silently: footage that a pending clip still needs is evicted after all other
footage, and clips not yet uploaded (and that footage) are written to `state/evicted.jsonl` before deletion; `/api/status` raises an
`evicted` alert for 24 h and the fleet monitor pages on it. Covered by unit tests with a real sweep; not repeated on the soak rig
(a black-holed uplink plus a ballast file) for lack of time. Evicting unuploaded clips is still the last resort, not forbidden:
the alternative is a full disk that stops recording.

## Follow-up 2: detection cost, pipeline overlap, eviction on the rig

On a quiet box YuNet at work side 1280 on a 4K frame is **18-21 ms** (8 threads; 55 ms on one thread), not the 0.1 s measured while other
jobs held the load average at 17-20. Detection is a minority of a clip's time; the clips role was starved by contention and serialized:
the Python loop read, blurred and wrote each frame in turn, so ffmpeg's decode and encode stalled on the pipes.

Candidates measured, 4K canvases tiled from the photo recall set (faces at native size, 318 faces of at least 32 px):

| Detector work side | recall at 4K | ms/frame | kept? |
|---|---|---|---|
| 1280 (shipped) | 0.965 | 32 | yes |
| 960 | 0.947 | 12 | no, -1.8 points |
| 640 | 0.921 | 8 | no, -4.4 points |

Lower-resolution detection (full frame or as a first pass) loses recall that a refine step on candidate tiles cannot get back, and the
gate's clean floor leaves only 0.5 points of margin. Motion gating would save at most the 20 ms of a ~90 ms real-content frame at a recall
risk, so it was not built. Thread counts 2, 3 and 8 per worker gave the same clip throughput (9.3-9.6 s/clip). The encoder preset
(veryfast, superfast, ultrafast: 22.4-23.7 s) is not the bottleneck either; presets only change size (2.9 / 6.3 / 8.2 MB).

Kept: a read-ahead thread and a write thread around the blur loop (decode, detect/pixelate and encode now overlap), output byte-identical;
4 blur workers.

| | start of this round | after |
|---|---|---|
| One 4K clip, quiet box | 22.3 s | 16.5 s |
| Three clips at once | not measured | 9.5 s per clip (4 workers: 8.6 s) |
| 4 cameras, 240 s: due / uploaded, p50 latency | 22 / 11, 143 s | 22 / 13, 129 s |
| Clips-role CPU at 4 cameras | 2.8 cores | 3.4 cores |
| Faces pixelated on uploaded clips (4 cams) | 98.8% | 98.9% |

Four cameras at one clip per camera per 30 s need 7.5 s per clip; the box now manages 8.6-9.5 s on this dense content (and was shared with
other jobs, load average 7), so the backlog still grows, by about 9 of 22 over the 4 minutes. Not solved; the remaining cost is
decode + 4K pixel copies + encode (the passthrough floor is 8 s of CPU per clip).

Recall gates, before and after (same code path, unchanged detector): photo clean 0.975 (0.97), ir 0.988 (0.98), low_light 0.922 (0.92), motion
0.969 (0.96), h264 0.975 (0.97), overhead 0.964 (0.96), wide_4k 0.956 (0.95); AVA video hold clean 0.978 (0.97), ir 0.984 (0.98),
low_light 0.967 (0.96), motion 0.986 (0.98). All PASS and identical before and after.

Eviction scenario on the rig (2 cameras, uplink black-holed, 2 clips waiting, ballast 0.5% past the eviction line): `evicted` alert in
/api/status after 1.4 s; the fleet monitor paged within 20 s ("disk pressure deleted 2 clips before upload and 3 footage segments that
clips still needed"); `state/evicted.jsonl` held 2 `clip_not_uploaded` and 3 `footage_for_pending_clip` lines; accounting of all 6 manifest
clips against bucket, disk and ledger: 0 silently lost. The 2 clips and the footage of 3 not-yet-cut clips were genuinely lost (ledgered).
Run it with `scripts/soak_store.py run --phases "" --fault-seconds 0 --evict`.

## Follow-up 3: hardware video path and capacity

Clip export now picks its video path once per clips-role process (`privacy.blur_video_path`, default `auto`): it opens, in turn, NVIDIA
(`-hwaccel cuda` decode, `h264_nvenc` encode), VAAPI (`h264_vaapi` on /dev/dri/renderD128) and QSV (`h264_qsv`) with a real 4K ffmpeg
run per stage and takes the first vendor with a working stage; otherwise CPU (libx264, unchanged, output byte-identical to before).
The choice, every probe error and any fallback are logged, written to `state/video.json` and shown as `video` in /api/status; a GPU that
was asked for by name but is not in use raises a `video` alert. Frames still cross to the CPU between decode and encode, because YuNet and
pixelation run there, so the blur and the manifest gate see the same pixels. If a hardware stage fails on a clip (encoder does not open,
dies mid-clip, exits early with a short file: output length is now checked), the clip is redone from its first frame on the CPU path with a
fresh blurrer; only once that succeeds is the hardware path demoted to CPU for 10 minutes, then probed again. The detector stays on the
CPU; this removes decode and encode from it, not detection.

This box has no GPU, so only the selection, the probe errors ("Cannot load libcuda.so.1", "No VA display found") and the fallbacks were run
here (unit tests include an encoder that dies after three frames and one that never opens); the hardware flags themselves parse in this
ffmpeg 7.1 build but have not run a frame on a GPU. First thing to do on the RTX 5090 box:
`python scripts/bench_clip_export.py --clip <a real 4K store clip>` (it prints the probe result, then CPU and the selected path side by side).

Capacity: cameras per box = clips per second the box sustains with all workers busy x seconds between clips per camera. Measured today
(8 cores, CPU path, 4 workers, 6 clips each; box shared with other jobs at load 3-4):

| Clip | s/clip, 1 worker | s/clip, 4 workers | CPU-s per clip | cores busy | cameras at 1 clip / 30 s | at 1 clip / 120 s |
|---|---|---|---|---|---|---|
| Face-dense (AVA letterboxed, worst case) | 17.6 | 9.6 | 64 | 6.7 | 3 | 12 |
| Synthetic 4K, no faces (floor) | 6.6 | 5.9 | 42 | 7.0 | 5 | 20 |

The 120 s column is the same throughput times a longer interval, not a separate measurement. Both rows are CPU-bound (6.7-7.0 of 8 cores),
so the box has no headroom for the other roles beyond what the 8 cores give; GPU decode and encode should lift the ceiling by taking the
decode and encode share (about 8 CPU-s of a clip's 42-64) off the cores, but that number is for the bench to fill in on the 5090, not
a claim made here. Re-run: `python scripts/bench_clip_export.py --clip clip.mp4 --every 30`.

## Follow-up 4: GPU face detection and CI

**Detector backend.** After GPU video, YuNet is the remaining CPU cost (about 18-21 ms per 4K frame at 8 threads). `privacy.blur_detector`
(default `auto`) now picks the backend once per clips-role process, in this order, by running one real inference on each
(`src/scs/site/hwdetect.py`): `opencv-cuda` (`cv2.FaceDetectorYN` with `DNN_BACKEND_CUDA`/`DNN_TARGET_CUDA`), then `onnxruntime-cuda`
(ONNX Runtime `CUDAExecutionProvider`), else the unchanged CPU detector. What is actually installable: the `opencv-python(-headless)`
wheels this repo depends on are CPU-only (they expose the CUDA constants, but `cv2.cuda.getCudaEnabledDeviceCount()` is 0 and
`cv2.dnn.getAvailableTargets(DNN_BACKEND_CUDA)` is empty), so `opencv-cuda` only works with a custom CUDA build of OpenCV;
`pip install onnxruntime-gpu onnx` is the route on the 5090 box (`onnxruntime-gpu` 1.32 is on PyPI; not added to `uv.lock`, the
backend is optional and reports why it is unavailable). The ONNX path decodes YuNet's raw outputs itself (32-px padding, stride 8/16/32
grids, sqrt(cls x obj), NMS on integer rects as OpenCV does) and patches the model's declared 640x640 input to a free size in memory (the
graph reshapes with -1 and resizes by scale; the file is untouched). Choice, probe errors and fallbacks are logged, written to
`state/detector.json` and shown as `detector` in /api/status, with a `detector` alert when a GPU backend was asked for by name and is
not in use. A GPU backend that fails to open or errors on a frame is replaced by the CPU detector for that and every later frame of the
clip (no blank frame, no lost clip) and demoted for 10 minutes. Output is still only boxes at the same floors, so privacy rules and
the fail-closed gate are untouched.

**Verified here (no GPU on this box).** The ONNX decode against OpenCV on the CPU provider (the 5090 differs only by execution provider):
on 29 frames of a face-dense 4K clip at two floors, 376 boxes, identical counts, max abs difference 4e-4; in the bench, 40 frames,
287 CPU boxes, 0 missed, 0 extra, max score difference 0.0. Recall gates on the CPU path are identical before and after: photo eval
(clean .975, ir .988, low_light .922, motion .969, h264 .975, overhead .964, wide_4k .956) and AVA video eval (hold: clean .978,
ir .984, low_light .967, motion .986), all PASS. **Not verified:** any CUDA run, GPU speed, or FP16 differences.

**On the 5090 box:** `pip install onnxruntime-gpu onnx`, then
`python scripts/bench_clip_export.py --clip <real 4K store clip>`. It prints which detector was selected and why others were not, then
the GPU-vs-CPU parity (exit 1 if the CPU finds a face the GPU misses at IoU >= 0.5), then s/clip and cameras per box for GPU video +
GPU detection next to CPU + CPU. `--detector onnxruntime-cpu` runs the same parity on any box.

**CI.** The PR's smoke job was running and passing (ruff, mypy, pytest, soak `--smoke`); the only red step was `secret scan`: gitleaks
flagged three fake RTSP URLs with a user and password in `tests/site/test_site_camconfig.py` (history cannot be rewritten, so the file
joins the `rtsp-url-credentials` path allowlist in `.gitleaks.toml` like the other test fixtures). Run 49068912743 on 66ed340 is green
end to end.
