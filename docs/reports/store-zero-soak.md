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
