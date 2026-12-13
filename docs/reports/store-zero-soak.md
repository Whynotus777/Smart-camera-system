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
