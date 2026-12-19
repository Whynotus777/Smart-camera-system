# Store Zero edge hardware: what to standardize on per store, and how to fail over

Purpose: pick the per-store compute box for the 12-camera Store Zero pipeline from our own measured costs, set the failover plan, and list the bench purchases that turn the estimates below into measurements.

Prices and stock checked Dec 12, 2026 (ET). Tags: **[M]** measured in this repo (docs/reports/store-zero-soak.md, store-zero-face-blur.md, T03), **[D]** vendor datasheet or retailer page, **[E]** our estimate (to be replaced by the bench). 4090-class boxes are excluded by decision; the spare 4090/5090 box stays a dev rig.

## 1. What decides the box (read this first)

One store = 12 Reolink 4K H.265 cameras at 15 fps, 6 Mbps each ([D] configs/camera_profiles/reolink_8mp_4k.yaml), three workloads on one box:

| Workload | Load per store | Where it runs today |
|---|---|---|
| record (stream copy to 60 s TS segments) | 0.005 cores per camera [M]; 74 Mbps; 2.4 TB for 72 h [M budget.py] | CPU, trivial |
| live (decode 12x4K15, D-FINE-S 10 fps/camera, RTMPose on 11 cameras) | decode 1,493 MP/s [E from profile]; GPU share per `scs.site budget` | NVDEC + TensorRT, **NVIDIA only** (live.py, configs/stores/store-zero.yaml: `decode: nvdec`, `pose_backend ...RTMPoseTRT`) |
| clips (YuNet blur + re-encode of event clips) | 64 CPU-s per face-dense 4K clip, 42 CPU-s with no faces [M] | **CPU-bound**: 6.7-7.0 of 8 cores busy [M] |

Three consequences:

1. **Clips are CPU-bound, not GPU-bound.** Measured anchor [M]: 8-core CPU box, 4 workers: 12 cameras at one clip per 120 s, 3 cameras at one per 30 s (face-dense worst case). Hardware decode/encode only removes about 8 CPU-s of 64 [M passthrough floor]; GPU face detection removes about 8 more (144 frames x 55 ms single-thread [M]). The other ~48 CPU-s (4K pixel copies, colour conversion, pixelation, Python) is not itemized in the reports. **First bench task: profile that split.** Until it moves to the GPU, cameras per box scale with cores, and a Jetson's A78AE cores are the limit.
2. **The live role only runs on NVIDIA** (TensorRT, NVDEC). Intel mini PCs and Hailo cannot run it today, so they can only be clip workers or recorders.
3. **GPU size is set by live inference, not clips.** The repo's own conservative model (`scs.site budget`, bandwidth-scaled from our 5090 TensorRT numbers, 60 % headroom) says a 12-camera store at `detect_fps: 10` needs about RTX 4070-class memory bandwidth. Low-profile cards pass only at `detect_fps: 5`, which has not been evaluated for tracking/event quality. That is the main open question for the bench.

## 2. Options, with numbers

Cameras per box at one clip per 120 s per camera (the planning rate), face-dense worst case. "Clips cams" = (cores-equivalent - 2 reserved for record/live/status) / CPU-s per clip x 120 [E; core-equivalents are guesses relative to our 8-core measurement and are the biggest unknown]. "Live GPU %" = share of the GPU for 12 cameras by `scs.site budget` with SKU rows added locally (bandwidth-ratio scaling; an upper-bound-optimistic model, see budget.py header) [E]. "Decode %" = 12x4K15 H.265 against the module's published NVDEC rate [D].

| Option | Price (checked) | HW video [D] | Decode % / Live GPU % at 10 fps -> at 5 fps [E] | Clips cams @120 s (@30 s) [E] | 12-camera store? |
|---|---|---|---|---|---|
| Jetson Orin Nano Super dev kit | $399 ([B&H](https://www.bhphotovideo.com/c/product/1994308-REG/nvidia_945137660000000_jetson_orin_nano_super.html)); was $249 before the Jul 22, 2026 NVIDIA price rise ([CNX](https://www.cnx-software.com/2026/07/22/nvidia-increases-the-price-of-jetson-modules-and-devkits-by-up-to-101/)) | 1 NVDEC (690 MP/s H.265), **no NVENC**, software encode ([NVIDIA doc](https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/Multimedia/SoftwareEncodeInOrinNano.html)) | 216 / 278 -> 139 | 1 (0) | No. Fine as a recorder: record is 0.06 cores for 12 cameras [M] |
| Jetson Orin NX 16GB, reComputer J4012 | $999.99 in store only ([Micro Center](https://www.microcenter.com/product/719745/seeed-studio-recomputer-j4012-edge-ai-computer-with-nvidia-jetson-orin-nx-16gb-(super-mode-not-supported))); fanless Industrial J4012 $1,285.99 (same listing) or $1,749 ([Seeed](https://www.seeedstudio.com/reComputer-Industrial-J4012-p-5684.html)); module $999 1KU+ | 1 NVDEC (1,100 MP/s H.265, 4x4K30), 1 NVENC (1x4K60 or 3x4K30 H.265) ([Seeed spec](https://www.seeedstudio.com/reComputer-Industrial-J4012-p-5684.html), [decode table](https://edgeaistack.ai/decode/by-module/)) | 136 / 277 -> 139 | 4 (1) | No (decode and live over; 3 boxes per store) |
| Jetson AGX Orin 64GB dev kit | $3,399 ([B&H](https://www.bhphotovideo.com/c/product/1994307-REG/nvidia_945137300050000_jetson_agx_orin_developer.html), [Newegg](https://www.newegg.com/nvidia-jetson-agx-orin-developer-kit-64gb-256-bit-lpddr5-204-8gb-s/p/N82E16813190036)) | 2 NVDEC (1,300 MP/s), 2 NVENC ([datasheet](https://static.generation-robots.com/media/Jetson-AGX-Orin-Data-Sheet.pdf)) | 115 / 139 -> 69 | 9 (2) | No at 10 fps; marginal at 5 fps |
| Jetson AGX Thor dev kit (T5000) | $5,283.26 ([B&H](https://www.bhphotovideo.com/c/product/1994309-REG/nvidia_945140700080000_jetson_agx_thor_developer.html)); $4,499.99 sale in store ([Micro Center](https://www.microcenter.com/product/711571/nvidia-jetson-agx-thor-developer-kit)); list now $5,499 | 2 NVDEC (4,920 MP/s H.265), 2 NVENC ([NVIDIA](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/), [decode table](https://edgeaistack.ai/decode/by-module/)) | 30 / 104 -> 52 | 31 (7) | Yes at 5 fps, at about $440 per camera: a robotics machine, not a store box |
| Intel N100 fanless (e.g. [Hummlink HM-G21](https://hummlinktech.com/products/hm-g21-fanless-industrial-mini-pc)) | $315, sold out; $119.99 class in 2025 ([FanlessTech](https://www.fanlesstech.com/2025/06/the-120-fanless-pc.html)) | QSV: HEVC/H.264 decode and encode, no session limit ([Jellyfin guide](https://kwickboot.com/learn/jellyfin-hardware-transcoding-n100/)) | no TensorRT: cannot run live | about 0 | No |
| Intel N305, 8 E-cores (e.g. [Beelink EQ12 Pro](https://mpcdb.com/pc/Beelink/Beelink_EQ12_Pro_N305_N305_16GB_2drv_8683333914/)) | from $155 | QSV | cannot run live | 4 (1) | No |
| Core Ultra 5 125H, [GMKtec K9](https://www.gmktec.com/products/intel-ultra-5-125h-mini-pc-nucbox-k9) | $679.99 barebone, +RAM/SSD | QSV/Arc | cannot run live | 17 (4) | Clips worker or recorder only |
| SFF x86 + RTX A2000 12GB (low profile, 70 W; [PNY $433.99](https://midwesttecsolutions.com/product/pny-rtx-a2000-vcnrtxa200012gb-pb-12gb)) | host below + $434 | 1 NVENC, 1 NVDEC ([NVIDIA matrix](https://developer.nvidia.com/video-encode-decode-support-matrix)) | 44 / 99 -> 49 | 25 (6) | Yes at 5 fps; end-of-life card |
| SFF x86 + **RTX 2000 Ada 16GB** (low profile, 70 W, dual slot; [B&H $849](https://www.bhphotovideo.com/c/product/1860617-REG/pny_vcnrtx2000ada_pb_nvidia_rtx_2000_ada.html), [Newegg $798](https://www.newegg.com/pny-technologies-inc-vcnrtx2000ada-pb-rtx-2000-16gb-graphics-card/p/N82E16814133872)) | host + $798-849 | 1 NVENC (8th gen), 1 NVDEC ([matrix](https://developer.nvidia.com/video-encode-decode-support-matrix), [NVIDIA](https://www.nvidia.com/en-us/design-visualization/rtx-2000/)) | 44 / 127 -> 63 (tight) | 25 (6) | Yes at 5 fps only |
| SFF x86 + RTX 4000 SFF Ada 20GB (70 W; $2,108 new, $1,699 used: [tracker](https://sharpest.ai/gpus/rtx-4000-sff-ada)) | host + $2,108 | 2 NVENC, 2 NVDEC (matrix) | 22 / 101 -> 51 | 25 (6) | Same as 2000 Ada for 2.5x the GPU price: no |
| Compact x86 + GeForce RTX 5060 Ti 16GB (180 W, same Blackwell family as our 5090 dev box; $779.99 at Newegg per [tracker](https://gpustories.com/prices/rtx-5060-ti-16gb/)) | host + about $780-800 | 1 NVENC (9th gen) | about 44 / 64 -> 32 (scaled from the 4070 row by bandwidth, 448 vs 504 GB/s) | 25 (6) | Yes at 10 fps, by the model |
| Hailo-8 M.2 26 TOPS ([UP Shop $199](https://up-shop.org/default/hailo8-m2-key-1.html)); Hailo-8L $99 | add-on | none (inference only; no decode, no encode) | n/a | saves at most the ~8 CPU-s of detection per clip | No: detection is not the bottleneck, and D-FINE/RTMPose would need a port |

Where the host prices come from: Dell Precision 3460 SFF, i7-12700, 16 GB, 512 GB, Grade A refurbished, $709 ([System Liquidation](https://systemliquidation.com/products/dell-precision-3460-sff-desktop-intel-core-i7-12700-2-10ghz-16gb-ram-512gb-ssd-windows-11-pro-grade-a-refurbished)); new HP Z2 G9 SFF i7-14700, 16 GB, 512 GB, $1,549.63 ([Rackfinity](https://www.rackfinity.com/z2-g9-sff-i714700-16g-512gb/)). **Confirm a dual-slot low-profile card fits and the PSU allows it before ordering**; not verified here.

Supply and price risk: NVIDIA raised every Jetson price 33-101 % on Jul 22, 2026 (CNX above); Seeed announced $50-$400 increases (Feb 28, 2026, [Seeed page](https://www.seeedstudio.com/reComputer-Industrial-J4012-p-5684.html)); GPUs sell above list (RTX 5070 $899.99 at Best Buy on Dec 12, 2026 against $549 list, [tracker](https://gpustories.com/prices/rtx-5070/)); a 256 GB high-endurance microSD is about $149 ([RatioDB](https://ratiodb.com/memory-cards/microsd/samsung-pro-endurance-256-gb)). Prices are moving up: buy the bench and the first spare soon. Lifecycle ([NVIDIA](https://developer.nvidia.com/embedded/lifecycle)): Orin NX/Nano/AGX Orin available through Jan 2032, Thor T5000 Aug 2035, T4000 Jan 2036. The RTX 2000 Ada's successor is the RTX PRO 2000 Blackwell (16 GB, 70 W low profile; about EUR 1,559 in Dec 2026 on [idealo](https://www.idealo.de/preisvergleich/OffersOfProduct/207724089_-rtx-pro-2000-blackwell-pny.html)), so buy 2000 Ada units in pairs while they last.

Ruggedness: only the Seeed Industrial J4012 is sourced as fanless with a rating (-20 to 60 C with 0.7 m/s airflow, 3 Grms vibration, 12-24 V DC, 2-year warranty: [Seeed](https://www.seeedstudio.com/reComputer-Industrial-J4012-p-5684.html)). The x86 SFF boxes have fans; the bench must include an 8-hour closed-cabinet thermal soak (no temperature data for closets is in hand).

## 3. Recommendation

**Default per-store SKU (provisional until the bench gate in section 5): "Store Box v1" = Dell Precision 3460 SFF class (i7-12700, 12 cores) + RTX 2000 Ada 16 GB, 32 GB RAM, 4 TB NVMe.** Sourced cost $709 + $849 = **$1,558 before RAM/SSD/PoE, about $130 per camera** for a 12-camera store (storage and PoE switch are common to every option and excluded). Planned at `detect_fps: 5`. By estimate it clears clips at 25 cameras (2x headroom at 1 per 120 s, 6 cameras at 1 per 30 s) and live at 63 % ("tight").

Gate: if the bench shows tracking/event quality at 5 fps is not within tolerance of 10 fps, or TensorRT latency on the 2000 Ada is worse than the budget model, switch the GPU to the RTX 5060 Ti class (about $780-800, the same money as the 2000 Ada, but 180 W and a larger case than a Dell SFF takes, so a compact tower host that has not been quoted; box estimate $1.9-2.2k, about $160-185 per camera [E]; same Blackwell/TensorRT path as the 5090 we already run). Do not buy RTX 4000 SFF Ada: 2.5x the money for the same live result as the 2000 Ada.

**Jetson role: not the per-store primary yet.** Orin Nano Super / Orin NX cannot decode 12 4K15 streams (136-216 % of NVDEC) and are 4x short on clip throughput. They are the **warm-standby recorder** (section 4) and the robotics bench (below). They become a per-store primary only if two software changes land: (a) detection on the 640x360 sub-stream with main-stream crops only for pose, (b) pixelation and colour conversion moved to the GPU (CUDA/NPP), taking clips from ~64 CPU-s to a target of at most ~12-20 CPU-s per dense clip. At 20 CPU-s an Orin NX handles 12 cameras at 1 per 120 s only borderline (2.0 core-eq / 20 = 0.10 clips/s [E]); AGX Orin 64GB clears it with 2x. That is a hypothesis for the bench, not a plan.

**Jetson also serves the robot work.** The same JetPack/TensorRT stack runs the drone companion computer (Orin Nano Super/NX) and arm/mobile bring-up (AGX Orin; Thor for humanoid-class compute). Every Jetson bought for the bench is reusable on those repos afterwards, which is why the bench list includes two.

**Scaling path**
1. Store Zero pilot (1 store): keep the existing spare box; no new 4090-class buys. Order one Store Box v1 as the spare and the reference unit.
2. 2-9 stores: Store Box v1 per store + one warm-standby recorder per store once a contract or 3 stores exist (section 4).
3. After GPU-resident blur and sub-stream detection land and the bench confirms: re-run the bench on Orin NX (about $1,000-1,285 per store, $83-107 per camera) and AGX Orin; switch the default if 12 cameras hold at 1 per 120 s with 25 % headroom while live and record run.
4. 10+ stores: pooled spare boxes (section 4), `scs.site fleet` pages per store; hardware choice reviewed per the bench numbers every two quarters because prices are moving.

## 4. Redundancy and failover

Single points of failure today: the box, its one NVMe (segments, event log, ledger), the PoE switch, store power, the uplink, and **the cameras' main-stream slots**. Reolink allows **2 simultaneous "Clear" (main) streams per PoE camera** (10 Fluent, 12 total: [Reolink support](https://support.reolink.com/articles/360008742233-How-Many-Online-Users-can-Live-View-the-Camera-at-the-Same-Time/)). Store Zero already uses both (record + live each pull main), so **a second box cannot record the main stream in parallel**. A hot dual-recording standby is therefore not possible without a relay (e.g. mediamtx) in front of the cameras, which would itself be a single point of failure. Standby must be **warm takeover**: it connects after the primary's sessions drop. Whether Reolinks release a dead session fast enough is a bench item.

Fleet paging: `configs/fleet.example.yaml` has `down_after_s: 300`; the "~20 s" page in the soak report used the soak rig's own config (`down_after_s: 20`, `poll_s: 5` in scripts/soak_store.py). A real box-down page is 5 minutes plus a 30 s poll unless production sets it lower. Set 60 s for `unreachable`.

| Option | What it covers | Cost per store | Gap on failure | Verdict |
|---|---|---|---|---|
| Cold spare (identical Store Box v1 at HQ, remote hands) | box failure | $1,558+ per 1 spare, shared | next-business-day plus swap: 1-3 days | **Now**, 1 spare for the pilot |
| Warm standby recorder: Jetson Orin Nano Super ($399) or Orin NX, runs `status` + `record` for all 12 cameras (0.06 cores) on its own NVMe, takes over when the primary's /healthz fails | box, NVMe or power failure of the primary | $399 + SSD | about 15 s detection + camera session expiry [E, bench]; at most 1-2 segments (60 s) | **At 3 stores or any contractual uptime >= 99 %** (3.65 days/yr allowed down) |
| Standby that also runs live for a camera subset | continued pickup events during the outage | Orin NX $1,000+ | same | Not v1: live needs engines rebuilt on the Jetson and NVDEC allows about 5 streams |
| N+1 spare pool | box failure fleet-wide | 1 pre-imaged spare per ~10 stores, overnight shipping | 1 day | **At 10+ stores**, replaces per-store standbys |
| Camera microSD backstop (Reolink RLC-810A: up to 512 GB; 128 GB = 48.5 h, 256 GB = 97.1 h, 512 GB = 194.2 h: [Reolink](https://reolink.com/product/rlc-810a/)) | box and network loss, independent of everything | $75-150 per camera, about $0.58/GB: $900-1,800 per store | none (retrieve by hand or FTP) | Only on the 3-4 highest-value cameras; costs more than the Jetson standby |
| Hot dual recording / 99.9 % (8.76 h/yr) | everything above | relay + second PoE switch + UPS | none | Only if a customer asks and pays |

Failure semantics already in the code: recording is clock-aligned stream copy with segment names carrying UTC start time, so two boxes' segment sets merge by filename (recorder.py `SEG_TS`, `list_segments`); uploads are manifest-vouched and deduped by clip_id (clips.py, upload.py), so a double upload is idempotent; privacy is unchanged because every export still goes through the blur and the manifest gate.

**Concrete software changes** (items 1, 2 (standby role, `ha` block) and 4 and the 60 s fleet page are built, see 'Warm standby: as built' below; the rest are still open)

1. `src/scs/site/config.py`: add an optional `ha:` block to StoreConfig: `mode: primary|standby`, `peer_url`, `takeover_after_s` (default 45), `release_after_s` (60). Strict model like the rest (`extra="forbid"`).
2. new `src/scs/site/standby.py`, registered in `cli.py` ROLES: polls `peer_url/healthz` every 5 s (status.py already serves it); after 3 failures plus `takeover_after_s`, runs the `record` role for all cameras (retry with backoff while the camera still holds the dead sessions); hands back after the primary is healthy for `release_after_s`. Takeover and handback are written to the event log and `/api/status` alerts so the fleet monitor pages them.
3. `src/scs/site/fleet.py`: `FleetStore` gets `standby_url`; alert text says "primary down, standby recording" instead of a bare unreachable; per-store `down_after_s` override (production 60 s).
4. new `scripts/segment_backfill.py`: after recovery copy the standby's segments newer than the primary's last one, by filename, then verify with ffprobe; retention.py already sweeps by name. Events for the gap are not generated in v1 (live was down); the footage is kept for a later replay.
5. `src/scs/site/hwvideo.py`: add a `jetson` vendor (V4L2/NVMPI decode and encode; ffmpeg's `-hwaccel cuda` and `h264_nvenc` flags in VENDORS are desktop-NVIDIA only). On the Orin Nano the encoder probe fails and the existing fallback keeps libx264, so nothing breaks. GPU face detection (hwdetect.py) is being added by another agent: do this after it lands.
6. `src/scs/site/budget.py`: add GPUS rows for the SKUs above (RTX 2000 Ada, A2000, 5060 Ti, Orin NX, AGX Orin, Thor) with NVDEC in MP/s from the datasheets, so `scs.site budget` gates a new SKU before purchase; replace modeled numbers with `detect_bench`/`pose_bench` results from the bench.
7. `deploy/store/compose.yaml` and `scs-site@.service`: a `standby` compose profile (record + status + standby only) and a one-command restore (`deploy/store/restore.sh`: image, `/etc/scs/store.env` from the vault, config from git) for the cold spare.

### Warm standby: as built

`src/scs/site/standby.py`, config block `ha` (`mode: primary|standby`, `peer_url`, `poll_s` 5, `probe_timeout_s` 3, `down_polls` 3,
`up_polls` 2), compose profile `standby`. The standby box runs the same config file with `ha.mode: standby` and only the `status` and
`standby` roles (`docker compose --profile standby up -d standby status`; `run record|live` refuses on a standby config).

- **Takeover:** after `down_polls` consecutive polls where the primary's /healthz is unreachable or lists every camera down. A primary
  with some cameras down is alive and left alone. Only then does the standby open camera sessions, so it never takes the third main
  stream while the primary lives; the existing recorder supervisor retries with backoff while the camera still holds the dead box's sessions.
- **Handback:** after `up_polls` consecutive healthy polls (healthy already means the primary's recorder wrote a fresh segment), the standby
  stops every ffmpeg, then drops the lease and writes the ledger line.
- **Fencing:** a takeover holds an exclusive lock on `state/standby.lease` and bumps an epoch (in every ledger line), so a second standby
  process on the box can't record, and a standby that crashed while active watches again instead of resuming. Segment names are
  clock-aligned UTC starts, so double-recorded seconds merge by filename.
- **Ledger and status:** `state/failover.jsonl` (takeover, handback, takeover_refused, takeover_failed, restarted_while_active),
  `state/standby.json`, `standby` in /api/status with a `standby` alert that the fleet monitor pages (the fleet also pages `unreachable` for
  the dead primary after 60 s).
- **Backfill:** `python -m scs.site.backfill --from <standby store dir> --to <primary store dir>` copies the segments the primary lacks
  (ffprobe-checked, temp name then rename; the primary's copy wins). With `ha.backfill_to` set to the primary's store dir (a mount),
  the standby does it by itself right after handback and logs `backfill` to the ledger.
- **Measured on a simulated clock** (tests/site/test_site_standby.py; camera cap of 2 sessions, poll 5 s, 3 failures): the standby records
  10 s after a primary that died at a poll boundary (up to 15 s at worst) when the camera frees dead sessions at once, and exactly as late
  as the camera takes to release them otherwise (20 s expiry: gap 20 s; 45 s: gap 45 s), i.e. gap = max(detection, session expiry). On the
  primary's return the two overlap for 10 s (2 healthy polls) and the primary's live session is refused for those 10 s while the standby holds
  one. **The session expiry of a real Reolink is the unknown that decides the gap; it is bench question 3 below.**

## 5. Bench purchase list (turns every [E] above into [M])

Run on each unit: `python scripts/bench_clip_export.py --clip <real 4K store clip> --workers N --clips 8 --every 30 --json bench-<unit>.json`, then `scripts/soak_store.py` with record + live + clips running together, and `python -m scs.perception.detect_bench` / `pose_bench` on the live role's TensorRT engines.

Tier 1, buy now (about $2,560):

| # | Item | Price | Why |
|---|---|---|---|
| 1 | PNY RTX 2000 Ada 16GB, [B&H](https://www.bhphotovideo.com/c/product/1860617-REG/pny_vcnrtx2000ada_pb_nvidia_rtx_2000_ada.html) | $849.00 | The default GPU: real D-FINE/RTMPose TensorRT time and the NVENC/NVDEC path in hwvideo.py |
| 2 | Dell Precision 3460 SFF i7-12700 16GB 512GB Grade A, [System Liquidation](https://systemliquidation.com/products/dell-precision-3460-sff-desktop-intel-core-i7-12700-2-10ghz-16gb-ram-512gb-ssd-windows-11-pro-grade-a-refurbished) | $709.00 | The default host: measures real cores-equivalent for the clips CPU work (add 16 GB RAM if the soak needs 32) |
| 3 | Seeed reComputer J4012, Orin NX 16GB, [Micro Center](https://www.microcenter.com/product/719745/seeed-studio-recomputer-j4012-edge-ai-computer-with-nvidia-jetson-orin-nx-16gb-(super-mode-not-supported)) (in-store only; Seeed Industrial fanless version [$1,749](https://www.seeedstudio.com/reComputer-Industrial-J4012-p-5684.html) if no store nearby) | $999.99 | Jetson clips and NVDEC/NVENC numbers, the standby candidate, then drone/arm work |

Tier 2 (about $400-1,300 more): Jetson Orin Nano Super dev kit [B&H $399](https://www.bhphotovideo.com/c/product/1994308-REG/nvidia_945137660000000_jetson_orin_nano_super.html) (the warm-standby recorder test and the drone companion); GeForce RTX 5060 Ti 16GB (about $780, [tracker](https://gpustories.com/prices/rtx-5060-ti-16gb/)) installed in the existing spare box for the 10 fps comparison; GMKtec K9 Core Ultra 5 125H barebone [$679.99](https://www.gmktec.com/products/intel-ultra-5-125h-mini-pc-nucbox-k9) + RAM/SSD to run the VAAPI/QSV paths of hwvideo.py on real hardware, which have never run a frame [M, soak report]. Not on the list: Hailo (detection is not the bottleneck), Thor (not a store box; buy when a robot needs it), AGX Orin ($3,399; test after Orin NX results).

Tier 1 + Orin Nano Super = **$2,957**; with everything in Tier 2 about $4,400.

**Bench questions and the pass bar**
1. CPU-s per dense clip on each unit, and the stage split (decode, detect, pixelate, encode) via cProfile/nsys. Pass for a 12-camera store: 12 cameras at one clip per 120 s needs 0.1 clips/s, so at least 0.125 clips/s (25 % headroom) with live and record running.
2. Live role on the 2000 Ada: GPU % at 12 cameras at 10 fps and 5 fps against the model above; event recall at 5 vs 10 fps on the T09 eval harness.
3. 12 cameras (or 12 mediamtx replays) pulling main while a standby tries a third main connection: does the camera refuse, and how long after the primary is powered off does the standby get a session?
4. Orin NX / Nano: record-only CPU for 12 streams, takeover time, and whether a `jetson` hwvideo path runs a 4K clip.
5. 8-hour closed-cabinet thermal soak on the SFF box.
