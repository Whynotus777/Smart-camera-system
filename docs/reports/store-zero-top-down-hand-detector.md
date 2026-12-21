# Top-down hand detector for the overhead box+motion shelf path

Purpose: scope, prototype results and next steps for a top-down hand and forearm detector for overhead shelf cameras without pose.

## Why
On the synthetic overhead eval the box+motion path misses reaches because the motion-based hand proxy is weak from above.
Cameras that run without pose need a detected hand. Pose already works overhead (1.00 / 1.00 on the seed-7 eval).

## Output
Per analysed frame, hand and forearm boxes (main-stream pixels) inside each anonymous person track: `Detection(cls='hand'|'forearm')`
behind the existing Detector protocol (`scs.site.hands.HandDetector`). No identity, no face landmarks, no audio.
The shelf path uses the hand centre to credit each reach to one zone.

## Prototype (built, synthetic only)
HOG plus a 4x4 HSV thumbnail on 32 px windows, two RBF SVMs (hand, forearm), a stride-4 sliding window inside person boxes
(+16 px), NMS. Fitted at start-up from generated overhead scenes (seeds 100-123, random skin tones; never the eval
seed 7). It is a prototype: it learns the drawn shapes and colours of the synthetic scenes and says nothing yet about
real hands.

## Model options for the real detector (none evaluated)
1. Small two-class detector (hand, forearm) such as D-FINE-S fine-tuned on person crops at 320 px, reusing the existing
   TensorRT export path. Recommended.
2. MediaPipe Hands as a baseline only (trained on front and egocentric views).
3. RTMPose hand keypoints on the person crop (closest to the pose path, heavier).

## Latency
Measured only for the prototype on the 8-core box CPU (no GPU on this box); see the results table in the commit report.
Nothing has been measured on Jetson Orin NX or RTX 2000 Ada: do that with the TensorRT recipe before quoting numbers
(ms per crop at 320 px, crops per frame, added ms per camera at the 10 fps detect rate).

## Data needed (PROPOSALS, not requirements)
- Overhead frames from the store's ceiling cameras with hand and forearm boxes, staged by consenting staff: pickups,
  put-backs, touches, lingering over the shelf, two shoppers at one shelf, carts, gloves, sleeves.
- Proposed size: about 2,000 labelled frames across at least 2 stores or lighting setups, plus about 500 held out.
- Privacy: boxes only; faces blurred as everywhere else; clips follow the quarantine and retention rules.

## Acceptance (PROPOSAL)
Recall at least 0.8 per type with precision at least 0.85 on the overhead and overhead_linger box+motion path, on the
held-out real frames, with measured latency inside the per-camera budget on both target GPUs.


## Prototype results (seed 7, synthetic overhead scenes, CPU only)

Box+motion path, precision / recall. "Proxy" is the motion hand proxy; "Hand det." is the prototype HandDetector feeding the same path. Pose path unchanged: overhead pickup 1.00/1.00, touch 1.00/1.00, linger pickup 0.95/1.00, touch 1.00/0.97.

| View | Event | Proxy | Hand det. |
|---|---|---|---|
| overhead | pickup | 1.00 / 0.65 | 1.00 / 0.87 |
| overhead | put_back | 1.00 / 0.67 | 1.00 / 0.78 |
| overhead | touch | 1.00 / 0.84 | 1.00 / 0.84 |
| linger | pickup | 1.00 / 0.58 | 1.00 / 0.89 |
| linger | put_back | 1.00 / 0.58 | 1.00 / 0.92 |
| linger | touch | 0.80 / 0.69 | 0.92 / 0.76 |

Latency (8-core CPU, no GPU on the box), whole analysis path per frame, overhead / linger:

| Version | ms per frame | Recall change vs. first prototype |
|---|---|---|
| Motion proxy | 0.6 / 0.5 | n/a |
| Prototype: every frame, stride 4 | 88.6 / 73.8 | n/a |
| Gated: scan only boxes with motion (or every 10 frames), stride 8 refined to 4 around the 6 best hits per class, features shared by both SVMs, last hand reused per track | 22.8 / 17.8 | none (0.00) |

Jetson and RTX 2000 Ada are not measured. A KEEP=3 variant ran 26.1 / 18.6 ms but cost 0.05 linger-pickup recall, so it was rejected.

Caveats: trained and evaluated on drawn synthetic hands only, so the gains say nothing yet about real hands. An eval bug (the overhead person box did not cover the drawn hand) was fixed this round and raised the proxy baseline, so the earlier "needs a hand detector" gap was partly an artifact; the remaining gap is the table above. Next: validate on consented real overhead footage.

## CI finding: the first fit depended on float rounding (fixed)

On the CI runner (Python 3.10) the first prototype scored overhead pickup recall 0.30 and linger pickup 0.37 (11 of 48 hands in the unit test); this box and Python 3.11 passed. Cause: the OpenCV SVM stopped at its default 1000 solver iterations, before converging, so the fitted model followed the rounding of the CPU. Fix: train to convergence (50000 iterations, tolerance 1e-3) with gamma 2/feature-count. Verified under uv run --frozen --python 3.10 with 0.1% and 1% multiplicative noise injected into every feature: recall is identical to the clean run (overhead 0.87/0.78/0.84, linger 0.89/0.92/0.76). The motion_hand gates are back at 0.7-0.8 and the unit-test gate at 0.7.
