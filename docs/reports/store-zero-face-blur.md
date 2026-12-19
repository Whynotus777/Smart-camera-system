# Store Zero face blur: detector benchmark

Question: which CPU face *detector* (boxes only, no recognition, no embeddings) lets the blur stage hide at
least 95 % of faces? Eval set: 200 Open Images validation photos (CC BY 2.0, no group or depiction boxes),
355 labeled faces, 320 of them >= 32 px on the short side (`python -m scs.site.blur_eval fetch`, then `score`).
A face counts as hidden when >= 50 % of its area lies inside the detector's boxes grown by the blurrer's 35 % pad.
False blur = share of the frame pixelated where no labeled face is. Latency: one 3840x2160 frame, detector only,
measured on the 8-core dev box (not the store CPU; rerun `score` there).

| Detector (confidence floor) | Recall >= 32 px | Recall all sizes | Stray boxes / image | False blur | ms per 4K frame, 1 thread / 8 |
|---|---|---|---|---|---|
| Haar cascades (old baseline) | 0.609 | 0.575 | 1.87 | 9.5 % | 1602 / 250 |
| YuNet >= 0.9 (OpenCV default) | 0.566 | 0.515 | 0.01 | 0.6 % | 61 / 14 |
| YuNet >= 0.5 | 0.922 | 0.899 | 0.21 | 2.2 % | 62 / 15 |
| YuNet >= 0.3 | 0.966 | 0.949 | 0.51 | 5.5 % | 65 / 17 |
| **YuNet >= 0.2 (shipped)** | **0.975** | 0.963 | 0.96 | 9.0 % | 61 / 20 |
| YuNet >= 0.15 | 0.984 | 0.977 | 1.60 | 13.5 % | 60 / 22 |
| YuNet >= 0.1 | 0.994 | 0.992 | 3.10 | 21.0 % | 65 / 17 |
| UltraFace RFB-640 >= 0.5 | 0.872 | 0.837 | 0.07 | 1.6 % | 26 / 9 |
| UltraFace RFB-640 >= 0.2 | 0.944 | 0.921 | 0.47 | 3.1 % | 26 / 9 |
| UltraFace RFB-640 >= 0.1 | 0.956 | 0.944 | 1.75 | 6.3 % | 25 / 10 |

Decision: YuNet 2023mar (OpenCV, MIT, 230 KB) at confidence 0.2, detecting on frames downscaled to 1280 px long
side. The 0.9 default misses almost half the faces; the low floor is what buys recall, and the price is about 9 %
of the frame pixelated unnecessarily, mostly padding and unlabeled faces. `privacy.blur_min_recall` is 0.97
(0.975 rounded down). Not benchmarked: SCRFD/RetinaFace (no ONNX weights with permissive terms were found; they
need ONNX Runtime) and a person-box head-region fallback (not needed to clear 0.95; the clip stage has no person
boxes anyway, only the live role does).

## Store-condition variants (second pass; dark floor since lowered to 0.1, gates in the third pass below)

`blur_variants.py` degrades the same 200 photos as the store's cameras will: IR (grayscale, noise), low light
(gamma 2.5, 60 % exposure, noise), 15 px motion blur, H.264 at the 4K camera's bits per pixel (6144 kbps / 8.3 Mpx),
a 55 % top-edge squeeze for overhead tilt, and the photo centered in a 3840x2160 frame (detected at 1280 px).
Recall is faces >= 32 px; false blur counts pixelated area outside a labeled face's 35 % neighbourhood
(unlabeled faces count against it); all on the 8-core dev box, detector only.

| Variant | First pass (conf 0.2, pad 0.35) | Shipped (conf 0.2, dark/gray 0.06, pad 0.2) | False blur before -> after | Gate |
|---|---|---|---|---|
| clean | 0.975 | 0.975 | 9.0 % -> 10.0 % | 0.97 |
| IR | 0.941 | 0.991 | 6.4 % -> 32.8 % | 0.99 |
| low light | 0.878 | 0.956 | 8.4 % -> 29.9 % | 0.95 |
| motion blur | 0.953 | 0.969 | 18.7 % -> 19.5 % | 0.96 |
| H.264 | 0.978 | 0.975 | 11.4 % -> 11.8 % | 0.97 |
| overhead | 0.971 | 0.964 | 7.1 % -> 8.0 % | 0.96 |
| 4K frame | 0.956 | 0.963 | 1.0 % -> 0.9 % | 0.96 |

What fixed it: IR and low light failed because YuNet's scores sag on dark or colorless frames (the best score on
the missed low-light faces was 0.00-0.25). Frames with mean luma < 60 or mean saturation < 4 now use a 0.06 floor
(`privacy.blur_dark_conf`). Tried and rejected: CLAHE (+0.015 on IR but worse on low light, +3 points of false blur),
gamma 0.5 / 0.4 brightening (recall down), floor 0.1 everywhere (low light 0.941, false blur 21 %).

False blur: on normal-light colour frames, tightening the pad from 0.35 to 0.2 cut it from 9.0 % to 6.5 % (clean),
11.4 % to 8.6 % (H.264) and 19.1 % to 14.4 % (motion) for 0.975 -> 0.971 recall on clean and 0.971 -> 0.964 on
overhead. Pad scaled by detection confidence (0.15-0.25 for confident boxes) saved under a point more and lost
recall, so it was not kept. The whole-set "clean" figure rose because the dark/gray rule applies to the 27 dark or
gray photos in it: those frames pixelate about a third of the image since every faint detection is kept. That is
deliberate (a miss is a leaked face) and only hits night frames. Not done: temporal confirmation (drop a
low-confidence box unless it recurs), which cannot be scored on still photos and risks leaking a face seen in one
frame; it needs real night clips. Latency (CPU time, 1 thread, real 4K frames, box under load): 67 ms normal, 69 ms dark; the dark/gray check is a 256 px thumbnail. Wall-clock ms/image printed by score is inflated when other jobs share the box.

Per-variant gates are rounded-down measurements in `privacy.blur_min_recall_by_variant` and fail CI if any
variant slips. The variants are synthetic, not real footage, so the gates must be re-measured on the store's own
frames.

## Temporal blur on real video (third pass)

Question: if a face missed on one frame stays blurred from its neighbours, can the dark/IR floor go up and cut
false blur without losing recall? Set: AVA ActiveSpeaker val (Google/CVDF mirror; labels CC BY 4.0, YouTube
movie clips), 12 clips x 6 s at 15 fps (1,080 frames, 1,456 labeled faces >= 32 px, 360p-480p), cut by
`python -m scs.site.blur_video_eval fetch` into git-ignored data/face_video; the IR, low-light and motion variants
degrade each frame independently. Recall = share of labeled faces with >= 50 % of their box blurred on that
frame; false blur as before. Whole-box coverage is in the CLI output but is not a usable gate: AVA boxes include
hair and ears, so even a perfect face detector covers 100 % of the box on well under half the frames.

Three ways to turn detections into blur: *frame* (each frame alone), *hold* (every box stays blurred for
`blur_hold_frames` frames after its last detection; what the blurrer ships) and *track* (`blur_track.py`: IoU
match, constant-velocity coast, weak detections only extend a track; measured, not shipped).

| Variant | Before: hold 8, dark 0.06 | Shipped: hold 6, dark 0.1 | Frame alone, dark 0.1 | Tracker, K 6 | Gate |
|---|---|---|---|---|---|
| clean | 0.981 / 21.3 % | 0.978 / 16.7 % | 0.953 / 10.8 % | 0.962 / 18.1 % | 0.97 |
| IR | 0.989 / 30.9 % | 0.984 / 20.1 % | 0.957 / 11.1 % | 0.958 / 15.6 % | 0.98 |
| low light | 0.993 / 38.1 % | 0.967 / 21.9 % | 0.883 / 11.4 % | 0.919 / 15.5 % | 0.96 |
| motion | 0.988 / 42.2 % | 0.986 / 34.9 % | 0.947 / 17.0 % | 0.977 / 36.5 % | 0.98 |

(recall / false blur; false blur counts every pixel blurred outside a labeled face's 35 % neighbourhood, and AVA
labels at most three faces per clip, so the absolute values are inflated equally in every column.)

Result, stated plainly: **the tracker does not earn its place.** Over a 112-configuration sweep (hold 2-8 frames
x dark floor 0.06-0.2; tracker hold 4-12 x spawn 0.06-0.2 x follow 0.06-0.1 x candidate confirmation 2/3/never; a
hold that lets weak boxes only extend recent ones) nothing beat the plain hold on recall per unit of false blur:
the best tracker at >= 0.95 recall on every variant averaged 22.0 % false blur at recall 0.951-0.977, the plain hold
23.4 % at 0.967-0.986. The tracker also costs about 2.8 ms of CPU per frame in Python against 0.03 ms for the hold
(the detector is 60 ms per 4K frame). What does cut false blur is the knob the tracker was meant to unlock: with a
hold in place the dark/IR floor can rise from 0.06 to 0.1, and a 6-frame hold is as good as 8. Together that is
about 30 % less false blur on average (33.1 % -> 23.4 % over the four variants) for -0.3, -0.5, -2.6 and -0.2
points of recall. Not lost for free: low light is the one that pays (0.993 -> 0.967).

What this changes in the gates: the single-frame photo gates were measured at dark floor 0.06 and are re-measured at
0.1, so `low_light` falls from 0.95 to **0.92**, `ir` from 0.99 to 0.98 and `wide_4k` from 0.96 to 0.95; the
real-video gates (`blur_min_video_recall_by_variant`, hold only) are 0.97 / 0.98 / 0.96 / 0.98 and are what the
exported clips actually get. A frame alone at the lower floor still scores 0.883 on dark video: the hold is
load-bearing, which is why `hold_frames` is validated config and tested.

Honest limits: 12 clips from movies (mostly close, well-lit faces at 360p), not a ceiling camera; the variants
are synthetic and independent per frame (real sensor noise is correlated); the set has one labeler's idea of a
face box. Re-measure on the store's own night clips before trusting 0.96 on low light.

Cost: a pickup clip is about 8 s at 15 fps = 120 frames, so about 7 s of one core per clip (2.4 s on 8 threads).
Clips wait for the segment to close anyway, so this is background work.

Fail closed (`blur.py`): a detector exception pixelates the whole frame; a clip where the detector failed on more
than 25 % of frames, or where the decoder delivered under 90 % of the expected frames, is dropped and retried
by the clips role (no unblurred file is ever left behind).

Gaps: these are photographs, not CCTV; the variants approximate it. Truly overhead faces (top of head), small
faces at 1280 px detection size (a 40 px face at 4K is 13 px) and real IR frames are untested. Next: label 200 frames from the store's cameras,
add them to the eval, and gate on that recall.
