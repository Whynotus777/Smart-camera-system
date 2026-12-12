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

Cost: a pickup clip is about 8 s at 15 fps = 120 frames, so about 7 s of one core per clip (2.4 s on 8 threads).
Clips wait for the segment to close anyway, so this is background work.

Fail closed (`blur.py`): a detector exception pixelates the whole frame; a clip where the detector failed on more
than 25 % of frames, or where the decoder delivered under 90 % of the expected frames, is dropped and retried
by the clips role (no unblurred file is ever left behind).

Gaps: these are photographs, not overhead 4K CCTV. Faces seen from above, small faces at 1280 px detection size
(a 40 px face at 4K is 13 px) and night IR frames are untested. Next: label 200 frames from the store's cameras,
add them to the eval, and gate on that recall.
