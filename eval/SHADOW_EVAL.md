# Shadow and gate evaluation: pinned definitions

What this file does: fixes the words "gate number" and "touched" so a number quoted in one round means the same in the next.

## The main-gate number ("943/2")

Run `r65/cells.py` for seeds 7, 11, 13 and 17, each at the base and half frame rate, on the `overhead` and `overhead_linger`
scenes. Every cell line is `<seed> <rate> <scene> pi=<n>:<precision>/<recall> pu=... to=...` (pickup, put_back, touch).

- predictions `n` = events with an action. Events with `action=None` (flushed at the end of the stream) are not counted.
- true positives = sum over all 48 action counts of `round(n * precision)`.
- false positives = predictions - true positives.
- 943/2 is true/false positives out of 945 predictions. Recall is not part of it.

`python eval/gate_totals.py g*_cells_*.log` prints it. The oracle gate (171/20) and two-shopper gate (165/59) are the
`tp`/`fp` lines of `shelf_eval_wrist` (sigma 4 and none), 240 truth events each.

## "Touched" (MERL episodes)

An episode (Reach, Retract and Hand-In intervals merged at gaps of 1.0 s) is *touched* by a stream when at least one
typed event of that stream, of any action and including `action=None` unclassified ones, has its interval
`[ts, t_end]` overlap the episode widened by the 0.5 s slack. Reported per stream (production, pose wrist, either)
and per flag setting. An event is *on an episode* by the same overlap rule; the stricter *starts in an episode*
(its `ts` inside the widened episode) is reported next to it, because a long never_cleared event overlaps by length alone.

## never_cleared events (\`Interaction.emit_never_cleared\`, off by default)

A reach whose zone never cleared goes out with \`action=None\` and \`unclassified="never_cleared"\`, counted as
\`never_cleared_emitted\`. Gates take \`--never-cleared\` (\`shelf_eval_wrist\`) so a flag-on number exists; unclassified events are
never scored, so the flag-on gate numbers equal the flag-off ones and the count is reported beside them.

On the 52 MERL episodes (8 videos) the 35 new production events overlap an episode 32 times and start inside one 30
times. A stationary-body rule (suppress when the person box moved less than T of its width and no confident pose wrist
was in the zone) was measured and rejected: confident wrists are in the zone for almost no new event, real ones included,
so the rule reduces to "box stationary", which removes real events first (T=0.1 removes 8 events, all on an episode, none
of the off-episode ones; T=0.2 drops untouched-episode coverage from 5 to 3). Box movement and wrist-to-zone distance
overlap between the 30_2 standing-shopper events and real ones, so neither separates them.

### never_cleared suppressors, measured on the 35 new production events (3 false, 32 real; 8 untouched episodes, 5 covered)

Suppress when the evidence is below the threshold (missing evidence counts as none). "false" = of the 3 off-episode events.

| Evidence | Threshold | Suppressed | False / real | Untouched covered (overlap, start-in) |
|---|---|---|---|---|
| peak zone motion (frames with |diff| > 25, share of zone, event +-0.4 s) | < 0.05 | 1 | 0 / 1 | 5, 5 |
| same | < 0.08 | 7 | 1 / 6 | 5, 4 |
| mean zone motion | < 0.03 | 6 | 0 / 6 | 5, 5 |
| wrist approach (start-third median distance minus minimum, zone fractions) | < 0.005 | 24 | 2 / 22 | 3, 3 |
| same | < 0.01 | 27 | 3 / 24 | 3, 3 |

The 3 false events (30_2 at 33.8 s, 41.6 s, 42.0 s) have peak motion 0.05-0.10 and mean 0.03-0.04, inside the real events'
range (0.05-0.41, 0.02-0.20). Neither motion nor wrist approach separates them; no suppressor was added.

### Labelled never_cleared events (eval/labels/never_cleared_v1.jsonl): 81 events, 53 yes, 17 no, 11 unclear

Zone-motion, person-box movement, event length and wrist features were swept on the labelled set. Single features do not
separate (AUC of no-below-yes: mean zone motion 0.72, peak 0.68, box movement 0.67; wrist approach 0.44). With at most one real
event lost, the best single cut suppresses 4 of 17 no (more than 10 confident wrist samples) and the best pair, found by search
over the 70 judged events, suppresses 8 of 17 (peak motion < 0.105 and length > 1.6 s). That pair is fitted in-sample and is left
out of the code.

### Real hand detector as a contact signal (round 95)

HandDetector (the SVM fitted on synthetic overhead scenes, frames scaled to 640 px wide, up to 6 frames per event, searched in the
event's person box) on the 81 labelled events. Features: best hand score; best hand score within 0.06 of the zone; share of
frames with a hand that near the zone; nearest hand to the zone. AUC of no-below-yes: best score 0.67, near score 0.56, near share 0.58,
nearest distance 0.40. No cut suppresses a false event while losing at most one real one, so it does not separate; no code change.
The detector was fitted on synthetic scenes and has never seen MERL footage, so a detector fitted on MERL-like crops is the fair retest.

### False-case pool

17 false events from the flag-on replay plus 13 mined windows (source "mined_window"): 2.4 s windows of a stationary person at a bay
with no MERL reach label within 0.5 s, each checked on a five-frame sheet, all no contact. 30 false cases in all; the 13 windows are
not events the flag emits, so measure a suppressor on the 17 events and use the windows only for false-positive counts.

### Out-of-sample checks (round 96)

Leave-one-video-out on the 17 no and 53 yes events (eval/never_cleared_lovo.py, features from the zone-motion sweep): fitting
"peak motion < T1 and event length > T2" without the held-out video removes 3 of 17 no and loses 1 of 53 yes when training
allows no yes losses, and removes 7 of 17 no and loses 4 of 53 yes when it allows one. In-sample the same family looked like
8 of 17 for 1 of 53. Out of sample it costs more real events than it gains, so it is not wired in.

A reach-in-progress classifier fitted on MERL train videos 1_1-18_1 (none an event video; HOG of the shelf strip, linear SVM,
frames inside Reach, Retract and Hand-In labels as positives, frames with no label within 1 s as negatives) scored the 81 events:
AUC of no-below-yes 0.50 (max score), 0.45 (mean), 0.48 (share of frames above 0), train accuracy 0.62. A variant with a foreground
mask and person-present negatives gave 0.61, 0.60 and 0.59 with train accuracy 0.57. Neither has a cut that removes a no event
while losing at most one yes. The labels mark the whole episode (including holding an item at the shelf) and carry no bay, so
the classifier learns "a person is at the shelf", which is true of every never_cleared event. Hand or wrist boxes on MERL frames
are the missing training signal.

### Hand-box contact classifier (round 97)

Training signal: eval/labels/hand_boxes_v1.jsonl, 192 48 px boxes on 12 MERL training videos (1_1, 2_1, 3_1, 5_1, 6_1, 7_1, 9_1, 10_1, 11_1, 14_1, 15_1, 16_1; no event video), RTMPose wrist proposals judged by eye on numbered tile sheets: 148 hand, 44 not_hand. Boxes were confirmed or rejected, not moved.
Classifier (eval/hand_contact.py): HOG on the 48 px window, linear SVM. Negatives are the 44 rejected boxes plus 2 random windows per person box per labelled frame far from any wrist (532 windows: 148 hand, 384 not).
Train accuracy 0.77; held-out-video accuracy (4 folds of 3 videos) 0.71, 0.74, 0.66, 0.65, mean 0.69.
Event signal: the best hand score over a 24 px grid inside the event zone and inside a person box, over the event frames +-0.4 s. On the 81 labelled never_cleared events (53 yes, 17 no, 11 unclear), AUC of no-below-yes and the best cut losing at most 1 yes:

| score | AUC | cut that loses <= 1 yes | no removed | yes lost |
|---|---|---|---|---|
| max over frames | 0.45 | < -0.099 | 0 of 17 | 0 of 53 |
| mean over frames | 0.46 | < -5.176 | 1 of 17 | 0 of 53 |
| share of frames above 0 | 0.56 | < 0.409 | 3 of 17 | 1 of 53 |

Nothing separates; the detector is too weak at 0.69 held-out accuracy (192 boxes, one labeller) and a hand in the zone is equally present on no events, where the shopper holds the item at the shelf face. Not wired into emit_never_cleared.

### Wrist-trajectory features, held-out by video (round 98)

Correction first: the local wrist features used in rounds 92-96 (feat92*.py, sup94.py: wrist approach, nearest-wrist distance, "no confident wrist in the zone") read cached keypoint indices 9 and 10. The cache holds COCO 5..16, so the wrists are indices 4 and 5 (elbows 2 and 3) and 9 and 10 were a knee and an ankle. Production code is unaffected (it builds poses with the right layout, and hand_beyond already used 4 and 5). Everything wrist-based below is recomputed with the right indices (eval/never_cleared_traj.py).

Per event, over the event frames +-0.4 s, the wrist nearest the zone each frame (confidence >= 0.3, 0.2 s steps): distance-to-zone curve (dmin, dmean), share of frames and longest run inside the zone (inside, dwell_s), approach and retreat depth (first and last third median minus the minimum) and their minimum (valley), median and max wrist speed (frame heights per second), reach (wrist distance from the body-box centre over box width), number of wrist frames. 80 of 81 events have a confident wrist.
AUC is P(no scores below yes), 0.5 is chance, below 0.5 means no events score higher. The cut columns are leave-one-video-out: direction and cut fitted without the video, at most 1 yes lost in training, counts pooled over the held-out videos (17 no, 53 yes).

| feature | AUC | no removed (of 17) | yes lost (of 53) |
|---|---|---|---|
| dmin | 0.49 | 0 | 3 |
| dmean | 0.44 | 0 | 2 |
| inside | 0.52 | 0 | 0 |
| dwell_s | 0.46 | 0 | 2 |
| approach | 0.53 | 1 | 2 |
| retreat | 0.40 | 0 | 1 |
| valley | 0.49 | 0 | 0 |
| vmed | 0.75 | 0 | 2 |
| vmax | 0.59 | 0 | 2 |
| reach | 0.58 | 0 | 0 |
| n_wrist | 0.30 | 0 | 3 |

All eleven features together in a leave-one-video-out logistic regression: AUC 0.67, and no cut on its held-out scores removes a no event while losing at most 1 yes.
The only feature with a visible gap is median wrist speed (AUC 0.75, medians yes 0.052 and no 0.023): real reaches move the wrist faster. But the slowest events include yes events below the slowest no events, so no cut that loses at most 1 yes removes any no event, in or out of sample. The best in-sample pair (vmax > 0.22 and n_wrist > 17, 6 of 17 no for 1 of 53 yes) came out of a search over about 10 000 cut pairs on 17 no events and is not checked out of sample.
The Round 92 rejection of the stationary-body rule stands with the right indices: no wrist inside the zone for the whole event is true of 17 of 53 yes and 5 of 17 no (and 6 of 11 unclear).
Nothing is wired into emit_never_cleared.

### Never-cleared labelling queue (round 99)

Every reach production drops as never_cleared (flag off) or emits unclassified (flag on) is also offered to a read-only observer (ShelfChange.on_never_cleared, wired in LiveService when Interaction.queue_never_cleared is true, the default). It appends one line to <store_dir>/labelling/never_cleared/<camera>/queue.jsonl:
event_id, camera, zone, ts, t_end, track (anonymous id), duration_s, peak_zone_motion (largest share of zone pixels moving between consecutive crops of the busy zone, delta over 25 grey levels), median_wrist_speed (frame shares per second of the track's pose wrist over the event; null unless shadow_wrists is on), thumbnail and label (null, to be filled by a human with yes, no or unclear).
The thumbnail is the zone crop with the head box of every person in the frame pixelated (the clip blur's head box and pad), written under a dot name and renamed once complete. No thumbnail is written when privacy.blur_faces_on_export is off or no person box is known: the line then carries features only (fail closed). The queue stops at 500 lines per camera, a write that fails is logged and the observer is switched off, and nothing it does changes an emitted event.
Replayed through LiveService on the 8 fresh MERL videos with the flag off, the 8 production hashes are unchanged (40_1 877d5f6f53f2ccd0, 28_3 df14eedc424582fe, 41_1 1b803c05350fc65f, 39_1 3694cc2725383fd6, 41_2 37960a22ba599443, 28_2 8461eb6e86249746, 30_2 29a55adf427541f0, 32_2 acb40bc227c24ae0), and the queue collects 35 production never_cleared candidates over those 8 videos (4, 6, 2, 0, 2, 7, 10 and 4 in the order above), 27 of them with a wrist speed (the shadow-wrist run).
Labelling: read queue.jsonl with the thumbnails, set label, and refit with eval/never_cleared_traj.py (vmed is the one feature with signal, AUC 0.75) and the peak-and-duration pair in eval/never_cleared_lovo.py once 30 or more real no events are in.
