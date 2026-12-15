# never_cleared labels

What this does: never_cleared_v1.jsonl holds hand-made labels for the unclassified never_cleared events (flag
Interaction.emit_never_cleared on, 8 fresh MERL videos plus 27_1-38_1), so a suppressor is fitted and tested on judged
events, not on episode overlap.

One JSON object per event: video, zone, t_start, t_end (event times in the clip, seconds), label, evidence.
label is "yes" (a hand reaches the shelf or a product within the event), "no" (the shopper stands with the item at
the body and no arm reaches the shelf) or "unclear" (contact not visible at the overhead resolution). Labelled by one
person from five-frame contact sheets round each event; a second labeller is the next step before any threshold ships.

source is "never_cleared_event" (an event the flag emitted) or "mined_window" (a 2.4 s window of a stationary person at a bay, no MERL reach label within 0.5 s, not an emitted event).

# hand_boxes_v1

What this does: hand_boxes_v1.jsonl is the hand-box training signal for the eval-only contact classifier (eval/hand_contact.py), so a hand detector is fitted on judged boxes, not on frame-level reach labels.

One JSON object per 48x48 px box: video, k (frame), track (anonymous id), side (L or R wrist), cx, cy (box centre, px of the 920x680 frame), w, h, in_zone (centre inside the shelf band, y 0.30-0.50), label, source.
label is "hand" (a hand is inside or overlapping the box) or "not_hand" (the proposal missed: only forearm, shoe, shelf or clothing in the box).
source is "rtmpose_wrist_proposal_judged_by_eye": the box is the RTMPose wrist pushed 0.3 of the elbow-to-wrist length further out, and one person confirmed or rejected it on numbered tile sheets. Boxes were confirmed or rejected, not moved. A second labeller is not done.
Only MERL training videos are used (1_1, 2_1, 3_1, 5_1, 6_1, 7_1, 9_1, 10_1, 11_1, 14_1, 15_1, 16_1); no never_cleared event video appears here.
