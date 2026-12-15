# never_cleared labels

What this does: never_cleared_v1.jsonl holds hand-made labels for the unclassified never_cleared events (flag
Interaction.emit_never_cleared on, 8 fresh MERL videos plus 27_1-38_1), so a suppressor is fitted and tested on judged
events, not on episode overlap.

One JSON object per event: video, zone, t_start, t_end (event times in the clip, seconds), label, evidence.
label is "yes" (a hand reaches the shelf or a product within the event), "no" (the shopper stands with the item at
the body and no arm reaches the shelf) or "unclear" (contact not visible at the overhead resolution). Labelled by one
person from five-frame contact sheets round each event; a second labeller is the next step before any threshold ships.

source is "never_cleared_event" (an event the flag emitted) or "mined_window" (a 2.4 s window of a stationary person at a bay, no MERL reach label within 0.5 s, not an emitted event).
