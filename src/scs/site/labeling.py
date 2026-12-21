"""Auto-labels every clip and routes only uncertain, safety and audit clips to humans via Label Studio, so
labeling cost scales with model doubt instead of with footage.

Every manifest line gets a model label at export time. Labels at or above `labeling.auto_accept_min_conf`
are accepted into training data as they are. Below it (uncertain), or for any event type / kind in
`labeling.human_review_types` (safety: always, whatever the confidence), the label is marked
`pending_review` and the clip goes to the review queue. A deterministic `audit_sample_rate` share of
accepted clips is also queued for spot checks; they stay accepted, so auditing never blocks the flow.
Only the queue is exported to Label Studio; imported human labels are appended as new manifest lines,
which win because readers keep the last line per clip_id.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

from scs.site.config import StoreConfig

Reason = Literal["safety", "uncertain", "audit"]
Labeler = Callable[[dict], tuple[str | None, str | None, float]]  # manifest line -> (action, sku, confidence)
ACTIONS = ("pickup", "putback", "touch_only", "conceal", "none")
EVENT_ACTION = {"pickup_candidate": "pickup", "conceal_candidate": "conceal"}
SHELF_ACTION = {"pickup": "pickup", "put_back": "putback", "touch": "touch_only"}  # shelf.py type -> label
LABEL_CONFIG = f"""<View>
  <Header value="$reason"/>
  <Video name="video" value="$video"/>
  <Choices name="action" toName="video" choice="single" required="true">
    {"".join(f'<Choice value="{a}"/>' for a in ACTIONS)}
  </Choices>
  <Choices name="sku" toName="video" choice="single" value="$sku_options"/>
</View>"""


def event_labeler(rec: dict) -> tuple[str | None, str | None, float]:
    """The live model's own call: action from the event kind, SKU only when the shelf has one candidate."""
    skus = rec.get("sku_candidates") or []
    action = SHELF_ACTION.get(rec.get("action") or "") or EVENT_ACTION.get(
        rec.get("kind") or "", EVENT_ACTION.get(rec["event_type"]))
    return action, skus[0] if len(skus) == 1 else None, float(rec["confidence"])


def audited(clip_id: str, rate: float) -> bool:
    """Stable per-clip coin flip, so reruns and restarts sample the same clips."""
    return int(hashlib.sha256(clip_id.encode()).hexdigest()[:8], 16) / 2**32 < rate


def route(cfg: StoreConfig, rec: dict, confidence: float) -> Reason | None:
    lab = cfg.labeling
    if {rec["event_type"], rec.get("kind")} & set(lab.human_review_types):
        return "safety"
    if confidence < lab.auto_accept_min_conf:
        return "uncertain"
    return "audit" if audited(rec["clip_id"], lab.audit_sample_rate) else None


def auto_label(cfg: StoreConfig, rec: dict, labeler: Labeler = event_labeler,
               name: str = "auto:event-v1") -> tuple[dict, Reason | None]:
    """The manifest line with its model label, and why a human must see it (None: nobody)."""
    action, sku, conf = labeler(rec)
    reason = route(cfg, rec, conf)
    status = "pending_review" if reason in ("safety", "uncertain") else "accepted"
    label = {"action": action, "sku": sku, "labeler": name, "source": "auto", "confidence": conf,
             "status": status}
    return {**rec, "label": label}, reason


def queue_path(store_dir: Path) -> Path:
    return store_dir / "review" / "queue.jsonl"


def enqueue(store_dir: Path, rec: dict, reason: Reason) -> None:
    p = queue_path(store_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps({"clip_id": rec["clip_id"], "reason": reason, "t_queued": time.time()}) + "\n")


def read_queue(store_dir: Path) -> dict[str, Reason]:
    p = queue_path(store_dir)
    lines = p.read_text().splitlines() if p.is_file() else []
    return {(q := json.loads(line))["clip_id"]: q["reason"] for line in lines if line.strip()}


def _choice(value: str | None) -> list[dict]:
    return [{"value": {"choices": [value]}}] if value else []


def export_tasks(store_dir: Path, records: Iterable[dict],
                 clip_base: str = "/data/local-files/?d=") -> list[dict]:
    """Label Studio tasks for queued clips that no human has labeled yet, prefilled with the model's label."""
    queue = read_queue(store_dir)
    tasks = []
    for r in records:
        if r["clip_id"] not in queue or r["label"]["source"] != "auto":
            continue
        lab = r["label"]
        result = [{"from_name": name, "to_name": "video", "type": "choices", **c}
                  for name, v in (("action", lab["action"]), ("sku", lab["sku"])) for c in _choice(v)]
        tasks.append({
            "data": {"video": clip_base + r["clip"], "clip_id": r["clip_id"], "reason": queue[r["clip_id"]],
                     "event_offset_s": r["event_offset_s"], "end_offset_s": r["end_offset_s"],
                     "sku_options": [{"value": s} for s in r["sku_candidates"]]},
            "predictions": [{"model_version": lab["labeler"], "score": lab["confidence"], "result": result}],
        })
    return tasks


def human_labels(export: list[dict]) -> dict[str, dict]:
    """clip_id -> human label from a Label Studio JSON export (the last non-cancelled annotation per task)."""
    out = {}
    for task in export:
        done = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not done:
            continue
        a = done[-1]
        picked = {r["from_name"]: r["value"]["choices"][0] for r in a["result"] if r.get("type") == "choices"}
        reason = task["data"]["reason"]
        out[task["data"]["clip_id"]] = {
            "action": picked.get("action"), "sku": picked.get("sku"),
            "labeler": f"ls:{a.get('completed_by')}", "source": "audit" if reason == "audit" else "human",
            "confidence": None, "status": "accepted"}
    return out


def merge(records: Iterable[dict], labels: dict[str, dict]) -> list[dict]:
    """Manifest lines whose label a human replaced; append them and they win over the auto label."""
    return [{**r, "label": labels[r["clip_id"]]} for r in records if r["clip_id"] in labels]
