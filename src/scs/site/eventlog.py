"""SQLite event log and clip-job outbox shared by a store's roles, so no pickup candidate is ever
left without the clip that makes it labelable.

The live role writes an event and its clip job in one transaction, so a crash can't separate
them. Event ids are deterministic (`scs.site.interaction`), so re-processing after a restart is
idempotent (`INSERT OR IGNORE`). WAL mode lets the status page read while the live role writes.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from scs.contracts import Event

PEOPLE_KEEP_S = 86400.0  # a clip is exported within minutes; a day covers a long outage
SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  event_id TEXT PRIMARY KEY, ts REAL NOT NULL, camera_id TEXT NOT NULL, type TEXT NOT NULL,
  zone_id TEXT, track_id INTEGER, json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE TABLE IF NOT EXISTS clips (
  event_id TEXT PRIMARY KEY REFERENCES events(event_id), camera_id TEXT NOT NULL,
  t0 REAL NOT NULL, t1 REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
  path TEXT, attempts INTEGER NOT NULL DEFAULT 0, error TEXT, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS clips_status ON clips(status, t1);
CREATE TABLE IF NOT EXISTS people (
  camera_id TEXT NOT NULL, ts REAL NOT NULL, w INTEGER NOT NULL, h INTEGER NOT NULL, boxes TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS people_cam_ts ON people(camera_id, ts);
CREATE TABLE IF NOT EXISTS shelf_totals (type TEXT PRIMARY KEY, n INTEGER NOT NULL);
"""


@dataclass(frozen=True)
class ClipJob:
    event_id: str
    camera_id: str
    t0: float
    t1: float
    attempts: int


class EventLog:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        fresh = not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='shelf_totals'").fetchone()
        self.db.executescript(SCHEMA)
        if fresh:  # an older log: start the totals from the shelf events it still holds
            self.db.execute("INSERT INTO shelf_totals SELECT json_extract(json, '$.data.action') AS a, "
                            "COUNT(*) FROM events WHERE a IS NOT NULL GROUP BY a")
        self.people_writes = 0

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def add(self, events: Iterable[Event], clip_windows: dict[str, tuple[float, float]] | None = None) -> int:
        """Insert events and their clip jobs (keyed by event_id) atomically; returns how many were new."""
        clip_windows = clip_windows or {}
        now, new = time.time(), 0
        with self.tx() as db:
            for e in events:
                cur = db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?)",
                                 (e.event_id, e.ts, e.camera_id, e.type.value, e.zone_id, e.track_id,
                                  e.model_dump_json()))
                new += cur.rowcount
                if cur.rowcount and (action := e.data.get("action")):
                    db.execute("INSERT INTO shelf_totals VALUES (?, 1) "
                               "ON CONFLICT(type) DO UPDATE SET n = n + 1", (action,))
                if e.event_id in clip_windows:
                    t0, t1 = clip_windows[e.event_id]
                    db.execute("INSERT OR IGNORE INTO clips(event_id, camera_id, t0, t1, updated) "
                               "VALUES (?,?,?,?,?)", (e.event_id, e.camera_id, t0, t1, now))
        return new

    def add_people(self, camera_id: str, ts: float, w: int, h: int, boxes: list[tuple[float, ...]]) -> None:
        """Person boxes (x1 y1 x2 y2, main-stream pixels) from one analysed frame, anonymous and kept
        PEOPLE_KEEP_S, so clip export can blur heads without a second detection."""
        self.db.execute("INSERT INTO people VALUES (?,?,?,?,?)", (camera_id, ts, w, h, json.dumps(boxes)))
        self.people_writes += 1
        if self.people_writes % 500 == 0:
            self.db.execute("DELETE FROM people WHERE ts < ?", (ts - PEOPLE_KEEP_S,))

    def people_between(self, camera_id: str, t0: float, t1: float) -> list[tuple[float, int, int, list]]:
        rows = self.db.execute("SELECT ts, w, h, boxes FROM people WHERE camera_id=? AND ts BETWEEN ? AND ?",
                               (camera_id, t0, t1)).fetchall()
        return [(ts, w, h, json.loads(b)) for ts, w, h, b in rows]

    def event(self, event_id: str) -> Event:
        row = self.db.execute("SELECT json FROM events WHERE event_id=?", (event_id,)).fetchone()
        if row is None:
            raise KeyError(event_id)
        return Event.model_validate_json(row[0])

    def due_clips(self, footage_until: float, max_attempts: int = 5) -> list[ClipJob]:
        """Pending jobs whose post-roll is on disk (t1 <= footage_until), oldest first."""
        rows = self.db.execute("SELECT event_id, camera_id, t0, t1, attempts FROM clips "
                               "WHERE status='pending' AND t1 <= ? AND attempts < ? ORDER BY t1",
                               (footage_until, max_attempts))
        return [ClipJob(*r) for r in rows]

    def clip_attempt(self, event_id: str) -> None:
        self.db.execute("UPDATE clips SET attempts=attempts+1, updated=? WHERE event_id=?",
                        (time.time(), event_id))

    def clip_done(self, event_id: str, path: Path) -> None:
        self.db.execute("UPDATE clips SET status='done', path=?, error=NULL, updated=? WHERE event_id=?",
                        (str(path), time.time(), event_id))

    def clip_failed(self, event_id: str, error: str, final: bool) -> None:
        self.db.execute("UPDATE clips SET status=?, error=?, updated=? WHERE event_id=?",
                        ("failed" if final else "pending", error[:500], time.time(), event_id))

    def clip_quarantined(self, event_id: str, reason: str, path: Path) -> None:
        """A face survived the blur: the clip sits in quarantine for good and is never retried or uploaded."""
        self.db.execute("UPDATE clips SET status='quarantined', error=?, path=?, updated=? WHERE event_id=?",
                        (reason[:500], str(path), time.time(), event_id))

    def shelf_counts(self) -> dict[str, int]:
        """Classified shelf events (pickup, put_back, touch) ever logged, by type: a running total that
        pruning old events does not lower, so the Prometheus counter never looks reset."""
        return dict(self.db.execute("SELECT type, n FROM shelf_totals").fetchall())

    def clip_counts(self) -> dict[str, int]:
        return dict(self.db.execute("SELECT status, COUNT(*) FROM clips GROUP BY status").fetchall())

    def per_hour(self, since: float) -> list[dict]:
        """Event counts per UTC hour and type since `since` (the dashboard's events per hour)."""
        rows = self.db.execute("SELECT CAST(ts / 3600 AS INTEGER) * 3600 AS h, type, COUNT(*) FROM events "
                               "WHERE ts >= ? GROUP BY h, type ORDER BY h", (since,))
        return [{"hour": h, "type": t, "count": n} for h, t, n in rows]

    def per_camera(self, since: float) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for cam, typ, n in self.db.execute("SELECT camera_id, type, COUNT(*) FROM events WHERE ts >= ? "
                                           "GROUP BY camera_id, type", (since,)):
            out.setdefault(cam, {})[typ] = n
        return out

    def prune(self, events_before: float) -> int:
        """Delete events and their clip rows older than the cutoff; clip files are the sweeper's job."""
        with self.tx() as db:
            db.execute("DELETE FROM clips WHERE event_id IN (SELECT event_id FROM events WHERE ts < ?)",
                       (events_before,))
            return db.execute("DELETE FROM events WHERE ts < ?", (events_before,)).rowcount

    def close(self) -> None:
        self.db.close()
