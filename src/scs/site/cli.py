"""`python -m scs.site`: one command line for installing, checking and running a store, so the same
binary serves every store and every role and only the config path changes.

    validate CONFIG                  schema + profiles + secrets + zones
    discover [--cidr 10.20.0.0/24]   ONVIF WS-Discovery (+ RTSP port scan)
    health CONFIG [--json]           per-camera resolution / fps / keyframes / first-frame latency
    preview CONFIG --out DIR         stills with zones drawn, for redrawing polygons on site
    budget CONFIG [--gpu rtx4070]    GPU / VRAM / disk estimate for this camera plan
    run {record,live,clips,retention,status,upload,standby} CONFIG
    sweep CONFIG                     one retention pass now
    label-export CONFIG --out FILE   review-queue clips as Label Studio tasks (+ FILE.xml labeling config)
    label-import CONFIG EXPORT       merge a Label Studio JSON export back over the auto labels
    camera-config CONFIG [--apply]   compare cameras with the YAML over ONVIF; --apply pushes the differences
    commission CONFIG                install-day checks end to end; exit 0 pass, 1 fail, 2 refused
    fetch-models [--pose]            download the pinned face, person (and RTMPose) models, sha256 checked
    fleet FLEET_CONFIG               central monitor: alert on cameras down > 1 min, disks > 85 %

Each `run` role is its own process (Docker service or systemd unit) so a crash in one never
stops recording. SIGTERM/SIGINT set a stop event; every role exits cleanly from it.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import threading
import time
from pathlib import Path

from scs.site.config import StoreConfig, check

ROLES = {
    "record": "recorder",
    "live": "live",
    "clips": "clips",
    "retention": "retention",
    "status": "status",
    "upload": "upload",
    "standby": "standby",
}


def _say(msg: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), msg, flush=True)


def cmd_validate(a: argparse.Namespace) -> int:
    cfg = StoreConfig.load(a.config)
    issues = check(cfg)
    for i in issues:
        print("!", i)
    for c in cfg.cameras:
        shelves = [z.id for z in c.zones if z.type in cfg.interaction.zone_types]
        print(
            f"  {c.camera_id}: zones v{c.zones_version}, shelf zones {', '.join(shelves) or '-'}, "
            f"reach by {'pose' if c.pose else 'person box + motion'}"
        )
    pose = sum(c.pose for c in cfg.cameras)
    print(
        f"{cfg.site_id}: {len(cfg.cameras)} cameras ({pose} with pose), data in {cfg.store_dir}, "
        f"{'OK' if not issues else f'{len(issues)} issue(s)'}"
    )
    return int(bool(issues))


def cmd_discover(a: argparse.Namespace) -> int:
    from scs.site.onboard import discover_onvif, scan_rtsp

    for f in discover_onvif(a.timeout):
        print(f"onvif  {f.host:15} {f.hardware or '-':20} {f.name or '-':20} {' '.join(f.xaddrs)}")
    for h in scan_rtsp(a.cidr) if a.cidr else []:
        print(f"rtsp   {h}")
    return 0


def cmd_health(a: argparse.Namespace) -> int:
    from scs.site.onboard import check_store, health_json, health_table

    rows = check_store(StoreConfig.load(a.config), a.seconds)
    print(health_json(rows) if a.json else health_table(rows))
    return int(not all(h.ok for h in rows))


def cmd_preview(a: argparse.Namespace) -> int:
    from scs.site.onboard import preview

    for p in preview(StoreConfig.load(a.config), Path(a.out), a.camera or None):
        print(p)
    return 0


def cmd_budget(a: argparse.Namespace) -> int:
    from scs.site.budget import estimate, report

    b = estimate(StoreConfig.load(a.config), a.gpu)
    print(report(b))
    return int(b.verdict == "over")


def cmd_sweep(a: argparse.Namespace) -> int:
    from scs.site.eventlog import EventLog
    from scs.site.retention import sweep

    cfg = StoreConfig.load(a.config)
    print(sweep(cfg, time.time(), log=EventLog(cfg.store_dir / "db" / "events.sqlite")))
    return 0


def cmd_label_export(a: argparse.Namespace) -> int:
    import json

    from scs.site.clips import read_manifest
    from scs.site.labeling import LABEL_CONFIG, export_tasks

    cfg = StoreConfig.load(a.config)
    tasks = export_tasks(cfg.store_dir, read_manifest(cfg.store_dir.glob("manifests/*.jsonl")), a.clip_base)
    out = Path(a.out)
    out.write_text(json.dumps(tasks, indent=1))
    out.with_suffix(".xml").write_text(LABEL_CONFIG)
    print(f"{len(tasks)} task(s) -> {out}")
    return 0


def cmd_label_import(a: argparse.Namespace) -> int:
    import json

    from scs.site.clips import append_manifest, manifest_path, read_manifest
    from scs.site.labeling import human_labels, merge

    cfg = StoreConfig.load(a.config)
    merged = merge(
        read_manifest(cfg.store_dir.glob("manifests/*.jsonl")),
        human_labels(json.loads(Path(a.export).read_text())),
    )
    for r in merged:
        append_manifest(manifest_path(cfg.store_dir, r["t_event"]), r)
    print(f"merged {len(merged)} human label(s)")
    return 0


def cmd_camera_config(a: argparse.Namespace) -> int:
    from scs.site.camconfig import sync

    outcomes = sync(StoreConfig.load(a.config), a.apply, set(a.camera or []))
    for o in outcomes:
        shown = o.remaining if o.applied else o.drift
        detail = o.error or ", ".join(f"{k} {have}->{want}" for k, (have, want) in shown.items())
        state = "error" if o.error else "DRIFT" if not o.ok else "fixed" if o.applied else "ok"
        print(f"{o.camera_id:8} {state:6} {detail}")
    return int(not all(o.ok for o in outcomes))


def cmd_fetch_models(args: argparse.Namespace) -> int:
    from scs.site.blur import fetch_model
    from scs.site.blur_people import fetch_person_model

    if args.pose:
        from scs.perception.pose_rtmpose import fetch_model as fetch_pose_model

        print(fetch_pose_model())
    if not args.face_only:  # the record-only standby image exports no clips and skips the 41 MB person model
        print(fetch_person_model())
    print(fetch_model())
    return 0


def cmd_fleet(a: argparse.Namespace) -> int:
    from scs.site.fleet import FleetConfig, run

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    cfg = FleetConfig.load(a.config)
    if a.summary_out:
        cfg = cfg.model_copy(update={"summary_path": Path(a.summary_out)})
    run(cfg, stop)
    return 0


def cmd_commission(a: argparse.Namespace) -> int:
    from scs.site.commission import commission, summary

    try:
        cfg = StoreConfig.load(a.config)
    except Exception as ex:  # noqa: BLE001 (an unreadable config is a refusal, not a crash)
        print(f"COMMISSION REFUSED: {a.config}: {type(ex).__name__}: {ex}")
        return 2
    code, rep, path = commission(cfg)
    print(summary(rep, path))
    return code


def cmd_run(a: argparse.Namespace) -> int:
    import importlib

    cfg = StoreConfig.load(a.config)
    if cfg.ha.mode == "standby" and a.role in ("record", "live"):  # only the standby role opens cameras
        print(f"{a.role} does not run on a standby box: the standby role records when the primary is down")
        return 2
    if cfg.ha.mode == "primary" and a.role == "standby":
        print("ha.mode is primary: set ha.mode standby and ha.peer_url in this box's config")
        return 2
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    importlib.import_module(f"scs.site.{ROLES[a.role]}").run(cfg, stop, _say)
    return 0


def cmd_queue(a: argparse.Namespace) -> int:
    import json

    from scs.site import queue_review as qr

    store = StoreConfig.load(a.config).store_dir
    if a.action == "status":
        print(json.dumps(qr.summary(store)))
    elif a.action == "list":
        for i, r in enumerate(r for r in qr.rows(store) if r["label"] is None):
            print(
                i, r["event_id"], r["camera"], r["zone"], r["ts"], "thumb" if r["thumbnail"] else "no-thumb"
            )
    elif a.action == "sheet":
        opened = [r for r in qr.rows(store) if r["label"] is None]
        print(f"{qr.sheet(opened, Path(a.out))} tile(s) -> {a.out}")
    elif a.action == "label":
        if a.event_id is None or a.label is None:
            print("usage: queue label <config> <event_id> <yes|no|unclear>")
            return 2
        try:
            qr.label(store, a.event_id, a.label)
        except (ValueError, KeyError) as e:
            print(e.args[0])
            return 2
        print(f"{a.event_id} {a.label}")
    else:
        print(json.dumps(qr.export(store, Path(a.out))))
    return 0


def cmd_preflight(a: argparse.Namespace) -> int:
    import json

    from scs.site.preflight import preflight

    rep = preflight([Path(c) for c in a.config])
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    for s in rep["stores"]:
        print(f"{s.get('site_id', s['config'])}: {s['result']}")
        for c in s["checks"]:
            print(f"  {c['check']:16s} {c['result']:4s} {c['detail']}")
    if rep["duplicate_site_ids"]:
        print(f"duplicate site_id across stores: {', '.join(rep['duplicate_site_ids'])}")
    return 0 if rep["passed"] else 1


def cmd_watchdog(a: argparse.Namespace) -> int:
    import json

    from scs.site.watchdog import table, watchdog

    rep = watchdog([Path(c) for c in a.config])
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(table(rep))
    return 1 if rep["critical"] else 0


def cmd_fleet_summary(a: argparse.Namespace) -> int:
    import json

    from scs.site import fleet_summary
    from scs.site.fleet import FleetConfig, http_json

    rep = fleet_summary.scrape(FleetConfig.load(a.config).stores, http_json)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(fleet_summary.table(rep))
    return 1 if fleet_summary.critical(rep) else 0


def cmd_fleet_serve(a: argparse.Namespace) -> int:
    from scs.site.fleet import FleetConfig
    from scs.site.fleet_view import serve

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    srv = serve(FleetConfig.load(a.config), stop, a.host, a.port, a.snapshot, a.stale_after)
    print(f"fleet view on http://{a.host}:{srv.server_address[1]}/fleet", flush=True)
    stop.wait()
    return 0


def cmd_fleet_status(a: argparse.Namespace) -> int:
    from scs.site import fleet_status

    if a.max_age is not None and not (math.isfinite(a.max_age) and a.max_age > 0):
        print("fleet-status: --max-age must be a positive number of seconds")
        return 2
    rep = fleet_status.fleet_status(a.config, a.store, a.max_age)
    print(fleet_status.as_json(rep) if a.json else fleet_status.render(rep))
    return fleet_status.exit_code(rep)


def cmd_fleet_preflight(a: argparse.Namespace) -> int:
    import json

    from scs.site.fleet_preflight import fleet_preflight

    rep = fleet_preflight(a.config, a.live)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    flagged = bool(rep["alerts"] or rep["privacy_breach"])  # a persisted privacy breach counts like an alert
    ok = rep["passed"] and not (a.fail_on_alerts and flagged)
    if a.json:
        print(json.dumps(rep, indent=1))
        return 0 if ok else 1
    for c in rep["checks"]:
        print(f"  {c['check']:20s} {c['result']:4s} {c['detail']}")
    alerts = rep["alerts"]
    if rep["alerts_source"] == "none":
        origin = " (from none: no persisted snapshot or state)"
    else:
        fresh = "stale" if rep["snapshot_stale"] else "fresh"
        origin = f" (from {rep['alerts_source']}, age {rep['snapshot_age_s']:.0f}s, {fresh})"
    print(f"  {'alerts':20s} {len(alerts)} active{origin}" + (":" if alerts else ""))
    for al in alerts:
        print(f"    ! {al.get('store_id')}: {al.get('key')} still active")
    if rep["privacy_breach"]:
        print(f"  {'privacy':20s} breach: " + ", ".join(map(str, rep["privacy_breach"])))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scs.site", description="Store deployment kit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("validate", cmd_validate),
        ("health", cmd_health),
        ("preview", cmd_preview),
        ("budget", cmd_budget),
        ("sweep", cmd_sweep),
    ):
        p = sub.add_parser(name)
        p.add_argument("config")
        p.set_defaults(fn=fn)
        if name == "health":
            p.add_argument("--seconds", type=float, default=5.0)
            p.add_argument("--json", action="store_true")
        if name == "preview":
            p.add_argument("--out", required=True)
            p.add_argument("--camera", action="append", help="repeatable; default all")
        if name == "budget":
            p.add_argument("--gpu", help="override the config's gpu: a key of scs.site.budget.GPUS")
    d = sub.add_parser("discover")
    d.add_argument("--cidr", help="also scan this subnet for an open RTSP port, e.g. 10.20.0.0/24")
    d.add_argument("--timeout", type=float, default=3.0)
    d.set_defaults(fn=cmd_discover)
    le = sub.add_parser("label-export")
    le.add_argument("config")
    le.add_argument("--out", required=True)
    le.add_argument("--clip-base", default="/data/local-files/?d=", help="clip URL prefix in Label Studio")
    le.set_defaults(fn=cmd_label_export)
    li = sub.add_parser("label-import")
    li.add_argument("config")
    li.add_argument("export")
    li.set_defaults(fn=cmd_label_import)
    cc = sub.add_parser("camera-config")
    cc.add_argument("config")
    cc.add_argument("--apply", action="store_true", help="write the differences, then re-read to verify")
    cc.add_argument("--camera", action="append", help="repeatable; default all with an onvif_host")
    cc.set_defaults(fn=cmd_camera_config)
    fm = sub.add_parser("fetch-models")
    fm.add_argument("--face-only", action="store_true", help="skip the person detector (record-only images)")
    fm.add_argument("--pose", action="store_true", help="also the RTMPose-m ONNX (a 50 MB zip)")
    fm.set_defaults(fn=cmd_fetch_models)
    cm = sub.add_parser("commission")
    cm.add_argument("config")
    cm.set_defaults(fn=cmd_commission)
    fl = sub.add_parser("fleet")
    fl.add_argument("config")
    fl.add_argument("--summary-out", help="write each poll's summary JSON here (overrides summary_path)")
    fl.set_defaults(fn=cmd_fleet)
    r = sub.add_parser("run")
    r.add_argument("role", choices=list(ROLES))
    r.add_argument("config")
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("queue", help="review the never_cleared labelling queue")
    q.add_argument("action", choices=["status", "list", "sheet", "label", "export"])
    q.add_argument("config")
    q.add_argument("event_id", nargs="?", help="label: the candidate")
    q.add_argument("label", nargs="?", help="label: yes, no or unclear")
    q.add_argument("--out", default="queue_sheet.png", help="sheet or export: output file")
    q.set_defaults(fn=cmd_queue)
    pf = sub.add_parser("preflight", help="offline check of one or more store configs")
    pf.add_argument("config", nargs="+")
    pf.add_argument("--out", help="write the versioned JSON report here")
    pf.set_defaults(fn=cmd_preflight)
    wd = sub.add_parser("watchdog", help="operational health of one or more deployed stores")
    wd.add_argument("config", nargs="+")
    wd.add_argument("--out", help="write the versioned JSON report here")
    wd.set_defaults(fn=cmd_watchdog)
    fs = sub.add_parser(
        "fleet-summary", help="scrape every store once and print the queue and privacy summary"
    )
    fs.add_argument("config")
    fs.add_argument("--out", help="write the scs.fleet_summary/1 JSON here")
    fs.set_defaults(fn=cmd_fleet_summary)
    fv = sub.add_parser("fleet-serve", help="read-only fleet dashboard: /fleet page and /api/fleet JSON")
    fv.add_argument("config")
    fv.add_argument("--host", default="127.0.0.1")
    fv.add_argument("--port", type=int, default=8090)
    fv.add_argument("--snapshot", type=Path, help="serve the monitor's summary_path JSON, no scraping")
    fv.add_argument("--stale-after", type=float, help="snapshot age in s counted as stale (default 2 polls)")
    fv.set_defaults(fn=cmd_fleet_serve)
    fs = sub.add_parser("fleet-status", help="per-store fleet status from the persisted snapshot, no network")
    fs.add_argument("config")
    fs.add_argument("--json", action="store_true", help="print the scs.fleet_status/1 JSON")
    fs.add_argument("--store", help="show only this store and its alerts")
    fs.add_argument("--max-age", type=float, help="stale when the snapshot is older than this many seconds")
    fs.set_defaults(fn=cmd_fleet_status)
    fp = sub.add_parser("fleet-preflight", help="check a central fleet config before bring-up")
    fp.add_argument("config")
    fp.add_argument("--live", action="store_true", help="also probe each store's /healthz once")
    fp.add_argument("--out", help="write the scs.fleet_preflight/1 JSON here")
    fp.add_argument("--fail-on-alerts", action="store_true", help="exit 1 if any persisted alert is active")
    fp.add_argument("--json", action="store_true", help="print the scs.fleet_preflight/1 JSON with alerts")
    fp.set_defaults(fn=cmd_fleet_preflight)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
