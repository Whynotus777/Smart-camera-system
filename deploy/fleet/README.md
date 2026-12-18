# Central fleet box: monitor, dashboard and operator checks

The central box runs two hardened systemd services as the `scs` user, with state in `/var/lib/scs-fleet`:

- `scs-fleet-monitor.service`: polls every store listed in `/etc/scs/fleet.yaml`, keeps alert state in
  `state.json`, and writes the snapshot `/var/lib/scs-fleet/summary.json`. It runs `fleet-preflight` before start.
- `scs-fleet-dashboard.service`: serves the snapshot read-only on `127.0.0.1:8090` (`/fleet`, `/api/fleet`,
  `/healthz`). It never contacts a store.

## Install

```bash
sudo deploy/fleet/install.sh --dry-run                 # print the steps, change nothing
sudo deploy/fleet/install.sh                           # uses /etc/scs/fleet.yaml
sudo deploy/fleet/install.sh --config /etc/scs/other.yaml
sudo STRICT_ALERTS=1 deploy/fleet/install.sh            # abort before enable --now on persisted alerts or breaches
```

`install.sh` runs `fleet-preflight` first. By default, persisted active alerts or a persisted privacy breach
only print a `WARNING:` line and the install continues. With `STRICT_ALERTS=1` either one stops the install
before `enable --now scs-fleet-monitor.service scs-fleet-dashboard.service`.

## Preflight

```bash
python -m scs.site fleet-preflight /etc/scs/fleet.yaml [--json] [--live] [--fail-on-alerts]
```

Checks store ids, status URLs, `poll_s`, backlog settings and the snapshot directory, then reports the alerts
still active in the persisted snapshot or state, where they came from, their age and staleness, and
`privacy_breach`: the store ids whose `privacy_ok` is `False` in the snapshot. `--live` also probes each
store's `/healthz` once (unreachable stores only warn).

| Exit | Meaning |
|---|---|
| 0 | config valid; without `--fail-on-alerts`, alerts and breaches are informational |
| 1 | config invalid, or `--fail-on-alerts` with an active persisted alert or privacy breach |

## Status

```bash
python -m scs.site fleet-status /etc/scs/fleet.yaml [--store STORE_ID] [--json] [--max-age SECONDS]
```

Reads only the files on disk. It prints one line per store (state, open queue, fullest-camera share, oldest
open age, privacy), the active alerts and snapshot freshness. `--json` prints `scs.fleet_status/1`.
`--max-age` replaces the default staleness budget of 2 polls.

| Exit | Meaning |
|---|---|
| 0 | fresh snapshot, no active alerts, no privacy breach (for `--store`: that store is reachable too) |
| 1 | nothing persisted, snapshot stale, active alerts, a store with `privacy_ok` `False`, or a `--store` that is unreachable |
| 2 | config unreadable, unknown `--store`, or `--max-age` not a positive number |

## Dashboard health

`/healthz` returns `scs.fleet_health/1` with `active_alerts`: `200` when the snapshot is present and fresh,
`503` when it is missing or stale. The Compose healthcheck uses the same endpoint.

It also carries `privacy_breach`, the store ids whose `privacy_ok` is `False` (`[]` when clean);
a breach never changes the status code, so the container healthcheck does not restart the dashboard.
`/api/fleet` carries the same list, and `/fleet` shows a `privacy breach:` banner when it is non-empty.
