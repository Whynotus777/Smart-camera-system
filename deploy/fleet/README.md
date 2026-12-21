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

## Metrics

`/metrics` serves Prometheus text (format 0.0.4) from the same snapshot: fleet gauges
(`scs_fleet_snapshot_age_seconds`, `scs_fleet_snapshot_stale`, `scs_fleet_stores_total`, `scs_fleet_stores_up`,
`scs_fleet_privacy_breach_count`, `scs_fleet_active_alerts`) and per-store gauges labelled `store` (`scs_store_up`,
`scs_store_privacy_ok`, `scs_store_queue_open`, `scs_store_queue_cap_share`, `scs_store_oldest_open_age_seconds`,
`scs_store_active_alerts`). It always answers `200`; a missing or stale snapshot shows as `scs_fleet_snapshot_present 0`
or `scs_fleet_snapshot_stale 1`, and unknown per-store values are left out.

It also serves `scs_fleet_stores_by_state` (label `state`: `ok`, `degraded`, `offline`, `breach`, the same
groups as `/fleet?state=`) and `scs_fleet_alerts_by_severity` (label `severity`: `critical`, `warning`,
`notice`), each with a sample per label value, zeros included, so a missing snapshot reports zeros.

It also serves `scs_fleet_alerts_by_key` (label `key`: `privacy`, `unreachable`, `disk`, `queue-cap`,
`queue-backlog`, `fleet-backlog`, `upload`, `evicted`, `standby`, plus any other key seen), zeros included,
so operators can graph or page on one failure mode. The existing `scs_fleet_privacy_breach_count` already
counts stores currently reporting a privacy breach.

`/api/fleet/stores/<store_id>` returns `scs.fleet_store/1` JSON for one configured store (the id is URL-decoded):
its state, `up`, `privacy_ok`, queue figures, active alerts and snapshot freshness. It answers `404` JSON for an
unknown store and `503` JSON when the snapshot is missing.

`prometheus-alerts.yml` holds alerting rules on the `/metrics` gauges: missing or stale snapshot, store down,
privacy breach (critical, immediate), queue at least 80% of cap, oldest open candidate over an hour, and active
store alerts. Unit tests check that every metric a rule names is emitted by `/metrics`.

`/fleet/stores/<store_id>` is the HTML drilldown for one store, linked from each store row on `/fleet`: state,
`up`, privacy (with a red breach banner when `privacy_ok` is false), queue figures, active alerts and snapshot
freshness, plus links back to `/fleet` and to the JSON drilldown. It answers `404` for an unknown store and
`503` when the snapshot is missing, like the JSON endpoint.

`/fleet/alerts` is the HTML alerts triage page, linked from `/fleet`: the same active alerts and
`?store=<store_id>` filter as the JSON endpoint, a red privacy-breach banner, each store linked to its
drilldown page, and links back to `/fleet` and to the JSON. It answers `503` when the snapshot is missing and
`200` with a stale banner when the snapshot is stale.

`/fleet/alerts.csv` exports the same active alerts (and `?store=<store_id>` filter) as RFC-4180 CSV with
columns `store_id`, `key`, `since`, linked from `/fleet/alerts`. Cells starting with `=`, `+`, `-` or `@`
get a leading `'` so spreadsheets never run them as formulas. It answers `503` when the snapshot is missing.

`/fleet/stores.csv` exports one RFC-4180 CSV row per store, linked from `/fleet`: `store_id`, `state`,
`open`, `cap_share`, `oldest_open_age_s`, `privacy_ok` and `active_alerts`. Cells starting with `=`, `+`,
`-` or `@` get a leading `'` so spreadsheets never run them as formulas. It answers `503` when the snapshot
is missing.

`/fleet`, `/api/fleet` and `/fleet/stores.csv` accept an optional `?state=` filter: `ok`,
`degraded` (warn or critical), `offline` (unreachable, older or unknown) or `breach` (privacy_ok false).
When filtered, `/fleet` keeps the filter in its stores CSV and JSON links. Any other or empty value answers
`400`.
The `/fleet` summary strip links each state filter with its store count.

The same three routes also accept an optional `?q=` store search: a case-insensitive substring of
the store id, which combines with `?state=`. A blank `?q=` shows every store. `/fleet` has a search box
that keeps the active state filter, and its stores CSV and JSON links keep both filters.

`/fleet`, `/api/fleet` and `/fleet/stores.csv` also accept an optional `?sort=` order: `store_id`,
`state` (worst first: unreachable, older, unknown, critical, warn, ok, with privacy breaches first within a
state), `alerts` (most active alerts first) or `age` (oldest open labelling candidate first). Ties fall back
to store id, and it combines with `?state=` and `?q=`. `/fleet` has a sort strip that keeps the active
filters, and its links keep `?sort=`. Any other or empty value answers `400`.

`/fleet`, `/api/fleet` and `/fleet/stores.csv` also accept an optional `?min_alerts=` store triage filter:
a non-negative integer that keeps only stores with at least that many active monitor alerts. It combines
with `?state=`, `?q=` and `?sort=`, and a valid value that matches no store returns an empty list. Empty,
negative or non-integer values answer `400`. `/fleet` has a min-alerts strip, keeps `?min_alerts=` in its
links and search form, and shows a clear-min-alerts link.

`/fleet`, `/api/fleet` and `/fleet/stores.csv` also accept an optional `?limit=` cap: a positive integer
that keeps only the first that many stores after the `?state=`, `?min_alerts=`, `?q=` filters and `?sort=`
are applied. Empty, zero, negative or non-integer values answer `400`. `/fleet` has a limit strip
(1, 5, 10), keeps `?limit=` in its links, strips and search form, and shows a clear-limit link. Store rows
carry no per-store heartbeat age, so an age-based stale-store filter is not offered.

`/fleet`, `/api/fleet` and `/fleet/stores.csv` also accept an optional `?offset=` skip: a non-negative
integer (`0` allowed) that drops that many stores after the filters and `?sort=` and before `?limit=`.
Empty, negative or non-integer values answer `400`. `/fleet` keeps `?offset=` in its CSV and JSON links
and search form, while its filter, sort and limit links start again from the first store. When `?limit=`
is active or the offset is positive, `/fleet` shows prev/next links that step by the limit.

`/fleet/alerts`, `/api/fleet/alerts` and `/fleet/alerts.csv` also accept the same optional `?offset=`
skip: a non-negative integer (`0` allowed) that drops that many alerts after the `?store=`, `?severity=`,
`?key=` and `?q=` filters and `?sort=`, and before `?limit=`. The severity strip counts are taken before
pagination, and an offset past the end returns no alerts. Empty, negative or non-integer values answer
`400`. `/fleet/alerts` keeps `?offset=` in its CSV and JSON links and search form, while its severity,
sort and limit links start again from the first alert. When `?limit=` is active or the offset is
positive, it shows an alerts X-Y of N line with prev/next links that step by the limit.

`/fleet/alerts`, `/api/fleet/alerts` and `/fleet/alerts.csv` accept an optional `?severity=` filter,
`critical` (privacy, unreachable, disk) or `warn` (other alerts except the notice ones: upload, evicted,
standby), which combines with `?store=`. `/fleet/alerts` keeps active filters in its CSV and JSON links.
Any other or empty severity answers `400`.
The `/fleet/alerts` page has a severity strip linking `all`, `critical` and `warn` with counts.

The same three routes also accept an optional `?q=` alert search: a case-insensitive substring of the
alert's store id or key, which combines with `?store=` and `?severity=`. A blank `?q=` shows every alert.
`/fleet/alerts` has a search box that keeps the active filters, and its CSV, JSON and severity-strip links
keep `?q=`.

The same three routes also accept an optional `?sort=` order: `severity` (worst first: critical,
warning, notice), `oldest` (longest-running first), `newest` or `store_id`, with ties broken by store id
then key. It combines with `?store=`, `?severity=` and `?q=`. `/fleet/alerts` has a sort strip that keeps
the active filters, and its links and search form keep `?sort=`. Any other or empty value answers `400`.

`/fleet/alerts`, `/api/fleet/alerts` and `/fleet/alerts.csv` also accept an optional `?key=` filter that keeps
only alerts whose key equals the value exactly (case-sensitive). It combines with `?store=`, `?severity=`,
`?q=` and `?sort=`, and an unknown key returns no alerts. `/fleet/alerts` keeps `?key=` in its links and search
form and shows a clear-key link. An empty `?key=` answers `400`.

These three routes also accept an optional `?limit=` cap: a positive integer that keeps only the first
that many alerts after the `?store=`, `?severity=`, `?key=` and `?q=` filters and `?sort=` are applied.
The severity strip counts are taken before this cap, so they still describe every matching alert.
Empty, zero, negative or non-integer values answer `400`. `/fleet/alerts` has a limit strip (1, 5, 10),
keeps `?limit=` in its links, strips and search form, and shows a clear-limit link.

The per-store alerts routes `/fleet/stores/<store_id>/alerts`, `/api/fleet/stores/<store_id>/alerts` and
`/fleet/stores/<store_id>/alerts.csv` also accept optional `?q=` (case-insensitive substring of the alert key)
and `?sort=` (`severity`, `oldest` or `newest`), which combine with `?severity=`. The page has a search box and a
sort strip, and its links keep the active filters. Any other or empty sort answers `400`.
They also accept an optional `?key=` filter that keeps only alerts whose key equals the value exactly
(case-sensitive), combining with `?severity=`, `?q=` and `?sort=`. An unmatched key returns no alerts, and an
empty `?key=` answers `400`. The page keeps `?key=` in its links and search form and shows a clear-key link.
They also accept an optional `?limit=` cap: a positive integer that keeps only the first that many alerts
after the `?severity=`, `?key=` and `?q=` filters and `?sort=` are applied. The severity strip counts are
taken before this cap. Empty, zero, negative or non-integer values answer `400`. The page has a limit strip
(1, 5, 10), keeps `?limit=` in its links, strips and search form, and shows a clear-limit link.
They also accept the same optional `?offset=` skip: a non-negative integer (`0` allowed) that drops that
many alerts after the `?severity=`, `?key=` and `?q=` filters and `?sort=`, and before `?limit=`. The
severity strip counts are taken before pagination, and an offset past the end returns no alerts. Empty,
negative or non-integer values answer `400`. The page keeps `?offset=` in its CSV and JSON links and
search form, while its severity, sort, limit and clear links start again from the first alert. When
`?limit=` is active or the offset is positive, it shows an alerts X-Y of N line with prev/next links
that step by the limit.

The JSON endpoints `/api/fleet`, `/api/fleet/alerts` and `/api/fleet/stores/<store_id>/alerts` always
include pagination metadata: `offset` (0 when not given), `limit` (null when not given), `total` (the
filtered count before `?offset=` and `?limit=`) and `has_more` (true when more rows follow this page).
Existing keys are unchanged.

On `200` responses, the six paginated CSV and JSON endpoints (`/fleet/stores.csv`, `/fleet/alerts.csv`,
`/fleet/stores/<store_id>/alerts.csv`, `/api/fleet`, `/api/fleet/alerts` and `/api/fleet/stores/<store_id>/alerts`)
send `X-Total-Count` (the filtered count before paging), `X-Offset` and `X-Has-More` (`true` or `false`), plus
`X-Limit` when `?limit=` is set. Error responses send none of them, so CSV consumers see the total and any
truncation without a separate JSON request.

When `?limit=` is set, those same six endpoints also send a relative RFC 8288 `Link` header: `rel="next"` when
more rows follow the page, and `rel="prev"` when the offset is positive (stepping back by the limit, clamped at
0). It also includes `rel="first"` (offset 0) when the offset is positive, and `rel="last"` (the last page start,
`offset=((total - 1) // limit) * limit`) when the total is positive and `offset + limit < total`). The links keep the request path and every other query parameter, and carry no scheme or host. No `Link` is
sent without `?limit=`, when no rel applies, or on error responses.

HEAD is supported on those same six paginated CSV and JSON endpoints. It returns the same status and the same
headers as GET, including Content-Length and the pagination and Link headers, with an empty body. HEAD on other
paths stays unsupported (501).

On 200 responses those same six endpoints send a quoted ETag, the first 16 hex digits of the SHA-256 of the
response body. When an `If-None-Match` request header matches it (exact, weak `W/` prefix, a comma-separated
list, or `*`), GET and HEAD answer `304 Not Modified` with the ETag and pagination headers and no body; a
non-matching header answers 200 as usual. Error responses carry no ETag.

On 200 and 304 responses (GET and HEAD) those same six endpoints send `Cache-Control: no-cache`, so clients
and proxies revalidate with the ETag instead of reusing stale fleet data; other responses keep `no-store`.
POST, PUT, DELETE and PATCH on these read-only endpoints answer `405 Method Not Allowed` with
`Allow: GET, HEAD`; on other paths unsupported methods still answer 501.

OPTIONS on those same six endpoints answers `204 No Content` with `Allow: GET, HEAD, OPTIONS` and an empty
body; the 405 responses there now send `Allow: GET, HEAD, OPTIONS` too. Every fleet dashboard response carries
`X-Content-Type-Options: nosniff`, so browsers never MIME-sniff CSV, JSON or HTML responses.

The three paginated CSV endpoints send `Content-Disposition: attachment` on 200 GET and HEAD responses, with
filenames `stores.csv`, `alerts.csv` and `<store>-alerts.csv` (store characters outside ASCII letters, digits,
`-`, `_` and `.` become `_`); JSON and HTML endpoints and error or 304 responses send none. Every fleet
dashboard response also carries `X-Frame-Options: DENY` and `Referrer-Policy: no-referrer`.

`/fleet/stores/<store_id>/alerts.csv` exports one store's active alerts as RFC-4180 CSV (formula-safe),
linked from `/fleet/stores/<store_id>`, and accepts the same `?severity=` filter (`400` if unknown or
empty). It answers `404` plain text for a store that is not configured or in the snapshot, and `503` when the
snapshot is missing.

`/api/fleet/stores/<store_id>/alerts` is the JSON form of the same per-store export: `scs.fleet_alerts/1`
scoped to the store, with the same `?severity=` filter. Errors are JSON: `400` unknown or empty severity,
`404` unknown store, `503` missing snapshot.

`/fleet/stores/<store_id>/alerts` is the HTML alerts triage for one store, linked from
`/fleet/stores/<store_id>`: a clickable severity strip (`all`, `critical`, `warn` with counts), the store's
alerts, and links back to the store and to its JSON and CSV alerts (keeping `?severity=`). Same status codes
as the JSON: `400` bad or empty severity, `404` unknown store, `503` missing snapshot.

`/api/fleet/alerts` returns `scs.fleet_alerts/1` JSON: the flat list of active alerts across stores with
`count`, the `privacy_breach` store list, and snapshot freshness. `?store=<store_id>` (URL-decoded) narrows it to
one store. It answers `503` when the snapshot is missing and `200` with `stale` true when the snapshot is stale.

`/api/fleet/summary` returns `scs.fleet_rollup/1` JSON for lightweight uptime and pager monitors:
`generated_at`, `snapshot_stale`, store counts (`stores_total`, `stores_ok`, `stores_degraded`,
`stores_offline`), `privacy_breach_stores`, `active_alerts_total` and `alerts_by_severity` (critical:
privacy, unreachable, disk; notice: upload, evicted, standby; other alerts count as warning). It answers
`503` when the snapshot is missing and `200` with `snapshot_stale` true when the snapshot is stale.

`grafana-dashboard.json` is a Grafana dashboard over the `/metrics` gauges: stores up and total, privacy breach
count, snapshot age, stale and present, active alerts, and per-store up, privacy, queue and alert panels. Unit
tests check that every metric a panel queries is emitted by `/metrics`.
