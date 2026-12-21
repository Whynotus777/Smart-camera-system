#!/usr/bin/env bash
# CI check of the central-box fleet stack: deploy/fleet/install.sh --dry-run, then docker-compose.fleet.yml built on
# a slim Python base and run against a mock /healthz store, asserting /api/fleet serves the monitor's snapshot,
# goes stale when the monitor stops, and recovers when it restarts.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
W=$(mktemp -d)
MOCK_PORT=18780
DOWN_PORT=18781  # second mock store, stopped while the monitor keeps running
CFG=configs/fleet.yaml  # mounted read-only into the stack; removed on exit
SCS_BASE=python:3.11-slim-bookworm SCS_TAG=fleet-ci
if docker info >/dev/null 2>&1; then DOCKER=(docker); else DOCKER=(sudo -n env SCS_BASE="$SCS_BASE" SCS_ENGINE_DEPS= SCS_TAG="$SCS_TAG" docker); fi
COMPOSE=("${DOCKER[@]}" compose -f deploy/fleet/docker-compose.fleet.yml -f deploy/fleet/compose.ci.yml)
MOCK="" DOWN=""
cleanup() {
  "${COMPOSE[@]}" down -v >/dev/null 2>&1 || true
  for p in "$MOCK" "$DOWN"; do [[ -n $p ]] && kill "$p" 2>/dev/null; done; true
  rm -f "$CFG"; rm -rf "$W"
}
trap cleanup EXIT
die() { printf 'FAIL: %s\n' "$*" >&2; "${COMPOSE[@]}" logs 2>&1 | tail -40 >&2; exit 1; }

echo "==> install.sh --dry-run"
cat > "$W/fleet.yaml" <<EOF
stores:
  - store_id: mock-store
    url: http://127.0.0.1:$MOCK_PORT
EOF
deploy/fleet/install.sh --dry-run --config "$W/fleet.yaml" | tee "$W/dry.log"
grep -q 'enable --now scs-fleet-monitor.service scs-fleet-dashboard.service' "$W/dry.log" || die "dry run did not plan both units"

grep -q 'alerts               0 active' "$W/dry.log" || die "dry run did not report alerts 0 active"
grep -q 'WARNING:' "$W/dry.log" && die "dry run warned about alerts with no persisted state"

echo "==> install.sh --dry-run with a persisted unreachable-store alert"
mkdir -p "$W/persist"
cat > "$W/persist/fleet.yaml" <<EOF
stores:
  - store_id: mock-store
    url: http://127.0.0.1:$MOCK_PORT
state_path: $W/persist/state.json
EOF
echo '{"since": {"mock-down|unreachable": 1}, "alerted": ["mock-down|unreachable"]}' > "$W/persist/state.json"
deploy/fleet/install.sh --dry-run --config "$W/persist/fleet.yaml" > "$W/persist.log" || die "dry run failed on a valid config with a persisted alert"
python3 - "$W/persist.log" <<'EOF' || die "dry run did not surface the persisted alert before enabling units"
import sys
out = open(sys.argv[1]).read()
alert, warn, enable = "! mock-down: unreachable still active", "WARNING: 1 active fleet alert(s) persisted", "enable --now"
assert alert in out and warn in out and enable in out, out
assert out.index(alert) < out.index(enable) and out.index(warn) < out.index(enable), out
EOF
echo "install dry run: persisted mock-down unreachable alert shown before enable --now, exit 0"
grep -Eq '^==> WARNING: 1 active fleet alert\(s\) persisted \(from state, age [0-9]+s, fresh\); continuing install$' "$W/persist.log" || die "dry run warning did not name the fresh persisted state"
grep -q 'alerts               0 active (from none' "$W/dry.log" || die "dry run did not report alerts from none"
grep -q '(from state, age [0-9]*s, fresh)' "$W/persist.log" || die "dry run did not report the persisted state as fresh"
touch -d '20 minutes ago' "$W/persist/state.json"
deploy/fleet/install.sh --dry-run --config "$W/persist/fleet.yaml" > "$W/persist_stale.log" || die "dry run failed on a valid config with stale persisted state"
python3 - "$W/persist_stale.log" <<'EOF' || die "dry run did not show the stale persisted state before enabling units"
import re, sys
out = open(sys.argv[1]).read()
m = re.search(r"\(from state, age (\d+)s, stale\):", out)
assert m and int(m.group(1)) >= 1199, out
assert "! mock-down: unreachable still active" in out and out.index(m.group(0)) < out.index("enable --now"), out
EOF
echo "install dry run: persisted state shown fresh, then stale after 20 min, before enable --now, exit 0"
grep -Eq '^==> WARNING: 1 active fleet alert\(s\) persisted \(from state, age [0-9]+s, stale\); continuing install$' "$W/persist_stale.log" || die "dry run warning did not name the stale persisted state"
echo "install dry run: warning names source and fresh/stale status"

echo "==> install.sh --dry-run with STRICT_ALERTS=1"
STRICT_ALERTS=1 deploy/fleet/install.sh --dry-run --config "$W/persist/fleet.yaml" > "$W/strict.log" 2>&1 && die "STRICT_ALERTS=1 dry run passed with a persisted alert"
grep -q 'STRICT_ALERTS=1: persisted active fleet alerts' "$W/strict.log" || die "STRICT_ALERTS=1 did not explain the abort"
grep -q 'enable --now' "$W/strict.log" && die "STRICT_ALERTS=1 planned enable --now despite a persisted alert"
echo '{}' > "$W/persist/state.json"
STRICT_ALERTS=1 deploy/fleet/install.sh --dry-run --config "$W/persist/fleet.yaml" > "$W/strict_clean.log" 2>&1 || die "STRICT_ALERTS=1 dry run failed on clean state"
grep -q 'enable --now scs-fleet-monitor.service scs-fleet-dashboard.service' "$W/strict_clean.log" || die "STRICT_ALERTS=1 clean dry run did not plan both units"
echo "install dry run: STRICT_ALERTS=1 exits 1 before enable --now on persisted mock-down unreachable, exit 0 when clean"

echo "==> mock store on 127.0.0.1:$MOCK_PORT"
cat > "$W/mock.py" <<'EOF'
import json, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
FLAG = sys.argv[2] if len(sys.argv) > 2 else ""  # while this file exists the store reports a privacy breach
HEALTH = {"healthy": True, "down": [], "privacy_ok": True,
          "queue": {"open": 7, "cap_share": 0.25, "oldest_open_age_s": 3600.0, "cap": "ok", "backlog": "ok"}}
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        health = HEALTH | ({"privacy_ok": False} if FLAG and Path(FLAG).exists() else {})
        body = json.dumps(health if self.path == "/healthz" else {"disk": {"used_pct": 1}, "alerts": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *_):
        pass
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
EOF
python3 "$W/mock.py" "$MOCK_PORT" "$W/breach" & MOCK=$!
python3 "$W/mock.py" "$DOWN_PORT" & DOWN=$!
sleep 1
curl -sf "http://127.0.0.1:$DOWN_PORT/healthz" >/dev/null || die "second mock store did not start"
sleep 1
curl -sf "http://127.0.0.1:$MOCK_PORT/healthz" >/dev/null || die "mock store did not start"

[[ -e $CFG ]] && die "$CFG already exists; not overwriting it"
cat > "$CFG" <<EOF
stores:
  - store_id: mock-store
    url: http://127.0.0.1:$MOCK_PORT
  - store_id: mock-down
    url: http://127.0.0.1:$DOWN_PORT
poll_s: 2
down_after_s: 4  # an unreachable store alerts after 4 s instead of 60 s
state_path: /var/lib/scs-fleet/state.json
alert_log: /var/lib/scs-fleet/alerts.jsonl
EOF

echo "==> fleet-preflight before start: no snapshot yet"
.venv/bin/python -m scs.site fleet-preflight "$CFG" --json > "$W/pre.json" || die "fleet-preflight failed before start"
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(not (r["passed"] and r["alerts"] == []))' "$W/pre.json" || die "fleet-preflight before start did not pass with alerts []"
echo "fleet-preflight before start: passed, alerts []"

echo "==> build and start the fleet stack"
"${COMPOSE[@]}" up -d --build

echo "==> waiting for /api/fleet"
for _ in $(seq 60); do
  curl -sf http://127.0.0.1:8090/api/fleet > "$W/api.json" && break
  sleep 2
done
[[ -s $W/api.json ]] || die "/api/fleet never answered"
cat "$W/api.json"; echo
python3 - "$W/api.json" <<'EOF' || die "/api/fleet did not serve the expected snapshot"
import json, sys
s = json.load(open(sys.argv[1]))
row = s["stores"][0]
assert s["schema"] == "scs.fleet_summary/1", s
assert s["stale"] is False, s
assert (row["store_id"], row["open"], row["privacy_ok"], row["state"]) == ("mock-store", 7, True, "ok"), row
assert s["total_open"] == 14, s  # both mock stores report 7 open
EOF
curl -sf http://127.0.0.1:8090/fleet | grep -q 'fleet backlog:' || die "/fleet did not render the backlog banner"
dash_health() {  # the dashboard container's Docker health status
  "${DOCKER[@]}" inspect --format '{{.State.Health.Status}}' "$("${COMPOSE[@]}" ps -q fleet-dashboard)"
}

wait_health() {  # wait_health STATUS: up to 60 s for the dashboard container to reach STATUS
  for _ in $(seq 30); do
    [[ $(dash_health) == "$1" ]] && return 0
    sleep 2
  done
  die "dashboard container health is $(dash_health), expected $1"
}

store_page() {  # store_page STORE: prints "<code> <breach|clean>" from the HTML /fleet/stores/STORE
  local code
  code=$(curl -s -o "$W/store.html" -w '%{http_code}' "http://127.0.0.1:8090/fleet/stores/$1")
  if grep -q '<b>PRIVACY BREACH</b>' "$W/store.html"; then echo "$code breach"; else echo "$code clean"; fi
}
alerts_api() {  # alerts_api QUERY: prints "<code> <count> <privacy_breach> <store ids of alerts>" from /api/fleet/alerts
  local code
  code=$(curl -s -o "$W/alerts.json" -w '%{http_code}' "http://127.0.0.1:8090/api/fleet/alerts$1")
  echo "$code $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("count"), json.dumps(d.get("privacy_breach")), json.dumps(sorted({a.get("store_id") for a in d.get("alerts", [])})))' "$W/alerts.json")"
}
alerts_page() {  # alerts_page QUERY: prints "<code> <breach|clean> <active|none> <mock-store alert yes|no>" from HTML /fleet/alerts
  local code b=clean a=none m=no
  code=$(curl -s -o "$W/alerts.html" -w '%{http_code}' "http://127.0.0.1:8090/fleet/alerts$1")
  grep -q '<b>PRIVACY BREACH</b>: mock-store' "$W/alerts.html" && b=breach
  grep -q 'no active alerts' "$W/alerts.html" || a=active
  grep -q '<a href="/fleet/stores/mock-store">mock-store</a></td><td>privacy</td>' "$W/alerts.html" && m=yes
  echo "$code $b $a $m"
}
rollup() {  # rollup: prints "<code> <stores_total> <privacy_breach_stores> <active_alerts_total> <critical> <stale>" from /api/fleet/summary
  local code
  code=$(curl -s -o "$W/rollup.json" -w '%{http_code}' http://127.0.0.1:8090/api/fleet/summary)
  echo "$code $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["stores_total"], json.dumps(d["privacy_breach_stores"]), d["active_alerts_total"], d["alerts_by_severity"]["critical"], json.dumps(d["snapshot_stale"]))' "$W/rollup.json")"
}
alerts_csv() {  # alerts_csv QUERY: prints "<code> <csv body with | for CRLF>" from /fleet/alerts.csv
  local code
  code=$(curl -s -o "$W/alerts.csv" -w '%{http_code}' "http://127.0.0.1:8090/fleet/alerts.csv$1")
  echo "$code $(tr -d '\r' < "$W/alerts.csv" | paste -sd '|')"
}
stores_csv() {  # stores_csv: prints "<code> <csv body with | for CRLF>" from /fleet/stores.csv
  local code
  code=$(curl -s -o "$W/stores.csv" -w '%{http_code}' http://127.0.0.1:8090/fleet/stores.csv)
  echo "$code $(tr -d '\r' < "$W/stores.csv" | paste -sd '|')"
}
store_alerts_csv() {  # store_alerts_csv STORE [QUERY]: prints "<code> <csv body with | for CRLF>" from /fleet/stores/STORE/alerts.csv
  local code
  code=$(curl -s -o "$W/store_alerts.csv" -w '%{http_code}' "http://127.0.0.1:8090/fleet/stores/$1/alerts.csv${2:-}")
  echo "$code $(tr -d '\r' < "$W/store_alerts.csv" | paste -sd '|')"
}
store_alerts_api() {  # store_alerts_api STORE [QUERY]: prints "<code> <store> <count> <keys>" from /api/fleet/stores/STORE/alerts
  local code
  code=$(curl -s -o "$W/store_alerts.json" -w '%{http_code}' "http://127.0.0.1:8090/api/fleet/stores/$1/alerts${2:-}")
  echo "$code $(python3 -c 'import json,sys
d=json.load(open(sys.argv[1]))
print(d.get("store", d.get("error")), d.get("count", "-"), ",".join(a["key"] for a in d.get("alerts", [])) or "-")' "$W/store_alerts.json")"
}
sev_count() {  # sev_count PATH: prints "<code> <alert count>" for /api/fleet/alerts or data rows for /fleet/alerts.csv
  local code
  code=$(curl -s -o "$W/sev.out" -w '%{http_code}' "http://127.0.0.1:8090$1")
  echo "$code $(python3 -c 'import csv,json,sys
t=open(sys.argv[1]).read()
try:
    print(json.loads(t).get("count", "-"))
except ValueError:
    print(max(len(list(csv.reader(t.splitlines())))-1, 0))' "$W/sev.out")"
}
state_ids() {  # state_ids PATH: prints "<code> <store ids>" for /api/fleet or /fleet/stores.csv with a ?state= filter
  local code
  code=$(curl -s -o "$W/state.out" -w '%{http_code}' "http://127.0.0.1:8090$1")
  echo "$code $(python3 -c 'import csv,json,sys
t=open(sys.argv[1]).read()
try:
    ids=[r["store_id"] for r in json.loads(t).get("stores", [])]
except ValueError:
    ids=[r[0] for r in list(csv.reader(t.splitlines()))[1:]]
print(",".join(sorted(ids)))' "$W/state.out")"
}
sort_ids() {  # sort_ids PATH: prints "<code> <store ids in response order>" for /api/fleet or /fleet/stores.csv
  local code
  code=$(curl -s -o "$W/sort.out" -w '%{http_code}' "http://127.0.0.1:8090$1")
  echo "$code $(python3 -c 'import csv,json,sys
t=open(sys.argv[1]).read()
try:
    ids=[r["store_id"] for r in json.loads(t).get("stores", [])]
except ValueError:
    ids=[r[0] for r in list(csv.reader(t.splitlines()))[1:]]
print(",".join(ids))' "$W/sort.out")"
}
page_code() { curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:8090$1"; }
drill() {  # drill STORE: prints "<code> <privacy_ok>" from /api/fleet/stores/STORE
  local code
  code=$(curl -s -o "$W/drill.json" -w '%{http_code}' "http://127.0.0.1:8090/api/fleet/stores/$1")
  echo "$code $(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])).get("privacy_ok")))' "$W/drill.json")"
}
metric() {  # metric SAMPLE: value of one Prometheus sample line from the dashboard /metrics
  curl -s http://127.0.0.1:8090/metrics > "$W/metrics.txt" || return 1
  awk -v k="$1" '$1 == k {print $2}' "$W/metrics.txt"
}
metrics_breach() {  # metrics_breach OK COUNT: mock-store privacy gauge and fleet breach count
  [[ $(metric 'scs_store_privacy_ok{store="mock-store"}') == "$1" ]] || die "$3: /metrics mock-store privacy_ok is not $1"
  [[ $(metric scs_fleet_privacy_breach_count) == "$2" ]] || die "$3: /metrics privacy_breach_count is not $2"
}
health_code() { curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/healthz; }

status_run() {  # status_run OUT ARGS...: fleet-status inside the dashboard container; prints its exit code
  local out=$1; shift
  "${COMPOSE[@]}" exec -T fleet-dashboard python -m scs.site fleet-status /opt/scs/configs/fleet.yaml "$@" > "$out" 2>&1
  echo $?
}
status_json() {  # status_json ARGS...: fleet-status --json output in $W/status.json
  "${COMPOSE[@]}" exec -T fleet-dashboard python -m scs.site fleet-status /opt/scs/configs/fleet.yaml --json "$@" > "$W/status.json" 2>&1 || true
}

preflight_rc() {  # preflight_rc ARGS...: exit code of fleet-preflight inside the dashboard container
  "${COMPOSE[@]}" exec -T fleet-dashboard python -m scs.site fleet-preflight /opt/scs/configs/fleet.yaml "$@" >/dev/null 2>&1
  echo $?
}
active_alerts() { curl -s http://127.0.0.1:8090/healthz | python3 -c 'import json,sys; print(json.load(sys.stdin).get("active_alerts"))'; }
[[ $(health_code) == 200 ]] || die "/healthz was not 200 while the snapshot is fresh"
wait_health healthy
echo "dashboard health: $(dash_health) (fresh)"
[[ $(status_run "$W/status.txt") == 0 ]] || die "fresh: fleet-status exit was not 0"
status_json
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(not (r["schema"]=="scs.fleet_status/1" and r["alerts"]==[] and r["snapshot_stale"] is False and len(r["stores"])==2))' "$W/status.json" || die "fresh: fleet-status --json unexpected"
grep -q 'active alerts: 0' "$W/status.txt" || die "fresh: fleet-status human output missing active alerts: 0"
echo "fleet-status fresh: exit 0, alerts [], 2 stores"
status_json
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(not all((s["open"], s["cap_share"], s["oldest_open_age_s"], s["privacy_ok"]) == (7, 0.25, 3600.0, True) for s in r["stores"]))' "$W/status.json" || die "fresh: fleet-status --json missing queue/privacy figures"
[[ $(grep -c 'open 7  fullest cap 25%  oldest 1.0h  privacy ok' "$W/status.txt") == 2 ]] || die "fresh: fleet-status human output missing queue/privacy figures"
echo "fleet-status figures: both stores open 7, fullest cap 25%, oldest 1.0h, privacy ok"
[[ $(status_run "$W/status.txt" --max-age 3600) == 0 ]] || die "fresh: fleet-status --max-age 3600 did not exit 0"
for bad in 0 -1 soon; do
  [[ $(status_run "$W/status.txt" --max-age "$bad") == 2 ]] || die "fresh: fleet-status --max-age $bad did not exit 2"
done
for _ in $(seq 30); do  # the snapshot ages up to one 2 s poll; wait until it is older than 0.5 s
  status_json
  AGE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot_age_s"])' "$W/status.json")
  python3 -c 'import sys; sys.exit(not float(sys.argv[1]) > 0.5)' "$AGE" && break
  sleep 0.2
done
RC=0
for _ in $(seq 20); do  # retry if the monitor rewrote the snapshot between the age read and the check
  RC=$(status_run "$W/status.txt" --max-age 0.5)
  [[ $RC == 1 ]] && grep -q ', stale' "$W/status.txt" && break
  sleep 0.3
done
[[ $RC == 1 ]] || die "fresh: fleet-status --max-age 0.5 did not exit 1 (last exit $RC)"
echo "fleet-status --max-age: 3600 exit 0; 0, -1, soon exit 2; 0.5 exit 1 and stale at age $AGE s"
[[ $(active_alerts) == 0 ]] || die "/healthz active_alerts is $(active_alerts), expected 0 while fresh"
echo "/healthz active_alerts: 0 (fresh)"
curl -s http://127.0.0.1:8090/healthz > "$W/hz.json"
python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("privacy_breach") != [])' "$W/hz.json" || die "fresh: /healthz privacy_breach is not []"
curl -s http://127.0.0.1:8090/api/fleet | python3 -c 'import json,sys; sys.exit(json.load(sys.stdin).get("privacy_breach") != [])' || die "fresh: /api/fleet privacy_breach is not []"
curl -sf http://127.0.0.1:8090/fleet | grep -q 'privacy breach:</b>' && die "fresh: /fleet shows a privacy-breach banner while clean"
echo "/healthz and /api/fleet privacy_breach: [] (fresh, clean)"
curl -sf http://127.0.0.1:8090/fleet | grep -q '<a href="/fleet/stores/mock-store">mock-store</a>' || die "fresh: /fleet does not link mock-store to its drilldown page"
[[ $(store_page mock-store) == "200 clean" ]] || die "fresh: /fleet/stores/mock-store is $(store_page mock-store)"
echo "fresh: /fleet links /fleet/stores/mock-store, drilldown page 200 clean"
[[ $(curl -s -o /dev/null -w '%{http_code} %{content_type}' http://127.0.0.1:8090/metrics) == '200 text/plain; version=0.0.4; charset=utf-8' ]] || die "fresh: /metrics status or content type unexpected"
metrics_breach 1 0 fresh
[[ $(metric scs_fleet_snapshot_stale) == 0 && $(metric scs_fleet_stores_total) == 2 && $(metric scs_fleet_stores_up) == 2 ]] || die "fresh: /metrics snapshot or store gauges unexpected"
echo "/metrics: 200 Prometheus text, mock-store privacy_ok 1, breach count 0, 2 stores up, fresh"
[[ $(metric 'scs_fleet_stores_by_state{state="ok"}') == 2 && $(metric 'scs_fleet_alerts_by_severity{severity="warning"}') == 0 ]] || die "fresh: /metrics state or severity breakdown unexpected"
echo "/metrics: stores_by_state ok 2, alerts_by_severity warning 0"
[[ $(metric 'scs_fleet_alerts_by_key{key="unreachable"}') == 0 ]] || die "fresh: /metrics alerts_by_key unreachable is not 0"
echo "/metrics: alerts_by_key unreachable 0"


check() {  # check LABEL STALE: /api/fleet stale flag and the /fleet stale warning, plus the fresh mock-store row
  curl -sf http://127.0.0.1:8090/api/fleet > "$W/api.json" || die "$1: /api/fleet did not answer"
  curl -sf http://127.0.0.1:8090/fleet > "$W/fleet.html" || die "$1: /fleet did not answer"
  python3 - "$W/api.json" "$W/fleet.html" "$2" <<'EOF' || die "$1: unexpected snapshot state"
import json, sys
s, page, want = json.load(open(sys.argv[1])), open(sys.argv[2]).read(), sys.argv[3] == "true"
row = s["stores"][0]
assert s["schema"] == "scs.fleet_summary/1" and s["stale"] is want, s
assert ("STALE" in page) is want, page
assert (row["store_id"], row["open"], row["privacy_ok"], row["state"]) == ("mock-store", 7, True, "ok"), row
EOF
  echo "$1: stale=$2"
}

echo "==> store down, monitor running: stop the second store only"
kill "$DOWN"; DOWN=""
for _ in $(seq 20); do
  sleep 2
  curl -sf http://127.0.0.1:8090/api/fleet > "$W/api.json" || continue
  python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(not any(r["store_id"]=="mock-down" and r["state"]=="unreachable" for r in s["stores"]))' "$W/api.json" && break
done
curl -sf http://127.0.0.1:8090/api/fleet > "$W/api.json" || die "store down: /api/fleet did not answer"
curl -sf http://127.0.0.1:8090/fleet > "$W/fleet.html" || die "store down: /fleet did not answer"
python3 - "$W/api.json" "$W/fleet.html" <<'EOF' || die "store down: dashboard did not surface the unreachable store on a fresh snapshot"
import json, sys
s, page = json.load(open(sys.argv[1])), open(sys.argv[2]).read()
rows = {r["store_id"]: r for r in s["stores"]}
assert s["stale"] is False, s
assert rows["mock-down"]["state"] == "unreachable" and s["stores_not_reporting"] == 1, s
assert rows["mock-store"]["open"] == 7, s
assert "mock-down" in page and ">unreachable</b>" in page and "STALE" not in page, page
EOF
[[ $(health_code) == 200 ]] || die "store down: /healthz was not 200 with a fresh snapshot"
sleep 5  # a few tight healthcheck intervals
[[ $(dash_health) == healthy ]] || die "store down: dashboard container health is $(dash_health), expected healthy"
curl -s http://127.0.0.1:8090/healthz; echo
echo "store down: unreachable store shown, /healthz 200, dashboard health $(dash_health)"

alerts_of() {  # alerts_of STORE KEY: count of active STORE KEY alerts in the snapshot served by /api/fleet
  curl -sf http://127.0.0.1:8090/api/fleet > "$W/api.json" || return 1
  python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(sum(a["store_id"]==sys.argv[2] and a["key"]==sys.argv[3] for a in s["alerts"]))' "$W/api.json" "$1" "$2"
}
wait_alerts() {  # wait_alerts N: up to 40 s for N active mock-down unreachable alerts
  for _ in $(seq 20); do
    [[ $(alerts_of mock-down unreachable) == "$1" ]] && return 0
    sleep 2
  done
  die "store down: active mock-down unreachable alerts $(alerts_of mock-down unreachable), expected $1"
}
wait_alerts 1
curl -sf http://127.0.0.1:8090/fleet | grep -q 'active alerts:.*mock-down unreachable' || die "store down: /fleet did not list the unreachable alert"
[[ $(health_code) == 200 ]] || die "store down: /healthz was not 200 while the unreachable alert is active"
sleep 5
[[ $(dash_health) == healthy ]] || die "store down: dashboard container health is $(dash_health) while the unreachable alert is active"
[[ $(active_alerts) == 1 ]] || die "store down: /healthz active_alerts is $(active_alerts), expected 1"
echo "store down: mock-down unreachable alert active, /healthz $(health_code) active_alerts 1, dashboard health $(dash_health)"
"${COMPOSE[@]}" exec -T fleet-dashboard python -m scs.site fleet-preflight /opt/scs/configs/fleet.yaml --json > "$W/pre.json" || die "store down: fleet-preflight failed while an alert is active"
"${COMPOSE[@]}" exec -T fleet-dashboard python -m scs.site fleet-preflight /opt/scs/configs/fleet.yaml > "$W/pre.txt" || die "store down: fleet-preflight (human) failed"
python3 - "$W/pre.json" "$W/pre.txt" <<'EOF' || die "store down: fleet-preflight did not surface the active mock-down unreachable alert"
import json, sys
r, text = json.load(open(sys.argv[1])), open(sys.argv[2]).read()
assert r["passed"] is True, r
assert [(a["store_id"], a["key"]) for a in r["alerts"]] == [("mock-down", "unreachable")], r
assert "1 active (from " in text and "! mock-down: unreachable still active" in text, text
EOF
echo "store down: fleet-preflight passed and lists mock-down unreachable as still active"
[[ $(preflight_rc --fail-on-alerts) == 1 && $(preflight_rc --fail-on-alerts --json) == 1 ]] || die "store down: --fail-on-alerts did not exit 1"
[[ $(preflight_rc) == 0 ]] || die "store down: default fleet-preflight did not exit 0 with an active alert"
echo "store down: fleet-preflight --fail-on-alerts exit 1 (human and --json), default exit 0"
[[ $(status_run "$W/status.txt") == 1 ]] || die "store down: fleet-status exit was not 1"
status_json
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(not (r["unreachable"]==["mock-down"] and [(a["store_id"],a["key"]) for a in r["alerts"]]==[("mock-down","unreachable")]))' "$W/status.json" || die "store down: fleet-status did not show mock-down unreachable with its alert"
grep -q '! mock-down: unreachable' "$W/status.txt" || die "store down: fleet-status human output missing the alert"
[[ $(status_run "$W/status.txt" --store mock-down) == 1 && $(status_run "$W/status.txt" --store mock-down --json) == 1 ]] || die "store down: --store mock-down did not exit 1"
[[ $(status_run "$W/status.txt" --store mock-store) == 0 && $(status_run "$W/status.txt" --store mock-store --json) == 0 ]] || die "store down: --store mock-store did not exit 0"
echo "store down: fleet-status exit 1 (mock-down unreachable, alert active); --store mock-down exit 1; --store mock-store exit 0"
status_json --store mock-down
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); s=r["stores"][0]; sys.exit(not (s["store_id"]=="mock-down" and s["open"] is None and s["cap_share"] is None and s["privacy_ok"] is None))' "$W/status.json" || die "store down: --store mock-down figures are not null"
status_run "$W/status.txt" --store mock-store >/dev/null
grep -q 'mock-store       ok           open 7  fullest cap 25%  oldest 1.0h  privacy ok' "$W/status.txt" || die "store down: --store mock-store did not show its queue/privacy figures"
echo "store down: fleet-status figures null for unreachable mock-down, intact for mock-store"

echo "==> store back: restart the second store"
python3 "$W/mock.py" "$DOWN_PORT" & DOWN=$!
wait_alerts 0
python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); rows={r["store_id"]: r["state"] for r in s["stores"]}; sys.exit(rows != {"mock-store": "ok", "mock-down": "ok"} or s["stale"] is not False)' "$W/api.json" || die "store back: stores not both ok on a fresh snapshot"
curl -sf http://127.0.0.1:8090/fleet | grep -q 'active alerts:' && die "store back: /fleet still lists an active alert"
[[ $(health_code) == 200 && $(dash_health) == healthy ]] || die "store back: /healthz $(health_code), dashboard health $(dash_health)"
[[ $(active_alerts) == 0 ]] || die "store back: /healthz active_alerts is $(active_alerts), expected 0"
echo "store back: mock-down unreachable alert cleared, /healthz 200, dashboard health healthy"
echo "/healthz active_alerts: 0 fresh -> 1 store down -> 0 store back"
"${COMPOSE[@]}" exec -T fleet-dashboard python -m scs.site fleet-preflight /opt/scs/configs/fleet.yaml --json > "$W/pre.json" || die "store back: fleet-preflight failed"
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(not (r["passed"] and r["alerts"] == []))' "$W/pre.json" || die "store back: fleet-preflight alerts not []"
echo "store back: fleet-preflight passed, alerts []"
[[ $(preflight_rc --fail-on-alerts) == 0 && $(preflight_rc --fail-on-alerts --json) == 0 ]] || die "store back: --fail-on-alerts did not exit 0"
echo "store back: fleet-preflight --fail-on-alerts exit 0"
[[ $(status_run "$W/status.txt") == 0 ]] || die "store back: fleet-status exit was not 0"
status_json
python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(not (r["alerts"]==[] and r["unreachable"]==[] and {s["store_id"]: s["state"] for s in r["stores"]}=={"mock-store":"ok","mock-down":"ok"}))' "$W/status.json" || die "store back: fleet-status did not show both stores ok with alerts []"
echo "store back: fleet-status exit 0, mock-down reachable, alerts []"

breach_is() {  # breach_is JSON_LIST: /api/fleet privacy_breach equals JSON_LIST
  curl -sf http://127.0.0.1:8090/api/fleet > "$W/api.json" || return 1
  python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("privacy_breach") != json.loads(sys.argv[2]))' "$W/api.json" "$1"
}
wait_breach() {  # wait_breach JSON_LIST: up to 40 s for /api/fleet privacy_breach to equal JSON_LIST
  for _ in $(seq 20); do
    breach_is "$1" && return 0
    sleep 2
  done
  die "privacy: /api/fleet privacy_breach did not become $1"
}
hz_breach() { curl -s http://127.0.0.1:8090/healthz | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin).get("privacy_breach")))'; }

echo "==> privacy breach: mock-store reports privacy_ok false, mock-down stays clean"
touch "$W/breach"
wait_breach '["mock-store"]'
for _ in $(seq 20); do [[ $(alerts_of mock-store privacy) == 1 ]] && break; sleep 2; done
[[ $(health_code) == 200 ]] || die "privacy breach: /healthz was not 200"
[[ $(hz_breach) == '["mock-store"]' ]] || die "privacy breach: /healthz privacy_breach is $(hz_breach)"
sleep 5
[[ $(dash_health) == healthy ]] || die "privacy breach: dashboard container health is $(dash_health), expected healthy"
curl -sf http://127.0.0.1:8090/fleet | grep -q 'privacy breach:</b> mock-store' || die "privacy breach: /fleet missing the privacy-breach banner"
echo "privacy breach: /healthz 200 privacy_breach [mock-store], /api/fleet [mock-store], /fleet banner, dashboard health $(dash_health), mock-store privacy alerts $(alerts_of mock-store privacy)"
[[ $(status_run "$W/status.txt") == 1 ]] || die "privacy breach: fleet-status exit was not 1"
grep -q 'privacy breach: mock-store (exit 1)' "$W/status.txt" || die "privacy breach: fleet-status human output missing the breach line"
[[ $(status_run "$W/status.txt" --store mock-store) == 1 && $(status_run "$W/status.txt" --store mock-store --json) == 1 ]] || die "privacy breach: --store mock-store did not exit 1"
[[ $(status_run "$W/status.txt" --store mock-down) == 0 && $(status_run "$W/status.txt" --store mock-down --json) == 0 ]] || die "privacy breach: --store mock-down did not exit 0"
echo "privacy breach: fleet-status exit 1; --store mock-store exit 1; --store mock-down exit 0"
[[ $(preflight_rc --fail-on-alerts) == 1 && $(preflight_rc --fail-on-alerts --json) == 1 ]] || die "privacy breach: fleet-preflight --fail-on-alerts did not exit 1"
echo "privacy breach: fleet-preflight --fail-on-alerts exit 1 (human and --json)"
metrics_breach 0 1 "privacy breach"
[[ $(metric 'scs_store_privacy_ok{store="mock-down"}') == 1 ]] || die "privacy breach: /metrics mock-down privacy_ok is not 1"
echo "privacy breach: /metrics scs_store_privacy_ok mock-store 0, mock-down 1, scs_fleet_privacy_breach_count 1"
[[ $(metric 'scs_fleet_alerts_by_severity{severity="critical"}') == 1 && $(metric 'scs_fleet_stores_by_state{state="breach"}') == 1 ]] || die "privacy breach: /metrics severity or state breakdown unexpected"
echo "privacy breach: /metrics alerts_by_severity critical 1, stores_by_state breach 1"
[[ $(metric 'scs_fleet_alerts_by_key{key="privacy"}') == 1 && $(metric 'scs_fleet_alerts_by_key{key="disk"}') == 0 ]] || die "privacy breach: /metrics alerts_by_key unexpected"
echo "privacy breach: /metrics alerts_by_key privacy 1, disk 0"
[[ $(drill mock-store) == "200 false" && $(drill mock-down) == "200 true" ]] || die "privacy breach: drilldown mock-store $(drill mock-store), mock-down $(drill mock-down)"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not (d["schema"]=="scs.fleet_store/1" and d["store_id"]=="mock-down" and d["up"] is True and d["snapshot_present"] is True and d["stale"] is False))' "$W/drill.json" || die "privacy breach: drilldown mock-down JSON unexpected"
[[ $(drill no-such-store) == "404 null" ]] || die "privacy breach: drilldown no-such-store is not 404"
echo "privacy breach: /api/fleet/stores/mock-store 200 privacy_ok false, mock-down 200 privacy_ok true, no-such-store 404"
[[ $(store_page mock-store) == "200 breach" && $(store_page mock-down) == "200 clean" ]] || die "privacy breach: drilldown page mock-store $(store_page mock-store), mock-down $(store_page mock-down)"
[[ $(store_page no-such-store) == "404 clean" ]] || die "privacy breach: /fleet/stores/no-such-store is not 404"
echo "privacy breach: /fleet/stores/mock-store 200 with breach banner, mock-down 200 clean, no-such-store 404"
curl -sf http://127.0.0.1:8090/fleet/stores/mock-store | grep -q '<a href="/fleet/alerts?store=mock-store">alerts triage (1 active)</a>' || die "privacy breach: /fleet/stores/mock-store missing the alerts triage link with (1 active)"
curl -sf http://127.0.0.1:8090/fleet/stores/mock-down | grep -q '<a href="/fleet/alerts?store=mock-down">alerts triage</a>' || die "privacy breach: /fleet/stores/mock-down missing the alerts triage link or shows a badge"
echo "privacy breach: /fleet/stores/mock-store links alerts triage (1 active), mock-down links alerts triage without a badge"
echo "privacy breach: /api/fleet/alerts -> $(alerts_api '')"
[[ $(alerts_api '') == '200 1 ["mock-store"] ["mock-store"]' ]] || die "privacy breach: /api/fleet/alerts unexpected: $(alerts_api '')"
[[ $(alerts_api '?store=mock-store') == '200 1 ["mock-store"] ["mock-store"]' ]] || die "privacy breach: /api/fleet/alerts?store=mock-store unexpected: $(alerts_api '?store=mock-store')"
[[ $(alerts_api '?store=mock-down') == '200 0 [] []' ]] || die "privacy breach: /api/fleet/alerts?store=mock-down unexpected: $(alerts_api '?store=mock-down')"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not (d["schema"]=="scs.fleet_alerts/1" and d["store"]=="mock-down" and d["snapshot_present"] is True and d["stale"] is False))' "$W/alerts.json" || die "privacy breach: /api/fleet/alerts JSON unexpected"
echo "privacy breach: /api/fleet/alerts 200 count 1 breach [mock-store]; ?store=mock-store same; ?store=mock-down count 0 breach []"
[[ $(rollup) == '200 2 ["mock-store"] 1 1 false' ]] || die "privacy breach: /api/fleet/summary unexpected: $(rollup)"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not (d["schema"]=="scs.fleet_rollup/1" and d["snapshot_present"] is True and d["generated_at"] and d["stores_ok"]+d["stores_degraded"]+d["stores_offline"]==2))' "$W/rollup.json" || die "privacy breach: /api/fleet/summary JSON unexpected"
echo "privacy breach: /api/fleet/summary 200 stores 2, breach [mock-store], 1 active alert, 1 critical"
curl -sf http://127.0.0.1:8090/fleet/alerts | grep -q '<a href="/fleet/alerts.csv">CSV</a>' || die "privacy breach: /fleet/alerts does not link to /fleet/alerts.csv"
[[ $(alerts_csv '') == "200 store_id,key,since|mock-store,privacy,"* && $(alerts_csv '?store=mock-store') == "$(alerts_csv '')" ]] || die "privacy breach: /fleet/alerts.csv unexpected: $(alerts_csv '')"
[[ $(alerts_csv '?store=mock-down') == "200 store_id,key,since" ]] || die "privacy breach: /fleet/alerts.csv?store=mock-down unexpected: $(alerts_csv '?store=mock-down')"
echo "privacy breach: /fleet/alerts links CSV; /fleet/alerts.csv 200 mock-store,privacy row; ?store=mock-store same; ?store=mock-down header only"
curl -sf http://127.0.0.1:8090/fleet | grep -q '<a href="/fleet/stores.csv">stores CSV</a>' || die "privacy breach: /fleet does not link to /fleet/stores.csv"
[[ $(stores_csv) == "200 store_id,state,open,cap_share,oldest_open_age_s,privacy_ok,active_alerts|mock-store,ok,"*",False,1|mock-down,ok,"*",True,0" ]] || die "privacy breach: /fleet/stores.csv unexpected: $(stores_csv)"
echo "privacy breach: /fleet links stores CSV; /fleet/stores.csv 200 mock-store privacy_ok False 1 alert, mock-down True 0"
[[ $(state_ids '/api/fleet?state=breach') == "200 mock-store" && $(state_ids '/fleet/stores.csv?state=breach') == "200 mock-store" ]] || die "privacy breach: ?state=breach unexpected: $(state_ids '/api/fleet?state=breach') / $(state_ids '/fleet/stores.csv?state=breach')"
[[ $(state_ids '/api/fleet?state=ok') == "200 mock-down,mock-store" ]] || die "privacy breach: /api/fleet?state=ok unexpected: $(state_ids '/api/fleet?state=ok')"
[[ $(page_code '/fleet?state=breach') == 200 ]] || die "privacy breach: /fleet?state=breach is not 200"
curl -sf 'http://127.0.0.1:8090/fleet?state=breach' | grep -q '<a href="/fleet/stores.csv?state=breach">stores CSV</a>' || die "privacy breach: /fleet?state=breach CSV link lost the filter"
[[ $(page_code '/fleet?state=bogus') == 400 && $(state_ids '/api/fleet?state=bogus') == "400 " && $(state_ids '/fleet/stores.csv?state=bogus') == "400 " ]] || die "privacy breach: unknown ?state= is not 400 on all three"
echo "privacy breach: ?state=breach -> mock-store on /api/fleet and /fleet/stores.csv; ?state=ok -> both (mock-store state ok, privacy breached); /fleet keeps filter in CSV link; unknown state 400"
[[ $(state_ids '/api/fleet?q=MOCK-ST') == "200 mock-store" && $(state_ids '/fleet/stores.csv?q=down') == "200 mock-down" ]] || die "privacy breach: ?q= store search unexpected on API or CSV"
[[ $(state_ids '/api/fleet?state=breach&q=down') == "200 " && $(state_ids '/api/fleet?q=nomatch') == "200 " ]] || die "privacy breach: ?q= combined with ?state= or no match unexpected"
curl -sf 'http://127.0.0.1:8090/fleet?q=mock' | grep -q 'name="q" placeholder="find store" value="mock"' || die "privacy breach: /fleet?q=mock search box missing or not filled"
curl -sf 'http://127.0.0.1:8090/fleet?q=mock' | grep -q '/fleet/stores/mock-down"' || die "privacy breach: /fleet?q=mock missing mock-down"
echo "privacy breach: ?q= search matches store ids case-insensitively on /fleet, /api/fleet and /fleet/stores.csv, combines with ?state=; search box filled"
[[ $(sort_ids '/api/fleet?sort=state') == "200 mock-store,mock-down" && $(sort_ids '/fleet/stores.csv?sort=state') == "200 mock-store,mock-down" ]] || die "privacy breach: ?sort=state unexpected: $(sort_ids '/api/fleet?sort=state')"
[[ $(sort_ids '/api/fleet?sort=store_id') == "200 mock-down,mock-store" && $(sort_ids '/api/fleet?sort=alerts') == "200 mock-store,mock-down" ]] || die "privacy breach: ?sort=store_id or alerts unexpected: $(sort_ids '/api/fleet?sort=alerts')"
[[ $(page_code '/api/fleet?sort=bogus') == 400 && $(page_code '/fleet?sort=') == 400 && $(page_code '/fleet/stores.csv?sort=bogus') == 400 ]] || die "privacy breach: unknown or empty ?sort= is not 400"
curl -sf 'http://127.0.0.1:8090/fleet?sort=state' | grep -q '<a href="/fleet/stores.csv?sort=state">stores CSV</a>' || die "privacy breach: /fleet?sort=state CSV link does not keep sort"
echo "privacy breach: ?sort=state and alerts put mock-store first, store_id order mock-down,mock-store on API and CSV; CSV link keeps sort; unknown/empty sort 400"
[[ $(state_ids '/api/fleet?min_alerts=1') == "200 mock-store" && $(state_ids '/fleet/stores.csv?min_alerts=1') == "200 mock-store" ]] || die "privacy breach: ?min_alerts=1 unexpected: $(state_ids '/api/fleet?min_alerts=1')"
[[ $(state_ids '/api/fleet?min_alerts=2') == "200 " && $(state_ids '/api/fleet?min_alerts=1&state=breach&q=MOCK') == "200 mock-store" && $(state_ids '/fleet/stores.csv?min_alerts=1&sort=store_id') == "200 mock-store" ]] || die "privacy breach: ?min_alerts= no-match or combined unexpected"
[[ $(page_code '/fleet?min_alerts=') == 400 && $(page_code '/api/fleet?min_alerts=-1') == 400 && $(page_code '/fleet/stores.csv?min_alerts=x') == 400 ]] || die "privacy breach: invalid ?min_alerts= is not 400 on all three"
curl -sf 'http://127.0.0.1:8090/fleet?state=breach&min_alerts=1' | grep -q '<a href="/fleet/stores.csv?state=breach&amp;min_alerts=1">stores CSV</a>' || die "privacy breach: /fleet?min_alerts=1 CSV link lost min_alerts"
curl -sf 'http://127.0.0.1:8090/fleet?min_alerts=1' | grep -q 'clear min alerts</a>' || die "privacy breach: /fleet?min_alerts=1 missing clear min alerts link"
echo "privacy breach: ?min_alerts=1 -> mock-store on /api/fleet and /fleet/stores.csv, =2 -> none; combines with ?state=, ?q= and ?sort=; /fleet keeps it in CSV link and shows clear link; invalid 400"
[[ $(state_ids '/api/fleet?limit=1') == "200 mock-store" && $(state_ids '/fleet/stores.csv?limit=1&sort=store_id') == "200 mock-down" ]] || die "privacy breach: ?limit=1 unexpected: $(state_ids '/api/fleet?limit=1') / $(state_ids '/fleet/stores.csv?limit=1&sort=store_id')"
[[ $(state_ids '/api/fleet?limit=5') == "200 mock-down,mock-store" && $(state_ids '/api/fleet?limit=1&min_alerts=1') == "200 mock-store" ]] || die "privacy breach: ?limit= above count or with ?min_alerts= unexpected"
[[ $(page_code '/fleet?limit=') == 400 && $(page_code '/api/fleet?limit=0') == 400 && $(page_code '/fleet/stores.csv?limit=x') == 400 ]] || die "privacy breach: invalid ?limit= is not 400 on all three"
curl -sf 'http://127.0.0.1:8090/fleet?min_alerts=1&limit=1' | grep -q '<a href="/fleet/stores.csv?min_alerts=1&amp;limit=1">stores CSV</a>' || die "privacy breach: /fleet?limit=1 CSV link lost limit"
curl -sf 'http://127.0.0.1:8090/fleet?limit=1' | grep -q 'clear limit</a>' || die "privacy breach: /fleet?limit=1 missing clear limit link"
echo "privacy breach: ?limit=1 caps /api/fleet and /fleet/stores.csv after sorting; combines with ?min_alerts=; /fleet keeps it in CSV link and shows clear link; invalid 400"
[[ $(state_ids '/api/fleet?offset=1') == "200 mock-down" && $(state_ids '/fleet/stores.csv?offset=1&limit=1') == "200 mock-down" && $(state_ids '/api/fleet?offset=0') == "200 mock-down,mock-store" ]] || die "privacy breach: ?offset= unexpected: $(state_ids '/api/fleet?offset=1')"
[[ $(state_ids '/api/fleet?offset=5') == "200 " ]] || die "privacy breach: ?offset= past the end is not an empty list"
[[ $(page_code '/fleet?offset=') == 400 && $(page_code '/api/fleet?offset=-1') == 400 && $(page_code '/fleet/stores.csv?offset=x') == 400 ]] || die "privacy breach: invalid ?offset= is not 400 on all three"
curl -sf 'http://127.0.0.1:8090/fleet?limit=1' | grep -q '<a href="/fleet?limit=1&amp;offset=1">next</a>' || die "privacy breach: /fleet?limit=1 missing next link"
curl -sf 'http://127.0.0.1:8090/fleet?limit=1&offset=1' | grep -q '<a href="/fleet?limit=1">prev</a>' || die "privacy breach: /fleet?limit=1&offset=1 missing prev link"
echo "privacy breach: ?offset=1 skips the first store on /api/fleet and with ?limit=1 on CSV; past the end empty; /fleet shows next/prev; invalid 400"
[[ $(alerts_api '?offset=1') == '200 0 ["mock-store"] []' && $(alerts_api '?offset=0') == '200 1 ["mock-store"] ["mock-store"]' && $(alerts_csv '?offset=1') == "200 store_id,key,since" ]] || die "privacy breach: alerts ?offset= unexpected: $(alerts_api '?offset=1')"
[[ $(page_code '/fleet/alerts?offset=') == 400 && $(page_code '/api/fleet/alerts?offset=-1') == 400 && $(page_code '/fleet/alerts.csv?offset=x') == 400 ]] || die "privacy breach: invalid alerts ?offset= is not 400 on all three"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?limit=1' | grep -q 'alerts 1-1 of 1' || die "privacy breach: /fleet/alerts?limit=1 missing alerts X-Y of N line"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?offset=1&limit=1' | grep -q '<a href="/fleet/alerts?limit=1">prev</a>' || die "privacy breach: /fleet/alerts?offset=1&limit=1 missing prev link"
echo "privacy breach: alerts ?offset=1 past the one alert gives none, offset=0 keeps it; /fleet/alerts shows alerts X-Y of N and prev; invalid 400"
[[ $(alerts_api '?q=PRIV') == '200 1 ["mock-store"] ["mock-store"]' && $(alerts_api '?q=nomatch') == '200 0 ["mock-store"] []' ]] || die "privacy breach: /api/fleet/alerts ?q= unexpected: $(alerts_api '?q=PRIV') / $(alerts_api '?q=nomatch')"
[[ $(alerts_api '?severity=warn&q=mock') == '200 0 ["mock-store"] []' && $(alerts_api '?severity=critical&q=mock') == '200 1 ["mock-store"] ["mock-store"]' ]] || die "privacy breach: /api/fleet/alerts ?q= with ?severity= unexpected"
[[ $(curl -s 'http://127.0.0.1:8090/fleet/alerts.csv?q=mock' | grep -c mock-store) == 1 && $(curl -s 'http://127.0.0.1:8090/fleet/alerts.csv?q=nomatch' | grep -c mock-store) == 0 ]] || die "privacy breach: /fleet/alerts.csv ?q= unexpected"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?q=mock' | grep -q 'name="q" placeholder="find alert" value="mock"' || die "privacy breach: /fleet/alerts?q=mock search box missing or not filled"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?q=mock' | grep -q '<a href="/fleet/alerts.csv?q=mock">CSV</a>' || die "privacy breach: /fleet/alerts?q=mock CSV link does not keep q"
echo "privacy breach: ?q= alert search matches store id or key on /fleet/alerts, /api/fleet/alerts and /fleet/alerts.csv, combines with ?severity=; search box and CSV link keep q"
alert_sorted() { curl -s "http://127.0.0.1:8090/api/fleet/alerts$1" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("sort"), d.get("count"), sorted(a["key"] for a in d.get("alerts", [])))'; }
[[ $(alert_sorted '?sort=severity') == "severity 1 ['privacy']" && $(alert_sorted '?sort=newest&severity=critical&q=mock') == "newest 1 ['privacy']" ]] || die "privacy breach: /api/fleet/alerts ?sort= unexpected: $(alert_sorted '?sort=severity')"
[[ $(curl -s 'http://127.0.0.1:8090/fleet/alerts.csv?sort=oldest' | grep -c mock-store) == 1 ]] || die "privacy breach: /fleet/alerts.csv?sort=oldest missing the privacy row"
[[ $(page_code '/api/fleet/alerts?sort=bogus') == 400 && $(page_code '/fleet/alerts?sort=') == 400 && $(page_code '/fleet/alerts.csv?sort=since') == 400 ]] || die "privacy breach: unknown or empty alerts ?sort= is not 400"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?sort=oldest' | grep -q '<a href="/fleet/alerts.csv?sort=oldest">CSV</a>' || die "privacy breach: /fleet/alerts?sort=oldest CSV link does not keep sort"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?sort=oldest' | grep -q 'sort by: ' || die "privacy breach: /fleet/alerts?sort=oldest missing the sort strip"
echo "privacy breach: alerts ?sort= severity/newest keep the privacy alert and echo sort; CSV sorted; sort strip and CSV link keep sort; unknown/empty sort 400"
store_alert_qs() { curl -s "http://127.0.0.1:8090/api/fleet/stores/mock-store/alerts$1" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("count"), d.get("q_filter"), d.get("sort"))'; }
[[ $(store_alert_qs '?q=PRIV') == "1 PRIV None" && $(store_alert_qs '?q=nomatch') == "0 nomatch None" && $(store_alert_qs '?sort=newest') == "1 None newest" ]] || die "privacy breach: /api/fleet/stores/mock-store/alerts ?q=/?sort= unexpected: $(store_alert_qs '?q=PRIV')"
[[ $(curl -s 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts.csv?q=priv&sort=oldest' | grep -c privacy) == 1 && $(curl -s 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts.csv?q=nomatch' | grep -c privacy) == 0 ]] || die "privacy breach: /fleet/stores/mock-store/alerts.csv ?q= unexpected"
[[ $(page_code '/fleet/stores/mock-store/alerts?sort=bogus') == 400 && $(page_code '/api/fleet/stores/mock-store/alerts?sort=') == 400 && $(page_code '/fleet/stores/mock-store/alerts.csv?sort=store_id') == 400 ]] || die "privacy breach: unknown or empty per-store alerts ?sort= is not 400"
curl -sf 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts?q=priv&sort=oldest' | grep -q '<a href="/fleet/stores/mock-store/alerts.csv?q=priv&amp;sort=oldest">CSV</a>' || die "privacy breach: per-store alerts page CSV link does not keep q and sort"
curl -sf 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts?q=priv' | grep -q 'action="/fleet/stores/mock-store/alerts"' || die "privacy breach: per-store alerts page missing the search box"
echo "privacy breach: per-store alerts ?q= matches key and ?sort= works on JSON, CSV and page; links keep both; search box present; unknown/empty sort 400"
[[ $(store_alert_qs '?key=privacy') == "1 None None" && $(store_alert_qs '?key=priv') == "0 None None" && $(store_alert_qs '?key=PRIVACY') == "0 None None" ]] || die "privacy breach: /api/fleet/stores/mock-store/alerts ?key= unexpected: $(store_alert_qs '?key=privacy')"
[[ $(store_alert_qs '?key=privacy&severity=critical&q=priv&sort=newest') == "1 priv newest" && $(store_alert_qs '?key=privacy&severity=warn') == "0 None None" ]] || die "privacy breach: per-store alerts ?key= with other filters unexpected"
[[ $(curl -s 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts.csv?key=privacy' | grep -c privacy) == 1 && $(curl -s 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts.csv?key=disk' | grep -c privacy) == 0 ]] || die "privacy breach: /fleet/stores/mock-store/alerts.csv ?key= unexpected"
[[ $(page_code '/fleet/stores/mock-store/alerts?key=') == 400 && $(page_code '/api/fleet/stores/mock-store/alerts?key=') == 400 && $(page_code '/fleet/stores/mock-store/alerts.csv?key=') == 400 ]] || die "privacy breach: empty per-store alerts ?key= is not 400"
curl -sf 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts?key=privacy' | grep -q '<a href="/fleet/stores/mock-store/alerts.csv?key=privacy">CSV</a>' || die "privacy breach: per-store alerts page CSV link does not keep key"
echo "privacy breach: per-store alerts ?key= exact case-sensitive filter on JSON, CSV and page; combines with severity, q and sort; CSV link keeps key; empty key 400"
[[ $(store_alert_qs '?limit=1') == "1 None None" && $(store_alert_qs '?limit=1&sort=newest') == "1 None newest" && $(curl -s 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts.csv?limit=1' | grep -c privacy) == 1 ]] || die "privacy breach: per-store alerts ?limit=1 unexpected: $(store_alert_qs '?limit=1')"
[[ $(page_code '/fleet/stores/mock-store/alerts?limit=') == 400 && $(page_code '/api/fleet/stores/mock-store/alerts?limit=0') == 400 && $(page_code '/fleet/stores/mock-store/alerts.csv?limit=x') == 400 ]] || die "privacy breach: invalid per-store alerts ?limit= is not 400 on all three"
curl -sf 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts?key=privacy&limit=1' | grep -q '<a href="/fleet/stores/mock-store/alerts.csv?key=privacy&amp;limit=1">CSV</a>' || die "privacy breach: per-store alerts page CSV link lost limit"
curl -sf 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts?limit=1' | grep -q 'clear limit</a>' || die "privacy breach: per-store alerts page ?limit=1 missing clear limit link"
echo "privacy breach: per-store alerts ?limit=1 caps JSON and CSV; page keeps it in CSV link and shows clear link; invalid 400"
[[ $(store_alert_qs '?offset=1') == "0 None None" && $(store_alert_qs '?offset=0') == "1 None None" && $(curl -s 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts.csv?offset=1' | grep -c privacy) == 0 ]] || die "privacy breach: per-store alerts ?offset= unexpected: $(store_alert_qs '?offset=1')"
[[ $(page_code '/fleet/stores/mock-store/alerts?offset=') == 400 && $(page_code '/api/fleet/stores/mock-store/alerts?offset=-1') == 400 && $(page_code '/fleet/stores/mock-store/alerts.csv?offset=x') == 400 ]] || die "privacy breach: invalid per-store alerts ?offset= is not 400 on all three"
curl -sf 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts?limit=1' | grep -q 'alerts 1-1 of 1' || die "privacy breach: per-store alerts page ?limit=1 missing alerts X-Y of N line"
curl -sf 'http://127.0.0.1:8090/fleet/stores/mock-store/alerts?offset=1&limit=1' | grep -q '<a href="/fleet/stores/mock-store/alerts?limit=1">prev</a>' || die "privacy breach: per-store alerts page ?offset=1&limit=1 missing prev link"
echo "privacy breach: per-store alerts ?offset=1 past the one alert gives none, offset=0 keeps it; page shows alerts X-Y of N and prev; invalid 400"
page_meta() { curl -s "http://127.0.0.1:8090$1" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("offset"), d.get("limit"), d.get("total"), d.get("has_more"))'; }
[[ $(page_meta /api/fleet) == "0 None 2 False" && $(page_meta '/api/fleet?limit=1') == "0 1 2 True" && $(page_meta '/api/fleet?limit=1&offset=1') == "1 1 2 False" ]] || die "privacy breach: /api/fleet pagination metadata unexpected: $(page_meta '/api/fleet?limit=1')"
[[ $(page_meta /api/fleet/alerts) == "0 None 1 False" && $(page_meta '/api/fleet/alerts?offset=1') == "1 None 1 False" && $(page_meta /api/fleet/stores/mock-store/alerts) == "0 None 1 False" && $(page_meta '/api/fleet/stores/mock-store/alerts?limit=1') == "0 1 1 False" ]] || die "privacy breach: alerts pagination metadata unexpected: $(page_meta /api/fleet/alerts)"
echo "privacy breach: /api/fleet, /api/fleet/alerts and per-store alerts JSON carry offset, limit, total and has_more"
page_hdr() { curl -sD - -o /dev/null "http://127.0.0.1:8090$1" | tr -d '\r' | awk 'tolower($1) ~ /^x-(total-count|offset|has-more|limit):/ {printf "%s%s ", $1, $2}'; }
for p in /api/fleet /fleet/stores.csv; do [[ $(page_hdr $p) == "X-Total-Count:2 X-Offset:0 X-Has-More:false " && $(page_hdr "$p?limit=1") == "X-Total-Count:2 X-Offset:0 X-Has-More:true X-Limit:1 " ]] || die "privacy breach: $p pagination headers unexpected: $(page_hdr "$p?limit=1")"; done
for p in /api/fleet/alerts /fleet/alerts.csv /api/fleet/stores/mock-store/alerts /fleet/stores/mock-store/alerts.csv; do [[ $(page_hdr $p) == "X-Total-Count:1 X-Offset:0 X-Has-More:false " && $(page_hdr "$p?offset=1") == "X-Total-Count:1 X-Offset:1 X-Has-More:false " ]] || die "privacy breach: $p pagination headers unexpected: $(page_hdr $p)"; done
[[ -z $(page_hdr '/api/fleet?offset=-1') && -z $(page_hdr '/fleet/alerts.csv?limit=0') ]] || die "privacy breach: 400 responses carry pagination headers"
echo "privacy breach: six paginated CSV and JSON endpoints send X-Total-Count, X-Offset and X-Has-More, plus X-Limit when limited"
page_link() { curl -sD - -o /dev/null "http://127.0.0.1:8090$1" | tr -d '\r' | awk 'tolower($1) == "link:" {sub(/^[^ ]+ /, ""); print}'; }
for p in /api/fleet /fleet/stores.csv; do [[ $(page_link "$p?limit=1") == "<$p?limit=1&offset=1>; rel=\"next\", <$p?limit=1&offset=1>; rel=\"last\"" && $(page_link "$p?limit=1&offset=1") == "<$p?limit=1&offset=0>; rel=\"first\", <$p?limit=1&offset=0>; rel=\"prev\"" && -z $(page_link $p) ]] || die "privacy breach: $p Link header unexpected: $(page_link "$p?limit=1")"; done
for p in /api/fleet/alerts /fleet/alerts.csv /api/fleet/stores/mock-store/alerts /fleet/stores/mock-store/alerts.csv; do [[ -z $(page_link "$p?limit=1") && $(page_link "$p?limit=1&offset=1") == "<$p?limit=1&offset=0>; rel=\"first\", <$p?limit=1&offset=0>; rel=\"prev\"" ]] || die "privacy breach: $p Link header unexpected: $(page_link "$p?limit=1&offset=1")"; done
[[ -z $(page_link '/api/fleet?limit=1&offset=-1') ]] || die "privacy breach: 400 response carries a Link header"
echo "privacy breach: six paginated CSV and JSON endpoints send relative Link rel=first, prev, next and last when limited"
head_same() { g=$(curl -sD - -o /dev/null "http://127.0.0.1:8090$1" | tr -d '\r' | grep -viE '^(date|server|etag):'); h=$(curl -sI "http://127.0.0.1:8090$1" | tr -d '\r' | grep -viE '^(date|server|etag):'); b=$(curl -sI "http://127.0.0.1:8090$1" | awk 'BEGIN{n=0} /^\r?$/ {n=1; next} n {c++} END {print c+0}'); [[ "$g" == "$h" && "$b" == 0 ]]; }
for p in /api/fleet '/api/fleet?limit=1' '/api/fleet?limit=0' /fleet/stores.csv '/fleet/stores.csv?limit=1&offset=1' /api/fleet/alerts '/fleet/alerts.csv?offset=-1' /api/fleet/stores/mock-store/alerts '/fleet/stores/mock-store/alerts.csv?limit=1' /fleet/stores/nope/alerts.csv; do head_same "$p" || die "privacy breach: HEAD $p differs from GET or has a body"; done
echo "privacy breach: HEAD on the six paginated CSV and JSON endpoints returns the GET status and headers with no body"
etag_of() { curl -sD - -o /dev/null "http://127.0.0.1:8090$1" | tr -d '\r' | awk 'tolower($1) == "etag:" {print $2}'; }
inm_code() { curl -s -o /dev/null -w '%{http_code}' -H "If-None-Match: $2" "http://127.0.0.1:8090$1"; }
inm_ok() { for _ in 1 2 3 4 5 6 7 8; do e=$(etag_of "$1"); c=$(inm_code "$1" "${2//E/$e}"); [[ $c == 304 ]] && return 0; [[ $(etag_of "$1") == "$e" ]] && return 1; done; return 1; }
for p in /api/fleet /fleet/stores.csv /api/fleet/alerts /fleet/alerts.csv /api/fleet/stores/mock-store/alerts /fleet/stores/mock-store/alerts.csv; do e=$(etag_of "$p?limit=1"); etag_re='"[0-9a-f]{16}"'; [[ $e =~ $etag_re && $(inm_code "$p?limit=1" '"0000000000000000"') == 200 ]] && inm_ok "$p?limit=1" E && inm_ok "$p?limit=1" "W/E" && inm_ok "$p?limit=1" '*' || die "privacy breach: $p ETag/If-None-Match unexpected: $e"; done
[[ -z $(etag_of '/api/fleet?limit=0') ]] || die "privacy breach: 400 response carries an ETag"
echo "privacy breach: six paginated CSV and JSON endpoints send a quoted SHA-256 ETag and answer 304 to a matching If-None-Match"
cc_of() { curl -sD - -o /dev/null "$@" | tr -d '\r' | awk 'tolower($1) == "cache-control:" {print $2}'; }
allow_of() { curl -s -o /dev/null -w '%{http_code} ' -X "$2" -D - "http://127.0.0.1:8090$1" | tr -d '\r' | awk 'NR == 1 {printf "%s ", $2} tolower($1) == "allow:" {sub(/^[^ ]+ /, ""); printf "%s", $0}'; }
for p in /api/fleet /fleet/stores.csv /api/fleet/alerts /fleet/alerts.csv /api/fleet/stores/mock-store/alerts /fleet/stores/mock-store/alerts.csv; do [[ $(cc_of "http://127.0.0.1:8090$p") == no-cache && $(cc_of -I "http://127.0.0.1:8090$p") == no-cache ]] || die "privacy breach: $p Cache-Control is not no-cache"; for m in POST PUT DELETE; do [[ $(allow_of "$p" $m) == "405 GET, HEAD, OPTIONS" ]] || die "privacy breach: $m $p is not 405 with Allow: GET, HEAD, OPTIONS: $(allow_of "$p" $m)"; done; done
[[ $(cc_of 'http://127.0.0.1:8090/api/fleet?limit=0') == no-store && $(allow_of /fleet POST) == "501 " ]] || die "privacy breach: error Cache-Control or POST /fleet changed"
echo "privacy breach: six paginated CSV and JSON endpoints send Cache-Control: no-cache and answer 405 with Allow: GET, HEAD, OPTIONS to POST, PUT and DELETE"
opts_of() { curl -s -o /dev/null -w 'size=%{size_download}' -X OPTIONS -D - "http://127.0.0.1:8090$1" | tr -d '\r' | awk 'NR == 1 {printf "%s ", $2} /^size=/ {sub(/^size=/, ""); printf "%s ", $0} tolower($1) == "allow:" {sub(/^[^ ]+ /, ""); printf "%s", $0}' | sed 's/ *$//'; }
nosniff_of() { curl -s -o /dev/null -X "$2" -D - "http://127.0.0.1:8090$1" | tr -d '\r' | awk 'tolower($1) == "x-content-type-options:" {print $2}'; }
for p in /api/fleet /fleet/stores.csv /api/fleet/alerts /fleet/alerts.csv /api/fleet/stores/mock-store/alerts /fleet/stores/mock-store/alerts.csv; do [[ $(opts_of "$p") == "204 GET, HEAD, OPTIONS0" && $(nosniff_of "$p" GET) == nosniff && $(nosniff_of "$p" OPTIONS) == nosniff && $(nosniff_of "$p" POST) == nosniff ]] || die "privacy breach: $p OPTIONS or nosniff unexpected: $(opts_of "$p")"; done
[[ $(opts_of /fleet) == 501* && $(nosniff_of /fleet GET) == nosniff && $(nosniff_of '/api/fleet?limit=0' GET) == nosniff && $(nosniff_of /no-such-route GET) == nosniff ]] || die "privacy breach: OPTIONS /fleet or nosniff on other responses unexpected"
echo "privacy breach: OPTIONS on the six paginated CSV and JSON endpoints answers 204 with Allow: GET, HEAD, OPTIONS; all responses send X-Content-Type-Options: nosniff"
hdr_of() { curl -sD - -o /dev/null -X "$2" "http://127.0.0.1:8090$1" | tr -d '\r' | awk -v n="$3" 'tolower($1) == n ":" {sub(/^[^ ]+ /, ""); print}'; }
[[ $(hdr_of /fleet/stores.csv GET content-disposition) == 'attachment; filename="stores.csv"' && $(hdr_of /fleet/stores.csv HEAD content-disposition) == 'attachment; filename="stores.csv"' && $(hdr_of /fleet/alerts.csv GET content-disposition) == 'attachment; filename="alerts.csv"' && $(hdr_of /fleet/stores/mock-store/alerts.csv GET content-disposition) == 'attachment; filename="mock-store-alerts.csv"' ]] || die "privacy breach: CSV Content-Disposition unexpected: $(hdr_of /fleet/stores.csv GET content-disposition)"
for p in /api/fleet /api/fleet/alerts /api/fleet/stores/mock-store/alerts /fleet '/fleet/stores.csv?limit=0'; do [[ -z $(hdr_of "$p" GET content-disposition) ]] || die "privacy breach: $p unexpectedly sends Content-Disposition"; done
for p in /fleet /api/fleet /fleet/stores.csv /fleet/alerts.csv '/api/fleet?limit=0' /no-such-route; do [[ $(hdr_of "$p" GET x-frame-options) == DENY && $(hdr_of "$p" GET referrer-policy) == no-referrer && $(hdr_of "$p" GET x-content-type-options) == nosniff ]] || die "privacy breach: $p missing browser security headers"; done
echo "privacy breach: CSV endpoints send Content-Disposition attachment filenames; all responses send X-Frame-Options: DENY and Referrer-Policy: no-referrer"
[[ $(alerts_api '?key=privacy') == '200 1 ["mock-store"] ["mock-store"]' && $(alerts_api '?key=priv') == '200 0 ["mock-store"] []' && $(alerts_api '?key=disk') == '200 0 ["mock-store"] []' ]] || die "privacy breach: /api/fleet/alerts ?key= unexpected: $(alerts_api '?key=privacy')"
[[ $(alerts_api '?key=privacy&severity=critical&sort=newest') == '200 1 ["mock-store"] ["mock-store"]' && $(alerts_api '?key=privacy&severity=warn') == '200 0 ["mock-store"] []' ]] || die "privacy breach: /api/fleet/alerts ?key= with severity unexpected"
[[ $(curl -s 'http://127.0.0.1:8090/fleet/alerts.csv?key=privacy' | grep -c mock-store) == 1 && $(curl -s 'http://127.0.0.1:8090/fleet/alerts.csv?key=disk' | grep -c mock-store) == 0 ]] || die "privacy breach: /fleet/alerts.csv ?key= unexpected"
[[ $(page_code '/fleet/alerts?key=') == 400 && $(page_code '/api/fleet/alerts?key=') == 400 && $(page_code '/fleet/alerts.csv?key=') == 400 ]] || die "privacy breach: empty ?key= is not 400"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?key=privacy' | grep -q '<a href="/fleet/alerts.csv?key=privacy">CSV</a>' || die "privacy breach: /fleet/alerts?key=privacy CSV link does not keep key"
echo "privacy breach: ?key= exact alert-key filter on /fleet/alerts, /api/fleet/alerts and /fleet/alerts.csv; combines with ?severity=; CSV link keeps key; empty key 400"
[[ $(alerts_api '?limit=1') == '200 1 ["mock-store"] ["mock-store"]' && $(alerts_csv '?limit=1&sort=newest') == "200 store_id,key,since|mock-store,privacy,"* ]] || die "privacy breach: alerts ?limit=1 unexpected: $(alerts_api '?limit=1') / $(alerts_csv '?limit=1&sort=newest')"
[[ $(page_code '/fleet/alerts?limit=') == 400 && $(page_code '/api/fleet/alerts?limit=0') == 400 && $(page_code '/fleet/alerts.csv?limit=x') == 400 ]] || die "privacy breach: invalid alerts ?limit= is not 400 on all three"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?key=privacy&limit=1' | grep -q '<a href="/fleet/alerts.csv?key=privacy&amp;limit=1">CSV</a>' || die "privacy breach: /fleet/alerts?limit=1 CSV link lost limit"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?limit=1' | grep -q 'clear limit</a>' || die "privacy breach: /fleet/alerts?limit=1 missing clear limit link"
echo "privacy breach: ?limit=1 caps /api/fleet/alerts (count 1) and /fleet/alerts.csv; /fleet/alerts keeps it in CSV link and shows clear link; invalid 400"
curl -sf http://127.0.0.1:8090/fleet | grep -q '<a href="/fleet?state=breach">breach 1</a>' || die "privacy breach: /fleet summary strip missing the breach 1 filter link"
curl -sf http://127.0.0.1:8090/fleet | grep -q '<a href="/fleet?state=ok">ok 2</a>' || die "privacy breach: /fleet summary strip missing the ok 2 filter link"
echo "privacy breach: /fleet summary strip links breach 1 and ok 2 to the state filters"
[[ $(sev_count '/api/fleet/alerts?severity=critical') == "200 1" && $(sev_count '/fleet/alerts.csv?severity=critical') == "200 1" ]] || die "privacy breach: ?severity=critical unexpected: $(sev_count '/api/fleet/alerts?severity=critical')"
[[ $(sev_count '/api/fleet/alerts?severity=warn') == "200 0" && $(sev_count '/api/fleet/alerts?store=mock-down&severity=critical') == "200 0" ]] || die "privacy breach: ?severity=warn or store+severity unexpected"
curl -sf 'http://127.0.0.1:8090/fleet/alerts?severity=critical' | grep -q '<a href="/fleet/alerts.csv?severity=critical">CSV</a>' || die "privacy breach: /fleet/alerts?severity=critical CSV link lost the filter"
[[ $(page_code '/fleet/alerts?severity=bogus') == 400 && $(sev_count '/api/fleet/alerts?severity=') == "400 -" && $(page_code '/fleet/alerts.csv?severity=bogus') == 400 ]] || die "privacy breach: unknown or empty ?severity= is not 400"
echo "privacy breach: ?severity=critical -> 1 alert on API and CSV; warn 0; ?store=mock-down&severity=critical 0; CSV link keeps filter; unknown/empty severity 400"
for want in '<a href="/fleet/alerts">all 1</a>' '<a href="/fleet/alerts?severity=critical">critical 1</a>' '<a href="/fleet/alerts?severity=warn">warn 0</a>'; do
  curl -sf http://127.0.0.1:8090/fleet/alerts | grep -qF "$want" || die "privacy breach: /fleet/alerts severity strip missing $want"
done
curl -sf 'http://127.0.0.1:8090/fleet/alerts?store=mock-store' | grep -qF '<a href="/fleet/alerts?store=mock-store&amp;severity=critical">critical 1</a>' || die "privacy breach: /fleet/alerts?store=mock-store severity strip lost the store filter"
echo "privacy breach: /fleet/alerts severity strip links all 1, critical 1, warn 0, keeping ?store=mock-store"
curl -sf http://127.0.0.1:8090/fleet/stores/mock-store | grep -q '<a href="/fleet/stores/mock-store/alerts.csv">alerts CSV</a>' || die "privacy breach: /fleet/stores/mock-store does not link its alerts CSV"
[[ $(store_alerts_csv mock-store) == "200 store_id,key,since|mock-store,privacy,"* ]] || die "privacy breach: /fleet/stores/mock-store/alerts.csv unexpected: $(store_alerts_csv mock-store)"
[[ $(store_alerts_csv mock-store '?severity=critical') == "$(store_alerts_csv mock-store)" ]] || die "privacy breach: mock-store alerts CSV ?severity=critical unexpected"
[[ $(store_alerts_csv mock-down) == "200 store_id,key,since" && $(store_alerts_csv mock-store '?severity=warn') == "200 store_id,key,since" ]] || die "privacy breach: mock-down or ?severity=warn alerts CSV not header only"
[[ $(store_alerts_csv no-such-store) == "404 unknown store" ]] || die "privacy breach: unknown store alerts CSV is not 404 plain text"
[[ $(page_code '/fleet/stores/mock-store/alerts.csv?severity=bogus') == 400 ]] || die "privacy breach: store alerts CSV unknown severity is not 400"
echo "privacy breach: /fleet/stores/mock-store links alerts CSV; mock-store CSV has its privacy row (critical same); mock-down and warn header only; unknown store 404; bad severity 400"
[[ $(store_alerts_api mock-store) == "200 mock-store 1 privacy" && $(store_alerts_api mock-store '?severity=critical') == "200 mock-store 1 privacy" ]] || die "privacy breach: /api/fleet/stores/mock-store/alerts unexpected: $(store_alerts_api mock-store)"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(d.get("schema")!="scs.fleet_alerts/1")' "$W/store_alerts.json" || die "privacy breach: store alerts JSON schema unexpected"
[[ $(store_alerts_api mock-store '?severity=warn') == "200 mock-store 0 -" && $(store_alerts_api mock-down) == "200 mock-down 0 -" ]] || die "privacy breach: mock-store warn or mock-down alerts JSON unexpected"
[[ $(store_alerts_api no-such-store) == "404 unknown store - -" && $(page_code '/api/fleet/stores/mock-store/alerts?severity=') == 400 ]] || die "privacy breach: store alerts JSON 404/400 unexpected"
[[ $(drill mock-store) == "200 false" ]] || die "privacy breach: /api/fleet/stores/mock-store drilldown broke"
echo "privacy breach: /api/fleet/stores/mock-store/alerts 200 count 1 privacy (critical same), warn 0, mock-down 0; unknown store 404; empty severity 400; drilldown JSON intact"
curl -sf http://127.0.0.1:8090/fleet/stores/mock-store | grep -q '<a href="/fleet/stores/mock-store/alerts">store alerts</a>' || die "privacy breach: /fleet/stores/mock-store does not link store alerts"
for want in '<a href="/fleet/stores/mock-store">back to store</a>' '<a href="/fleet/stores/mock-store/alerts.csv">CSV</a>' '<a href="/fleet/stores/mock-store/alerts?severity=critical">critical 1</a>' '<b>PRIVACY BREACH</b>'; do
  curl -sf http://127.0.0.1:8090/fleet/stores/mock-store/alerts | grep -qF "$want" || die "privacy breach: /fleet/stores/mock-store/alerts missing $want"
done
[[ $(page_code '/fleet/stores/mock-store/alerts?severity=warn') == 200 && $(page_code '/fleet/stores/mock-down/alerts') == 200 ]] || die "privacy breach: store alerts page warn or mock-down not 200"
[[ $(page_code '/fleet/stores/no-such-store/alerts') == 404 && $(page_code '/fleet/stores/mock-store/alerts?severity=bogus') == 400 ]] || die "privacy breach: store alerts page 404/400 unexpected"
echo "privacy breach: /fleet/stores/mock-store/alerts 200 strip critical 1, breach banner, CSV link; linked from store page; mock-down 200; unknown store 404; bad severity 400"
curl -sf http://127.0.0.1:8090/fleet | grep -q '<a href="/fleet/alerts">alerts triage</a>' || die "privacy breach: /fleet does not link to /fleet/alerts"
[[ $(alerts_page '') == "200 breach active yes" ]] || die "privacy breach: /fleet/alerts unexpected: $(alerts_page '')"
[[ $(alerts_page '?store=mock-store') == "200 breach active yes" ]] || die "privacy breach: /fleet/alerts?store=mock-store unexpected: $(alerts_page '?store=mock-store')"
grep -q '<a href="/api/fleet/alerts?store=mock-store">JSON</a>' "$W/alerts.html" || die "privacy breach: /fleet/alerts?store=mock-store JSON link lost the filter"
[[ $(alerts_page '?store=mock-down') == "200 clean none no" ]] || die "privacy breach: /fleet/alerts?store=mock-down unexpected: $(alerts_page '?store=mock-down')"
grep -q 'mock-store' "$W/alerts.html" && die "privacy breach: /fleet/alerts?store=mock-down mentions mock-store"
echo "privacy breach: /fleet links /fleet/alerts; /fleet/alerts 200 breach banner + mock-store privacy alert; ?store=mock-store same; ?store=mock-down clean, no alerts"

echo "==> privacy recovery: mock-store reports privacy_ok true again"
rm -f "$W/breach"
wait_breach '[]'
for _ in $(seq 20); do [[ $(alerts_of mock-store privacy) == 0 ]] && break; sleep 2; done
[[ $(health_code) == 200 && $(hz_breach) == '[]' ]] || die "privacy recovery: /healthz $(health_code), privacy_breach $(hz_breach)"
curl -sf http://127.0.0.1:8090/fleet | grep -q 'privacy breach:</b>' && die "privacy recovery: /fleet still shows the privacy-breach banner"
[[ $(status_run "$W/status.txt") == 0 ]] || die "privacy recovery: fleet-status exit was not 0"
[[ $(preflight_rc --fail-on-alerts) == 0 && $(preflight_rc --fail-on-alerts --json) == 0 ]] || die "privacy recovery: fleet-preflight --fail-on-alerts did not exit 0"
[[ $(dash_health) == healthy ]] || die "privacy recovery: dashboard container health is $(dash_health)"
echo "privacy recovery: privacy_breach [] on /healthz and /api/fleet, banner gone, fleet-status exit 0, --fail-on-alerts exit 0"
metrics_breach 1 0 "privacy recovery"
echo "privacy recovery: /metrics scs_store_privacy_ok mock-store 1, scs_fleet_privacy_breach_count 0"
[[ $(metric 'scs_fleet_alerts_by_severity{severity="critical"}') == 0 && $(metric 'scs_fleet_stores_by_state{state="breach"}') == 0 ]] || die "privacy recovery: /metrics severity or state breakdown not cleared"
echo "privacy recovery: /metrics alerts_by_severity critical 0, stores_by_state breach 0"
[[ $(metric 'scs_fleet_alerts_by_key{key="privacy"}') == 0 ]] || die "privacy recovery: /metrics alerts_by_key privacy not cleared"
echo "privacy recovery: /metrics alerts_by_key privacy 0"
[[ $(drill mock-store) == "200 true" && $(drill no-such-store) == "404 null" ]] || die "privacy recovery: drilldown mock-store $(drill mock-store)"
echo "privacy recovery: /api/fleet/stores/mock-store 200 privacy_ok true, no-such-store 404"
[[ $(store_page mock-store) == "200 clean" && $(store_page no-such-store) == "404 clean" ]] || die "privacy recovery: drilldown page mock-store $(store_page mock-store)"
echo "privacy recovery: /fleet/stores/mock-store 200 breach banner cleared, no-such-store 404"
curl -sf http://127.0.0.1:8090/fleet/stores/mock-store | grep -q '<a href="/fleet/alerts?store=mock-store">alerts triage</a>' || die "privacy recovery: /fleet/stores/mock-store alerts triage link missing or still badged"
echo "privacy recovery: /fleet/stores/mock-store links alerts triage without a badge"
[[ $(alerts_api '') == '200 0 [] []' && $(alerts_api '?store=mock-store') == '200 0 [] []' ]] || die "privacy recovery: /api/fleet/alerts unexpected: $(alerts_api '')"
echo "privacy recovery: /api/fleet/alerts 200 count 0 breach [], ?store=mock-store count 0"
[[ $(rollup) == '200 2 [] 0 0 false' ]] || die "privacy recovery: /api/fleet/summary unexpected: $(rollup)"
echo "privacy recovery: /api/fleet/summary 200 stores 2, breach [], 0 active alerts"
[[ $(alerts_csv '') == "200 store_id,key,since" ]] || die "privacy recovery: /fleet/alerts.csv unexpected: $(alerts_csv '')"
echo "privacy recovery: /fleet/alerts.csv 200 header only"
[[ $(stores_csv) == "200 store_id,state,open,cap_share,oldest_open_age_s,privacy_ok,active_alerts|mock-store,ok,"*",True,0|mock-down,ok,"*",True,0" ]] || die "privacy recovery: /fleet/stores.csv unexpected: $(stores_csv)"
echo "privacy recovery: /fleet/stores.csv 200 both stores privacy_ok True, 0 alerts"
[[ $(store_alerts_csv mock-store) == "200 store_id,key,since" ]] || die "privacy recovery: mock-store alerts CSV unexpected: $(store_alerts_csv mock-store)"
echo "privacy recovery: /fleet/stores/mock-store/alerts.csv 200 header only"
[[ $(alerts_page '') == "200 clean none no" && $(alerts_page '?store=mock-store') == "200 clean none no" ]] || die "privacy recovery: /fleet/alerts unexpected: $(alerts_page '')"
echo "privacy recovery: /fleet/alerts 200 breach banner cleared, no active alerts"

echo "==> stale snapshot: stop the monitor and wait past the 4 s threshold"
"${COMPOSE[@]}" stop -t 5 fleet-monitor
sleep 7
check "monitor stopped" true
[[ $(health_code) == 503 ]] || die "/healthz was not 503 while the snapshot is stale"
wait_health unhealthy
echo "dashboard health: $(dash_health) (monitor stopped)"
[[ $(status_run "$W/status.txt") == 1 ]] || die "monitor stopped: fleet-status exit was not 1"
grep -q ', stale' "$W/status.txt" || die "monitor stopped: fleet-status did not report stale"
echo "monitor stopped: fleet-status exit 1, stale"

echo "==> recovery: restart the monitor"
"${COMPOSE[@]}" start fleet-monitor
for _ in $(seq 30); do
  sleep 2
  curl -sf http://127.0.0.1:8090/api/fleet > "$W/api.json" || continue
  python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["stale"] is not False)' "$W/api.json" && break
done
check "monitor restarted" false
[[ $(health_code) == 200 ]] || die "/healthz was not 200 after the monitor restarted"
wait_health healthy
echo "dashboard health: $(dash_health) (monitor restarted)"
echo "/healthz: 200 fresh -> 503 stale -> 200 recovered"
echo "==> fleet stack CI passed"
