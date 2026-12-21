#!/usr/bin/env bash
# Starts a digest-pinned Grafana, imports deploy/store/grafana-store-zero.json through its HTTP API and fails unless
# Grafana accepts it and serves back every panel, so a dashboard that does not load never reaches a store.
set -euo pipefail

IMAGE=grafana/grafana@sha256:d8ea37798ccc41061a62ab080f2676dda6bf7815558499f901bdb0f533a456fb  # 11.4.0
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PASS=$(head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n')
trap 'docker rm -f grafana-ci >/dev/null 2>&1 || true' EXIT

docker run -d --name grafana-ci -p 3000:3000 -e GF_SECURITY_ADMIN_PASSWORD="$PASS" "$IMAGE" >/dev/null
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:3000/api/health >/dev/null && break
  sleep 2
done
curl -sf http://127.0.0.1:3000/api/health >/dev/null || { docker logs grafana-ci | tail -20; echo "grafana did not start"; exit 1; }

body=$(python3 -c 'import json,sys; print(json.dumps({"dashboard": json.load(open(sys.argv[1])), "overwrite": True}))' \
  "$REPO/deploy/store/grafana-store-zero.json")
resp=$(curl -sS -u "admin:$PASS" -H 'Content-Type: application/json' -w '\n%{http_code}' \
  -d "$body" http://127.0.0.1:3000/api/dashboards/db)
code=${resp##*$'\n'}
echo "import: HTTP $code ${resp%$'\n'*}"
[[ $code == 200 ]] || { echo "Grafana refused the dashboard"; exit 1; }

panels=$(curl -sf -u "admin:$PASS" http://127.0.0.1:3000/api/dashboards/uid/store-zero \
  | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["dashboard"]["panels"]))')
want=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["panels"]))' "$REPO/deploy/store/grafana-store-zero.json")
[[ $panels == "$want" ]] || { echo "Grafana serves $panels panels, expected $want"; exit 1; }
echo "grafana import OK: $panels panels"
