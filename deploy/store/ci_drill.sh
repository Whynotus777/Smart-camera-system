#!/usr/bin/env bash
# Forced failover drill on one CI runner: a real primary stack (record + status) and a real standby stack, stub H.265
# cameras, no GPU. Stops the primary's recorder and status, times the standby's takeover against the ha settings,
# restarts the primary, checks the handback, and asserts the recording gap stays within budget. Writes the numbers to
# the job summary.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
W=${RUNNER_TEMP:-/tmp}/drill; mkdir -p "$W"
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
MEDIAMTX=https://github.com/bluenviron/mediamtx/releases/download/v1.22.1/mediamtx_v1.22.1_linux_amd64.tar.gz
MEDIAMTX_SHA=654fefeaefacec7af6b439ab918cddef24189111a50a6df23ee29aa0c0c31d13  # same pin as scripts/soak_store.py
export SCS_BASE=python:3.11-slim-bookworm SCS_ENGINE_DEPS=""
POLL_S=5; DOWN_POLLS=3; UP_POLLS=2; SEGMENT_S=10
TAKEOVER_BUDGET=$(((DOWN_POLLS + 1) * POLL_S + 5))  # down_polls x poll_s, one poll of slack, plus start-up
GAP_BUDGET=40                                       # seconds: detection plus camera reconnect and segment alignment
now() { date +%s.%N; }
since() { awk -v a="$1" -v b="$(now)" 'BEGIN { printf "%.1f", b - a }'; }
compose() {  # compose PROJECT ENV_FILE [args...]: one stack per project, each with its own env file (SCS_STORE)
  local project=$1 env_file=$2; shift 2
  sudo env SCS_BASE="$SCS_BASE" SCS_ENGINE_DEPS="$SCS_ENGINE_DEPS" SCS_ENV_FILE="$env_file" SCS_STORE="$(sed -n "s/^SCS_STORE=//p" "$env_file")" \
    docker compose -p "$project" -f "$REPO/deploy/store/compose.yaml" "$@"
}
state() { sudo cat /srv/scs-standby/ci-store/state/standby.json 2>/dev/null || echo '{}'; }
wait_state() {  # wait_state WANT TIMEOUT_S
  local t0; t0=$(now)
  until [[ $(state | python3 -c 'import json,sys; print(json.load(sys.stdin).get("state", ""))') == "$1" ]]; do
    awk -v a="$(since "$t0")" -v b="$2" 'BEGIN { exit !(a < b) }' || return 1
    sleep 0.5
  done
}
fail() {
  echo "DRILL FAIL: $*"
  compose primary "$W/primary.env" logs --tail 30 || true
  compose standby "$W/standby.env" --profile standby logs --tail 30 || true
  sudo find /srv/scs-standby /srv/scs -maxdepth 4 | head -40
  exit 1
}

sudo apt-get install -y -q python3-yaml ffmpeg >/dev/null
python3 "$REPO/deploy/store/ci_bundle.py" "$W/bundle"
curl -fsSL "$MEDIAMTX" -o "$W/mediamtx.tgz"; echo "$MEDIAMTX_SHA  $W/mediamtx.tgz" | sha256sum -c -
tar -xzf "$W/mediamtx.tgz" -C "$W" mediamtx
printf 'rtspTransports: [tcp]\nlogLevel: warn\npaths: {all_others: {}}\n' > "$W/mediamtx.yml"
"$W/mediamtx" "$W/mediamtx.yml" & sleep 2
for c in cam01 cam02; do
  ffmpeg -nostdin -v error -re -f lavfi -i testsrc2=size=1280x720:rate=15 -c:v libx265 -preset ultrafast \
    -x265-params keyint=15:min-keyint=15:bframes=0:log-level=error -f rtsp -rtsp_transport tcp "rtsp://127.0.0.1:8554/$c" &
done
sleep 3

cp "$W/bundle/store.env" "$W/primary.env"
sed "s/^SCS_STORE=.*/SCS_STORE=ci-store-standby/" "$W/bundle/store.env" > "$W/standby.env"
for n in 1 2 3; do compose primary "$W/primary.env" build >/dev/null && break; [[ $n -lt 3 ]] || exit 1; sleep $((5 * 4 ** (n - 1))); done

# primary: its own data root (/srv/scs) and the status port the standby polls
sudo install -d -m 0750 /srv/scs /srv/scs-standby
sudo cp "$W/bundle/store.yaml" "$REPO/configs/stores/ci-store.yaml"
compose primary "$W/primary.env" run --rm --no-deps status validate configs/stores/ci-store.yaml
compose primary "$W/primary.env" up -d record status
for _ in $(seq 1 90); do [[ $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8780/healthz) == 200 ]] && break; sleep 1; done

# standby: same cameras, its own data root, status on 8782 (host networking: one port per stack)
sudo tee "$REPO/configs/stores/ci-store-standby.yaml" >/dev/null <<YAML
extends: ci-store.yaml
data_root: /srv/scs-standby
dashboard: {host: 127.0.0.1, port: 8782}
ha: {mode: standby, peer_url: "http://127.0.0.1:8780", poll_s: $POLL_S, down_polls: $DOWN_POLLS, up_polls: $UP_POLLS}
YAML
compose standby "$W/standby.env" --profile standby up -d standby status
wait_state watching 60 || fail "standby never started watching"
sleep 25  # let the primary record a while
T_BEGIN=$(now)

compose primary "$W/primary.env" stop -t 2 record status >/dev/null; T_STOP=$(now)
wait_state active 90 || fail "standby did not take over"
TAKEOVER=$(since "$T_STOP")

sleep 30  # the standby records while the primary is down
compose primary "$W/primary.env" start record status >/dev/null; T_BACK=$(now)
wait_state watching 90 || fail "standby did not hand back"
HANDBACK=$(since "$T_BACK")
sleep 25
T_END=$(now)

sudo chmod -R a+rX /srv/scs /srv/scs-standby
GAPS=$(python3 "$REPO/deploy/store/drill_gap.py" $SEGMENT_S "$T_BEGIN" "$T_END" cam01,cam02 /srv/scs/ci-store /srv/scs-standby/ci-store)
WORST=$(python3 -c "import ast,sys; print(max(ast.literal_eval(sys.argv[1]).values()))" "$GAPS")
LEDGER=$(sudo cat /srv/scs-standby/ci-store/state/failover.jsonl | python3 -c 'import json,sys; print(" -> ".join(json.loads(l)["event"] for l in sys.stdin))')
OK=PASS
awk -v t="$TAKEOVER" -v b="$TAKEOVER_BUDGET" 'BEGIN { exit !(t <= b) }' || OK=FAIL
awk -v g="$WORST" -v b="$GAP_BUDGET" 'BEGIN { exit !(g <= b) }' || OK=FAIL
{
  echo "### Failover drill: $OK"
  echo "Primary recorder and status stopped, standby took over, primary restarted, standby handed back. Stub cameras, CPU image."
  echo; echo "| measure | value | budget |"; echo "|---|---|---|"
  echo "| takeover after the primary stopped | $TAKEOVER s | $TAKEOVER_BUDGET s (down_polls $DOWN_POLLS x poll_s $POLL_S + slack) |"
  echo "| handback after the primary returned | $HANDBACK s | up_polls $UP_POLLS x poll_s $POLL_S + slack |"
  echo "| largest recording gap, primary + standby segments | $WORST s $GAPS | $GAP_BUDGET s |"
  echo; echo "Ledger: $LEDGER"
} | tee -a "$SUMMARY"
[[ $OK == PASS ]]
