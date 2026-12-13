#!/usr/bin/env bash
# Runs restore.sh end to end on a CI runner (Docker, stub RTSP cameras, no GPU) for one role and writes the
# time-to-live of a cold restore from a bundled image, a rerun, and a cold restore that builds the image.
#   deploy/store/ci_restore.sh primary|standby
set -euo pipefail

ROLE=${1:?primary or standby}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W=${RUNNER_TEMP:-/tmp}/restore-$ROLE; mkdir -p "$W"
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
PEER=http://127.0.0.1:8781
MEDIAMTX=https://github.com/bluenviron/mediamtx/releases/download/v1.22.1/mediamtx_v1.22.1_linux_amd64.tar.gz
MEDIAMTX_SHA=654fefeaefacec7af6b439ab918cddef24189111a50a6df23ee29aa0c0c31d13  # same pin as scripts/soak_store.py
export SCS_BASE=python:3.11-slim-bookworm SCS_ENGINE_DEPS="" SCS_SERVICES="record status" SCS_STORE=ci-store
asroot() {  # the runner's sudo refuses -E, so pass the settings by hand
  sudo env SCS_BASE="$SCS_BASE" SCS_ENGINE_DEPS="$SCS_ENGINE_DEPS" SCS_SERVICES="$SCS_SERVICES" SCS_STORE="$SCS_STORE" "$@"
}
ARGS=(); [[ $ROLE == standby ]] && ARGS=(--standby --peer "$PEER")
now() { date +%s.%N; }
since() { awk -v a="$1" -v b="$(now)" 'BEGIN { printf "%.0f", b - a }'; }
cold() {  # no containers, no image, no build cache, no base image: what a fresh spare has
  asroot docker compose -f "$REPO/deploy/store/compose.yaml" --profile standby down -t 3 >/dev/null 2>&1 || true
  sudo docker system prune -af >/dev/null
}
restore() {  # restore LABEL [bundle]: wall time of restore.sh plus the seconds until /healthz says 200
  local t0; t0=$(now)
  asroot "$REPO/deploy/store/restore.sh" "${2:-$W/bundle}" "${ARGS[@]}" | tee "$W/$1.log"
  local wall; wall=$(since "$t0")
  local healthy="n/a (a standby is healthy only after it takes over)"
  if [[ $ROLE == primary ]]; then
    until [[ $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8780/healthz) == 200 ]]; do
      [[ $(since "$t0") -lt 300 ]] || { echo "never healthy"; exit 1; }; sleep 1
    done
    healthy="$(since "$t0") s"
  fi
  echo "| $1 | $(sed -n 's/^live as .* in \([0-9]*\) s.*/\1/p' "$W/$1.log") s | $wall s | $healthy |" >> "$W/rows"
}

sudo apt-get install -y -q python3-yaml ffmpeg >/dev/null
python3 "$REPO/deploy/store/ci_bundle.py" "$W/bundle"
curl -fsSL "$MEDIAMTX" -o "$W/mediamtx.tgz"; echo "$MEDIAMTX_SHA  $W/mediamtx.tgz" | sha256sum -c -
tar -xzf "$W/mediamtx.tgz" -C "$W" mediamtx
printf 'rtspTransports: [tcp]\nlogLevel: warn\npaths: {all_others: {}}\n' > "$W/mediamtx.yml"
"$W/mediamtx" "$W/mediamtx.yml" & sleep 2
for c in cam01 cam02; do  # H.265 test pattern, 1 s GOP, like the store cameras
  ffmpeg -nostdin -v error -re -f lavfi -i testsrc2=size=1280x720:rate=15 -c:v libx265 -preset ultrafast \
    -x265-params keyint=15:min-keyint=15:bframes=0:log-level=error -f rtsp -rtsp_transport tcp "rtsp://127.0.0.1:8554/$c" &
done
if [[ $ROLE == standby ]]; then  # a healthy primary that the test can kill
  cat > "$W/peer.py" <<'PY2'
import http.server


class Primary(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"healthy": true, "down": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


http.server.HTTPServer(("127.0.0.1", 8781), Primary).serve_forever()
PY2
  python3 "$W/peer.py" & echo $! > "$W/peer.pid"
fi
sleep 3

echo "building the image once, only to bundle it as scs-site.tar"
t0=$(now)
for n in 1 2 3; do  # Docker Hub blips: three tries, 5 s then 20 s apart
  asroot docker compose -f "$REPO/deploy/store/compose.yaml" build >/dev/null && break
  [[ $n -lt 3 ]] || exit 1; sleep $((5 * 4 ** (n - 1)))
done
BUILD_S=$(since "$t0")
sudo docker save scs-site:latest -o "$W/bundle/scs-site.tar"; sudo chown "$USER" "$W/bundle/scs-site.tar"
TAR_MB=$(( $(stat -c %s "$W/bundle/scs-site.tar") / 1000000 ))

cold; restore "cold, bundled scs-site.tar"
restore "rerun (nothing to change)"
cold; mkdir "$W/nobuild" && cp "$W/bundle/store.yaml" "$W/bundle/store.env" "$W/nobuild/"
restore "cold, image built on the box" "$W/nobuild"

if [[ $ROLE == standby ]]; then  # kill the primary: the standby must take over within down_polls x poll_s
  kill "$(cat "$W/peer.pid")"; t0=$(now)
  until sudo grep -q '"state": "active"' /srv/scs/ci-store/state/standby.json 2>/dev/null; do
    [[ $(since "$t0") -lt 90 ]] || { echo "no takeover"; asroot docker compose -f "$REPO/deploy/store/compose.yaml" --profile standby logs standby; exit 1; }
    sleep 1
  done
  TAKEOVER="takeover $(since "$t0") s after the primary died"
else
  TAKEOVER=""
fi
sleep 15
SEGS=$(sudo find /srv/scs/ci-store -name '*.ts' -size +0 | wc -l)
[[ $SEGS -gt 0 ]] || { echo "no recorded segments"; exit 1; }
{
  echo "### restore.sh on a fresh ubuntu runner: $ROLE"
  echo "Stub H.265 cameras over RTSP, no GPU (roles: $SCS_SERVICES), CPU image on $SCS_BASE. $TAKEOVER"
  echo "Image: built in $BUILD_S s, scs-site.tar is $TAR_MB MB. $SEGS segments recorded."
  echo; echo "| run | live (restore.sh) | wall | healthy (cameras recording) |"; echo "|---|---|---|---|"
  cat "$W/rows"
} | tee -a "$SUMMARY"
