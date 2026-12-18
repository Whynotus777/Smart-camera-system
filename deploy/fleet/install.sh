#!/usr/bin/env bash
# Central-box install of the fleet monitor and snapshot dashboard as hardened systemd services: the scs user,
# /var/lib/scs-fleet, both units, a fleet-preflight check, then enable and start. --dry-run only prints the steps.
# Usage (as root): sudo deploy/fleet/install.sh [--config /etc/scs/fleet.yaml] [--dry-run]
# Test overrides: SCS_PYTHON, SCS_UNIT_DIR, SCS_STATE_DIR, SCS_SYSTEMCTL.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CONFIG=/etc/scs/fleet.yaml
DRY=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --config) CONFIG=${2:?--config needs a path}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "usage: install.sh [--config PATH] [--dry-run]" >&2; exit 2 ;;
  esac
done
PYTHON=${SCS_PYTHON:-/opt/scs/.venv/bin/python}
[[ -x $PYTHON ]] || PYTHON=$REPO/.venv/bin/python
UNIT_DIR=${SCS_UNIT_DIR:-/etc/systemd/system}
STATE_DIR=${SCS_STATE_DIR:-/var/lib/scs-fleet}
SYSTEMCTL=${SCS_SYSTEMCTL:-systemctl}
UNITS=(scs-fleet-monitor.service scs-fleet-dashboard.service)
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
run() { if [[ $DRY == 1 ]]; then printf '+ %s\n' "$*"; else "$@"; fi; }

[[ -f $CONFIG ]] || die "no fleet config $CONFIG; write one listing each store's status URL"
[[ -x $PYTHON ]] || die "no Python at $PYTHON; install the store venv or set SCS_PYTHON"
if [[ $DRY == 0 && $EUID -ne 0 ]]; then die "run as root (sudo), or use --dry-run"; fi

echo "==> checking $CONFIG"
STRICT=${STRICT_ALERTS:-0}  # 1: persisted active alerts abort the install before enable --now
[[ $STRICT == 0 || $STRICT == 1 ]] || die "STRICT_ALERTS must be 0 or 1"
FLAGS=(); [[ $STRICT == 1 ]] && FLAGS=(--fail-on-alerts)
if ! PRE=$(cd "$REPO" && "$PYTHON" -m scs.site fleet-preflight "$CONFIG" "${FLAGS[@]}" 2>&1); then
  printf '%s\n' "$PRE"
  if [[ $STRICT == 1 ]] && (cd "$REPO" && "$PYTHON" -m scs.site fleet-preflight "$CONFIG" >/dev/null 2>&1); then
    die "STRICT_ALERTS=1: persisted active fleet alerts or privacy breach in $CONFIG; not enabling units"
  fi
  die "fleet-preflight failed for $CONFIG"
fi
printf '%s\n' "$PRE"
ACTIVE=$(printf '%s\n' "$PRE" | grep -c 'still active' || true)
if [[ $ACTIVE -gt 0 ]]; then  # informational: persisted alerts never block the install
  ORIGIN=$(printf '%s\n' "$PRE" | sed -n 's/^  alerts .* active (\(.*\)):\{0,1\}$/\1/p' | head -1)
  echo "==> WARNING: $ACTIVE active fleet alert(s) persisted (${ORIGIN:-source unknown}); continuing install"
fi
BREACH=$(printf '%s\n' "$PRE" | sed -n 's/^  privacy  *breach: //p' | head -1)
if [[ -n $BREACH ]]; then  # informational unless STRICT_ALERTS=1, which aborted above
  echo "==> WARNING: privacy breach persisted for store(s) $BREACH; continuing install"
fi

id scs &>/dev/null || run useradd --system --home "$STATE_DIR" --shell /usr/sbin/nologin scs
run install -d -o scs -g scs -m 0750 "$STATE_DIR"
for u in "${UNITS[@]}"; do run install -m 0644 "$HERE/$u" "$UNIT_DIR/$u"; done
run "$SYSTEMCTL" daemon-reload
run "$SYSTEMCTL" enable --now "${UNITS[@]}"
echo "==> installed. Dashboard on 127.0.0.1 port 8090, path /fleet"
