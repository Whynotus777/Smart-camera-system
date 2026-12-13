#!/usr/bin/env bash
# One command from a cold spare (fresh Ubuntu + Docker + NVIDIA driver for a primary) to a live store box,
# primary or warm standby, from a config bundle. Safe to rerun: every step checks before it changes anything.
#
#   sudo deploy/store/restore.sh BUNDLE [--standby [--peer URL]] [--dry-run]
#
# BUNDLE is a directory or .tar.gz with: store.yaml (the store config, whose site_id names it), store.env (the
# camera URLs from the vault: it never goes in git), and optionally standby.yaml (else --peer builds one) and
# scs-site.tar (`docker save` of the image, so the box needs no registry or build). --dry-run only prints.
# SCS_ROOT prefixes /etc and /srv, SCS_CONFIG_DIR is where configs go (both for testing the script itself).
# SCS_SERVICES limits a primary to those compose services (CI has no GPU, so it skips `live`).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${SCS_ROOT:-}
CONFIG_DIR=${SCS_CONFIG_DIR:-$REPO/configs/stores}
PORT=${SCS_STATUS_PORT:-8780}
BUNDLE=""; STANDBY=0; PEER=""; DRY=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --standby) STANDBY=1 ;;
    --peer) PEER=${2:?--peer needs the primary status URL}; shift ;;
    --dry-run) DRY=1 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) BUNDLE=$1 ;;
  esac
  shift
done
START=$SECONDS; LAST=$SECONDS; TIMINGS=""
say() { printf '==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
run() { if ((DRY)); then printf '+ %s\n' "$*"; else "$@"; fi; }
lap() { TIMINGS+=" $1 $((SECONDS - LAST)) s;"; LAST=$SECONDS; }
put() {  # put SRC DEST MODE: install only when the content differs, so a rerun changes nothing
  if [[ -f $2 ]] && cmp -s "$1" "$2"; then say "unchanged: $2"; else run install -D -m "$3" "$1" "$2"; fi
}

[[ -n $BUNDLE ]] || die "usage: restore.sh BUNDLE [--standby [--peer URL]] [--dry-run]"
[[ $EUID -eq 0 || $DRY -eq 1 || -n $ROOT ]] || die "run as root (sudo)"
command -v docker >/dev/null || ((DRY)) || die "Docker is not installed"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT

say "reading the bundle"
if [[ -d $BUNDLE ]]; then B=$BUNDLE; else mkdir "$WORK/b" && tar -xzf "$BUNDLE" -C "$WORK/b" && B=$WORK/b; fi
[[ -f $B/store.yaml && -f $B/store.env ]] || die "the bundle needs store.yaml and store.env"
ID=$(sed -n 's/^site_id: *\([a-z0-9][a-z0-9-]*\) *$/\1/p' "$B/store.yaml" | head -1)
[[ -n $ID ]] || die "no site_id in store.yaml"
! grep -q CHANGE_ME "$B/store.env" || die "store.env still has CHANGE_ME values"
NAME=$ID
if ((STANDBY)); then
  NAME=$ID-standby
  if [[ -f $B/standby.yaml ]]; then cp "$B/standby.yaml" "$WORK/standby.yaml"
  else
    [[ $PEER =~ ^https?://[A-Za-z0-9.:-]+$ ]] || die "--standby needs --peer http://primary:8780 or standby.yaml in the bundle"
    printf 'extends: %s.yaml\nha:\n  mode: standby\n  peer_url: %s\n' "$ID" "$PEER" > "$WORK/standby.yaml"
  fi
  ! grep -q '^ha:' "$B/store.yaml" || die "store.yaml is the primary's: it must not set ha"
fi
sed "s/^SCS_STORE=.*/SCS_STORE=$NAME/" "$B/store.env" > "$WORK/store.env"
grep -q "^SCS_STORE=$NAME\$" "$WORK/store.env" || echo "SCS_STORE=$NAME" >> "$WORK/store.env"
lap bundle

say "base packages, time sync, service user and data root"
command -v chronyd >/dev/null || run apt-get install -y -q chrony ffmpeg
run systemctl enable --now chrony
id scs >/dev/null 2>&1 || run useradd --system --home /srv/scs --shell /usr/sbin/nologin scs
run install -d -m 0750 "$ROOT/srv/scs" "$ROOT/srv/scs/models"
run chown scs:scs "$ROOT/srv/scs" "$ROOT/srv/scs/models"
lap host

say "config and camera secrets"
put "$B/store.yaml" "$CONFIG_DIR/$ID.yaml" 0644
((STANDBY)) && put "$WORK/standby.yaml" "$CONFIG_DIR/$NAME.yaml" 0644
put "$WORK/store.env" "$ROOT/etc/scs/store.env" 0600
lap config

export SCS_STORE=$NAME
COMPOSE=(docker compose -f "$REPO/deploy/store/compose.yaml")
IMAGE=scs-site:${SCS_TAG:-latest}
retry() {  # a registry or base-image pull that fails once is usually a blip: three tries, 5 s then 20 s apart
  local n
  for n in 1 2 3; do "$@" && return 0; ((n < 3)) && { say "attempt $n failed; retrying"; sleep $((5 * 4 ** (n - 1))); }; done
  return 1
}
have_image() { ((DRY)) && return 1; docker image inspect "$IMAGE" >/dev/null 2>&1; }
say "image $IMAGE"
if have_image; then say "already present"
elif [[ -f $B/scs-site.tar ]]; then run retry docker load -i "$B/scs-site.tar"
else run retry "${COMPOSE[@]}" build; fi
lap image

say "validating $NAME.yaml, then starting"
run "${COMPOSE[@]}" run --rm --no-deps status validate "configs/stores/$NAME.yaml"
if ((STANDBY)); then run "${COMPOSE[@]}" --profile standby up -d standby status
else
  [[ -n ${SCS_SERVICES:-} ]] || nvidia-smi >/dev/null 2>&1 || ((DRY)) || echo "warning: no NVIDIA driver: the live role will not start" >&2
  run "${COMPOSE[@]}" up -d ${SCS_SERVICES:-}
fi
lap start

if ((DRY)); then echo "dry run: nothing was changed"; exit 0; fi
say "waiting for the status endpoint on :$PORT"
for _ in $(seq 1 60); do  # 503 is an answer: it lists cameras still coming up
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/healthz" || true)
  [[ $code == 200 || $code == 503 ]] && break
  sleep 2
done
[[ $code == 200 || $code == 503 ]] || die "the status endpoint never answered (docker compose logs status)"
lap status
echo "live as $NAME in $((SECONDS - START)) s (healthz $code;$TIMINGS)"
