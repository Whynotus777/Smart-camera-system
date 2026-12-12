#!/usr/bin/env bash
# One-command Ubuntu 22.04/24.04 install of a store box: NVIDIA driver, Docker + NVIDIA runtime (or a
# venv + systemd with --systemd), time sync, /srv/scs, the root-only camera env file, then validate and start.
# Usage (from the repo checkout, as root):  sudo deploy/store/install.sh <store-id> [--systemd]
set -euo pipefail

STORE=${1:?usage: install.sh <store-id> [--systemd]}
MODE=${2:-docker}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CONFIG=configs/stores/$STORE.yaml
ENV_FILE=/etc/scs/store.env
say() { printf '\n==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "run as root (sudo)"
[[ -f $REPO/$CONFIG ]] || die "no store config $CONFIG; copy configs/stores/store-zero.yaml and edit it"
. /etc/os-release; [[ $ID == ubuntu ]] || die "Ubuntu only (found $ID)"
export DEBIAN_FRONTEND=noninteractive

say "base packages and time sync (event times come from this clock)"
apt-get update -q
apt-get install -y -q ca-certificates curl gnupg chrony ffmpeg ubuntu-drivers-common
systemctl enable --now chrony

if ! nvidia-smi >/dev/null 2>&1; then
  say "installing the recommended NVIDIA driver"
  ubuntu-drivers install
  echo "Driver installed. Reboot, then rerun: sudo $0 $*"; exit 0
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

say "service user, data root and env file"
id scs >/dev/null 2>&1 || useradd --system --home /srv/scs --shell /usr/sbin/nologin scs
install -d -o scs -g scs -m 0750 /srv/scs /srv/scs/models
install -d -m 0755 /etc/scs
if [[ ! -f $ENV_FILE ]]; then
  sed "s/^SCS_STORE=.*/SCS_STORE=$STORE/" "$REPO/deploy/store/store.env.example" > "$ENV_FILE"
fi
chown root:root "$ENV_FILE"; chmod 0600 "$ENV_FILE"
if grep -q CHANGE_ME "$ENV_FILE"; then die "fill in the camera URLs in $ENV_FILE (CHANGE_ME left), then rerun"; fi
set -a; . "$ENV_FILE"; set +a
[[ ${SCS_STORE:-} == "$STORE" ]] || die "$ENV_FILE has SCS_STORE=${SCS_STORE:-} but you asked for $STORE"

if [[ $MODE == --systemd ]]; then
  say "venv + systemd units (no Docker)"
  apt-get install -y -q python3-venv python3-gi gir1.2-gst-plugins-base-1.0 gstreamer1.0-plugins-good \
      gstreamer1.0-plugins-bad gstreamer1.0-libav
  [[ -e /opt/scs ]] || ln -s "$REPO" /opt/scs
  [[ $(readlink -f /opt/scs) == "$REPO" ]] || die "/opt/scs points somewhere else; move it aside"
  python3 -m venv --system-site-packages /opt/scs/.venv
  /opt/scs/.venv/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cu128 \
      -e "/opt/scs[perception,torch]" tensorrt
  (cd /opt/scs && /opt/scs/.venv/bin/python -m scs.site fetch-models && /opt/scs/.venv/bin/python -m scs.site validate "$CONFIG")
  install -m 0644 "$REPO/deploy/store/scs-site@.service" /etc/systemd/system/
  systemctl daemon-reload
  systemctl enable --now scs-site@record scs-site@live scs-site@clips scs-site@retention scs-site@status scs-site@upload
else
  if ! command -v docker >/dev/null; then
    say "Docker Engine"
    install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    echo "deb [signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $VERSION_CODENAME stable" \
      > /etc/apt/sources.list.d/docker.list
    apt-get update -q && apt-get install -y -q docker-ce docker-ce-cli containerd.io docker-compose-plugin
  fi
  if ! command -v nvidia-ctk >/dev/null; then
    say "NVIDIA Container Toolkit"
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes \
      -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update -q && apt-get install -y -q nvidia-container-toolkit
    nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
  fi
  export SCS_STORE=$STORE
  COMPOSE=(docker compose -f "$REPO/deploy/store/compose.yaml")
  say "building the image"
  "${COMPOSE[@]}" build
  "${COMPOSE[@]}" run --rm --no-deps live validate "$CONFIG"
  "${COMPOSE[@]}" up -d
fi

say "installed. Next: python -m scs.site health $CONFIG, build engines (README_STORE_ZERO.md), open http://127.0.0.1:8780"
