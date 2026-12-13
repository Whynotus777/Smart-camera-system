#!/usr/bin/env bash
# First day on a real Orin, one command: checks the NVIDIA container runtime, torch on CUDA, hevc_nvmpi decoding a short
# H.265 clip (with CPU load), the D-FINE TensorRT engine build, RTSP reachability of the configured cameras, restore.sh as a standby, and a forced failover
# drill; writes state/bringup.json and prints a summary. --dry-run only lists the checks and runs the offline ones.
#
#   sudo scripts/orin_bringup.sh BUNDLE [--dry-run] [--skip-drill] [--only-drill]
#
# BUNDLE is the restore.sh bundle of the store. Camera URLs are read from the environment (or /etc/scs/store.env), never
# from the repo, and are never printed. SCS_IMAGE names the image to test (default scs-site:jetson).
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${SCS_IMAGE:-scs-site:jetson}
BUNDLE=""; DRY=0; DRILL=1; ONLY_DRILL=0
for a in "$@"; do
  case $a in
    --dry-run) DRY=1 ;;
    --skip-drill) DRILL=0 ;;
    --only-drill) ONLY_DRILL=1 ;;  # the CI drill job: no GPU, cameras or restore on that runner
    -*) echo "unknown option $a" >&2; exit 2 ;;
    *) BUNDLE=$a ;;
  esac
done
[[ -n $BUNDLE ]] || { echo "usage: orin_bringup.sh BUNDLE [--dry-run] [--skip-drill] [--only-drill]" >&2; exit 2; }
[[ -f /etc/scs/store.env && -z ${SCS_CAM01_RTSP_MAIN:-} ]] && { set -a; . /etc/scs/store.env; set +a; }

OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
RESULTS=(); FAILED=0
record() {  # record NAME PASS|FAIL|SKIP DETAIL
  RESULTS+=("$1|$2|$3"); [[ $2 == FAIL ]] && FAILED=1
  printf '%-22s %-4s %s\n' "$1" "$2" "$3"
}
in_image() { docker run --rm --runtime nvidia -e LD_LIBRARY_PATH=/usr/local/lib:/opt/ffmpeg/lib:/usr/local/cuda/lib64 "$@"; }

echo "== Orin bring-up$( ((DRY)) && echo ' (dry run: nothing is started or changed)')"

run_checks() {
# 1. NVIDIA container runtime
if ((DRY)); then record nvidia-runtime SKIP "would check docker info for the nvidia runtime"
elif docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then record nvidia-runtime PASS "docker knows the nvidia runtime"
else record nvidia-runtime FAIL "no nvidia runtime in docker (install nvidia-container-toolkit)"; fi

# 2. torch on CUDA
if ((DRY)); then record torch-cuda SKIP "would run: import torch; torch.cuda.is_available()"
else
  t=$(in_image --entrypoint python "$IMAGE" -c "import torch; print(torch.__version__, torch.cuda.is_available())" 2>&1 | tail -1)
  if [[ $t == *" True" ]]; then record torch-cuda PASS "torch $t"
  else record torch-cuda FAIL "torch did not see CUDA: ${t:0:160}"; fi
fi

# 3. hevc_nvmpi decodes a short H.265 clip, and what it costs the CPU against software decode
CLIP=$OUT/clip.mp4
ffmpeg -nostdin -v error -f lavfi -i testsrc2=size=1920x1080:rate=15 -t 6 -c:v libx265 -preset ultrafast \
  -x265-params log-level=error -pix_fmt yuv420p "$CLIP" 2>/dev/null
if [[ ! -s $CLIP ]]; then record hevc-decode FAIL "could not make the H.265 test clip (ffmpeg with libx265 needed on the host)"
elif ((DRY)); then record hevc-decode SKIP "made a 6 s 1080p H.265 clip; would decode it with hevc_nvmpi and with the CPU"
else
  cpu() {  # cpu CMD...: "CPU_SECONDS VIDEO_SECONDS" of one decode; CPU is user+sys of ffmpeg and its threads (getrusage via python)
    in_image -v "$OUT:/clip" --entrypoint python "$IMAGE" -c '
import resource, subprocess, sys
p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *sys.argv[1:], "-i", "/clip/clip.mp4", "-f", "null", "-"],
                   capture_output=True, text=True)
r = resource.getrusage(resource.RUSAGE_CHILDREN)
video = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                             "/clip/clip.mp4"], capture_output=True, text=True).stdout or 0)
print(r.ru_utime + r.ru_stime, video, p.returncode)' "$@"
  }
  hw_out=$(in_image -v "$OUT:/clip" --entrypoint ffmpeg "$IMAGE" -v error -c:v hevc_nvmpi -i /clip/clip.mp4 -f null - 2>&1)
  if [[ -z $hw_out ]]; then
    read -r hc hv <<<"$(cpu -c:v hevc_nvmpi)"
    read -r sc sv <<<"$(cpu)"
    load=$(awk -v a="$hc" -v b="$hv" -v c="$sc" -v d="$sv" 'BEGIN { printf "hevc_nvmpi %.3f vs software %.3f CPU s per s of video", a / b, c / d }')
    record hevc-decode PASS "hevc_nvmpi decoded 6 s of 1080p; $load"
  else record hevc-decode FAIL "hevc_nvmpi failed: ${hw_out:0:160}"; fi
fi

# 3b. detector: export D-FINE to ONNX and build its TensorRT engine on this Orin (engines are per-GPU, never shipped), then
# check the runtime really picks TensorRT. Off a Jetson this is skipped: there is no engine to build and nothing to confirm.
if ((DRY)); then record detector-engine SKIP "would export D-FINE to ONNX, build the TensorRT engine here and check the runtime picks it"
elif [[ ! -e /etc/nv_tegra_release ]]; then record detector-engine SKIP "not a Jetson (no /etc/nv_tegra_release); engines are built on the target"
else
  models=${SCS_MODELS_DIR:-/srv/scs/models}; mkdir -p "$models"  # mounted at the image's models/, where DFineDetector looks
  t0=$(date +%s)
  if ! b=$(in_image -v "$models:/opt/scs/models" --entrypoint python "$IMAGE" -m scs.perception.detect_export dfine 2>&1); then
    record detector-engine FAIL "engine build failed: $(tail -n 1 <<<"$b" | cut -c1-160)"
  else
    picked=$(in_image -v "$models:/opt/scs/models" --entrypoint python "$IMAGE" -c \
      "from scs.perception.detect_dfine import DFineDetector; print(DFineDetector(backend='auto').backend)" 2>&1 | tail -n 1)
    if [[ $picked == trt ]]; then record detector-engine PASS "ONNX exported, engine built in $(( $(date +%s) - t0 )) s, runtime picks TensorRT"
    else record detector-engine FAIL "engine built but the runtime picked: ${picked:0:120}"; fi
  fi
fi

# 4. RTSP reachability of the configured cameras (OPTIONS on the RTSP port; URLs come from the environment)
cams=0; up=0
for v in $(compgen -v | grep -E '^SCS_CAM[0-9]+_RTSP_MAIN$' | sort); do
  url=${!v}; hostport=${url#*://}; hostport=${hostport#*@}; hostport=${hostport%%/*}
  host=${hostport%%:*}; port=${hostport##*:}; [[ $port == "$host" ]] && port=554
  cams=$((cams + 1))
  ((DRY)) && continue
  timeout 5 bash -c "exec 3<>/dev/tcp/$host/$port && printf 'OPTIONS rtsp://%s:%s/ RTSP/1.0\r\nCSeq: 1\r\n\r\n' '$host' '$port' >&3 && head -c 12 <&3 | grep -q RTSP" 2>/dev/null && up=$((up + 1))
done
if ((cams == 0)); then record rtsp SKIP "no SCS_CAMnn_RTSP_MAIN variables set"
elif ((DRY)); then record rtsp SKIP "$cams camera URLs configured; would probe each RTSP port"
elif ((up == cams)); then record rtsp PASS "$up/$cams cameras answer RTSP"
else record rtsp FAIL "$up/$cams cameras answer RTSP"; fi

# 5. restore.sh as a standby
if ((DRY)); then
  if out=$(SCS_ROOT=$OUT/root SCS_CONFIG_DIR=$OUT/cfg "$REPO/deploy/store/restore.sh" "$BUNDLE" --standby --peer "${SCS_PRIMARY_URL:-http://127.0.0.1:8780}" --dry-run 2>&1); then
    record restore-standby PASS "dry run of restore.sh --standby completed"
  else record restore-standby FAIL "dry run of restore.sh --standby failed: $(tail -1 <<<"$out")"; fi
else
  if out=$("$REPO/deploy/store/restore.sh" "$BUNDLE" --standby ${SCS_PRIMARY_URL:+--peer "$SCS_PRIMARY_URL"} 2>&1); then record restore-standby PASS "$(grep -o 'live as .*' <<<"$out" | tail -1)"
  else record restore-standby FAIL "restore.sh --standby failed: $(tail -1 <<<"$out")"; fi
fi

}
((ONLY_DRILL)) || run_checks

# 6. forced failover drill: the standby must take over when the primary stops answering, then hand back.
# SCS_DRILL_STOP_CMD / SCS_DRILL_START_CMD stop and start the primary's recorder and status (an ssh command, from env, never
# in the repo); SCS_STORE_DIR is the standby's store dir (default /srv/scs/<site_id>-standby is not assumed: set it).
standby_state() { sudo cat "$STORE/state/standby.json" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("state", ""))' 2>/dev/null; }
wait_state() {  # wait_state WANT TIMEOUT_S
  local t0; t0=$(date +%s)
  until [[ $(standby_state) == "$1" ]]; do (( $(date +%s) - t0 < $2 )) || return 1; sleep 0.5; done
}
if ((!DRILL)); then record failover-drill SKIP "--skip-drill"
elif ((DRY)); then record failover-drill SKIP "would stop the primary, wait for the standby to record, start it again and check the handback"
elif [[ -z ${SCS_DRILL_STOP_CMD:-} || -z ${SCS_DRILL_START_CMD:-} || -z ${SCS_STORE_DIR:-} ]]; then
  record failover-drill SKIP "set SCS_DRILL_STOP_CMD, SCS_DRILL_START_CMD (stop/start the primary) and SCS_STORE_DIR (the standby's store dir)"
else
  STORE=$SCS_STORE_DIR
  if [[ $(standby_state) != watching ]]; then record failover-drill FAIL "the standby is not watching (state: $(standby_state))"
  else
    bash -c "$SCS_DRILL_STOP_CMD"; t0=$(date +%s.%N)
    if ! wait_state active 90; then record failover-drill FAIL "no takeover within 90 s of stopping the primary"
    else
      takeover=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
      sleep 20
      bash -c "$SCS_DRILL_START_CMD"; t1=$(date +%s.%N)
      if ! wait_state watching 90; then record failover-drill FAIL "no handback within 90 s of starting the primary"
      else
        handback=$(awk -v a="$t1" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
        budget=${SCS_DRILL_TAKEOVER_BUDGET:-25}  # down_polls 3 x poll_s 5, plus slack
        gap="gap not measured (set SCS_PRIMARY_STORE_DIR to the primary's store dir as seen from here)"
        gap_ok=1
        if [[ -n ${SCS_PRIMARY_STORE_DIR:-} ]]; then
          sleep 25  # let the primary record again after the handback
          cams=$(ls "$STORE/segments" 2>/dev/null | paste -sd, -)
          seg_s=${SCS_SEGMENT_S:-60}
          if [[ -z $cams ]]; then cams=$(ls "$SCS_PRIMARY_STORE_DIR/segments" 2>/dev/null | paste -sd, -); fi
          gaps=$(sudo python3 "$REPO/deploy/store/drill_gap.py" "$seg_s" "$t0" "$(date +%s)" "$cams" "$SCS_PRIMARY_STORE_DIR" "$STORE")
          worst=$(python3 -c "import ast,sys; print(max(ast.literal_eval(sys.argv[1]).values()))" "$gaps")
          gap="largest recording gap ${worst}s $gaps (budget ${SCS_DRILL_GAP_BUDGET:-40}s)"
          awk -v g="$worst" -v b="${SCS_DRILL_GAP_BUDGET:-40}" 'BEGIN { exit !(g <= b) }' || gap_ok=0
        fi
        if awk -v t="$takeover" -v b="$budget" 'BEGIN { exit !(t <= b) }' && ((gap_ok)); then
          record failover-drill PASS "takeover ${takeover}s (budget ${budget}s), handback ${handback}s, $gap"
        else record failover-drill FAIL "takeover ${takeover}s (budget ${budget}s), handback ${handback}s, $gap"; fi
      fi
    fi
  fi
fi

STATE=${SCS_BRINGUP_STATE:-$REPO/state}; mkdir -p "$STATE"
python3 - "$STATE/bringup.json" "$DRY" "${RESULTS[@]}" <<'PY'
import json, sys, time
path, dry, *rows = sys.argv[1:]
checks = [dict(zip(("check", "result", "detail"), r.split("|", 2))) for r in rows]
json.dump({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dry_run": dry == "1", "checks": checks,
           "passed": not any(c["result"] == "FAIL" for c in checks)}, open(path, "w"), indent=1)
PY
echo "== report: $STATE/bringup.json ($( ((FAILED)) && echo FAIL || echo 'no failures'))"
exit $FAILED
