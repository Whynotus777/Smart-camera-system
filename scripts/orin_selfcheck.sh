#!/usr/bin/env bash
# One command on a real Jetson Orin: checks that tensorrt imports against the real driver libraries (no stubs), builds the
# D-FINE TensorRT engine, runs a short GPU benchmark and writes everything to one JSON file. --dry-run is the CI form:
# it checks, without a GPU, that the image's default environment cannot reach the stub libraries and prints the plan.
#
#   sudo scripts/orin_selfcheck.sh [--out FILE] [--host]     # image scs-site:jetson (SCS_IMAGE), or --host: local python
#   scripts/orin_selfcheck.sh --dry-run
#
# Models and the benchmark JSON go under SCS_MODELS_DIR (default /srv/scs/models). Exit 1 if any step fails.
# SCS_POSE_BACKEND (default auto) picks the pose-bench backend; tests/site/test_orin_selfcheck.py drives the budget step
# with a CPU stand-in engine through it.
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${SCS_IMAGE:-scs-site:jetson}
MODELS=${SCS_MODELS_DIR:-/srv/scs/models}
OUT=$REPO/state/orin_selfcheck.json; DRY=0; HOST=0
while (($#)); do
  case $1 in
    --dry-run) DRY=1 ;;
    --host) HOST=1 ;;
    --out) OUT=$2; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

RESULTS=(); FAILED=0
record() {  # record NAME PASS|FAIL|SKIP DETAIL
  RESULTS+=("$1|$2|$3"); [[ $2 == FAIL ]] && FAILED=1
  printf '%-18s %-4s %s\n' "$1" "$2" "$3"
}
if ((HOST)); then
  run() { "${SCS_PYTHON:-python3}" "$@"; }
  runsh() { bash "$REPO/scripts/$1" "${@:2}"; }
else
  runsh() { docker run --rm --runtime nvidia -v "$MODELS:/srv/scs/models" -v "$REPO/scripts:/opt/scs/scripts:ro" \
              -e SCS_PYTHON=python --entrypoint bash "$IMAGE" "/opt/scs/scripts/$1" "${@:2}"; }
  run() { docker run --rm --runtime nvidia -v "$MODELS:/opt/scs/models" -v "$REPO/tests/fixtures/video:/clips:ro" \
            -v "$MODELS:/srv/scs/models" -v "$REPO/configs:/opt/scs/configs:ro" \
            --entrypoint python "$IMAGE" "$@"; }
fi

# tensorrt must come up on the driver's own libnvos / libnvcudla: none of the loaded libraries may sit in /opt/jetson-stubs.
# Creating a Builder (not just importing) makes TensorRT touch the GPU.
PROBE='
import os, tensorrt
tensorrt.Builder(tensorrt.Logger(tensorrt.Logger.ERROR))
maps = {l.split()[-1] for l in open("/proc/self/maps") if ".so" in l}
stubbed = any("jetson-stubs" in m for m in maps) or "jetson-stubs" in os.environ.get("LD_LIBRARY_PATH", "")
print("STUBS" if stubbed else "tensorrt " + tensorrt.__version__)
'

if ((DRY)); then
  ld=$(docker run --rm --entrypoint sh "$IMAGE" -c 'echo "$LD_LIBRARY_PATH"' 2>&1 | tail -n 1)
  if [[ $ld == *jetson-stubs* ]]; then record no-stubs FAIL "the image's default LD_LIBRARY_PATH reaches the stubs: $ld"
  else record no-stubs PASS "default LD_LIBRARY_PATH has no stub directory ($ld)"; fi
  record tensorrt-real SKIP "would import tensorrt and create a Builder on the real driver libraries"
  record engine-build SKIP "would run scs.perception.detect_export dfine"
  record gpu-bench SKIP "would run scs.perception.gpu_bench on the demo clip, 16 frames, 20 batches"
  record pose-engine SKIP "would run scripts/build_rtmpose_engine.sh (trtexec, fp16, from the sha256-pinned ONNX)"
  record pose-bench SKIP "would run scs.site.pose_bench: LiveService._wrists across 4 cameras, p50 and p99, ms per crop against the fleet budget"
else
  t=$(run -c "$PROBE" 2>&1 | tail -n 1)
  if [[ $t == tensorrt* ]]; then record tensorrt-real PASS "$t on the driver's libraries"
  else record tensorrt-real FAIL "${t:0:200}"; fi
  if [[ $t != tensorrt* ]]; then record engine-build SKIP "tensorrt did not import"
  else
    mkdir -p "$MODELS"; t0=$SECONDS
    if b=$(run -m scs.perception.detect_export dfine 2>&1); then record engine-build PASS "engine built in $((SECONDS - t0)) s"
    else record engine-build FAIL "$(tail -n 1 <<<"$b" | cut -c1-200)"; fi
  fi
  if [[ ${RESULTS[-1]} == engine-build\|PASS* ]]; then
    clip=/clips/demo_1.mp4; models=/opt/scs/models/dfine-s
    if ((HOST)); then clip=$REPO/tests/fixtures/video/demo_1.mp4; models=$MODELS/dfine-s; fi
    if b=$(run -m scs.perception.gpu_bench --clip "$clip" --models "$models" --frames 16 --iters 20 --out "$models/gpu_bench.json" 2>&1); then
      trt=$(grep -a '^trt ' <<<"$b")
      if [[ $trt == *'"status": "ok"'* ]]; then record gpu-bench PASS "${trt:0:200}"
      else record gpu-bench FAIL "the TensorRT backend did not run: ${trt:0:160}"; fi
    else record gpu-bench FAIL "$(tail -n 1 <<<"$b" | cut -c1-200)"; fi
  else record gpu-bench SKIP "no engine"; fi
  if [[ $t != tensorrt* ]]; then record pose-engine SKIP "tensorrt did not import"
  else
    t0=$SECONDS
    if b=$(runsh build_rtmpose_engine.sh 2>&1); then record pose-engine PASS "engine built in $((SECONDS - t0)) s"
    else record pose-engine FAIL "$(tail -n 1 <<<"$b" | cut -c1-200)"; fi
  fi
  cfg=/opt/scs/configs/stores/store-zero.yaml; ((HOST)) && cfg=$REPO/configs/stores/store-zero.yaml
  mkdir -p "$MODELS"
  b=$(run -m scs.site.pose_bench --config "$cfg" --backend "${SCS_POSE_BACKEND:-auto}" --cameras 4 --iters 50 --out "$MODELS/pose_bench.json" \
    --fleet-cameras "${SCS_FLEET_CAMERAS:-12}" --fleet-people "${SCS_FLEET_PEOPLE:-2}" --fps "${SCS_FPS:-10}" \
    --share "${SCS_POSE_SHARE:-0.3}" 2>&1); rc=$?
  pb=$(grep -a '^pose_bench ' <<<"$b" | cut -c12-)
  crop=$(grep -ao '"p50_ms_per_crop": [0-9.]*' <<<"$pb" | cut -d' ' -f2)
  if [[ $pb == *'"reference_only": true'* ]]; then record pose-bench SKIP "TensorRT backend did not run, CPU reference only: ${pb:0:160}"
  elif ((rc == 0)); then record pose-bench PASS "${crop} ms per crop (p50), within the fleet budget: ${pb:0:160}"
  elif ((rc == 2)); then record pose-bench FAIL "${crop} ms per crop (p50) is over the fleet budget: ${pb:0:160}"
  else record pose-bench FAIL "$(tail -n 1 <<<"$b" | cut -c1-200)"; fi
fi

mkdir -p "$(dirname "$OUT")"
python3 - "$OUT" "$DRY" "$MODELS/dfine-s/gpu_bench.json" "$MODELS/pose_bench.json" "${RESULTS[@]}" <<'PY'
import json, os, sys, time
path, dry, bench, pose, *rows = sys.argv[1:]
checks = [dict(zip(("check", "result", "detail"), r.split("|", 2))) for r in rows]
doc = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dry_run": dry == "1", "checks": checks,
       "passed": not any(c["result"] == "FAIL" for c in checks)}
if dry != "1" and os.path.exists(bench):
    doc["gpu_bench"] = json.load(open(bench))
if dry != "1" and os.path.exists(pose):
    doc["pose_bench"] = json.load(open(pose))
json.dump(doc, open(path, "w"), indent=1)
PY
echo "== report: $OUT ($( ((FAILED)) && echo FAIL || echo 'no failures'))"
exit $FAILED
