#!/usr/bin/env bash
# Builds the RTMPose-m TensorRT FP16 engine on this device from the pinned, sha256-verified ONNX with trtexec (engines
# are per GPU and TensorRT version, never committed) and writes <engine>.recipe.json beside it.
#
#   scripts/build_rtmpose_engine.sh [--dry-run] [ENGINE]     # default: $SCS_MODELS_DIR/rtmpose/rtmpose-m_body7_b32_fp16.engine
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${SCS_PYTHON:-python3}
TRTEXEC=${TRTEXEC:-$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)}
DRY=0; [[ ${1:-} == --dry-run ]] && { DRY=1; shift; }
ENGINE=${1:-${SCS_MODELS_DIR:-/srv/scs/models}/rtmpose/rtmpose-m_body7_b32_fp16.engine}
MAX_BATCH=32; OPT_BATCH=16; SHAPE=3x256x192  # the input is named "input"; the batch is the engine's dynamic dimension

args=(--fp16 "--minShapes=input:1x$SHAPE" "--optShapes=input:${OPT_BATCH}x$SHAPE" "--maxShapes=input:${MAX_BATCH}x$SHAPE")
if ((DRY)); then
  echo "$TRTEXEC --onnx=<verified rtmpose-m_body7_256x192.onnx> --saveEngine=$ENGINE.tmp ${args[*]}"
  exit 0
fi

ONNX=$(cd "$REPO" && "$PY" -m scs.perception.pose_rtmpose fetch | tail -n 1)  # downloads if absent, fails on a bad hash
mkdir -p "$(dirname "$ENGINE")"
"$TRTEXEC" "--onnx=$ONNX" "--saveEngine=$ENGINE.tmp" "${args[@]}" > "$ENGINE.build.log" 2>&1 \
  || { tail -n 20 "$ENGINE.build.log" >&2; rm -f "$ENGINE.tmp"; exit 1; }
mv "$ENGINE.tmp" "$ENGINE"
"$PY" - "$ONNX" "$ENGINE" "$MAX_BATCH" <<'PY'
import hashlib, json, sys, time
onnx, engine, max_batch = sys.argv[1:]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
recipe = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "onnx_sha256": sha(onnx), "engine_sha256": sha(engine),
          "precision": "fp16", "profile": {"min": 1, "opt": 16, "max": int(max_batch)}, "input": "input 3x256x192"}
json.dump(recipe, open(engine.rsplit(".", 1)[0] + ".recipe.json", "w"), indent=1)
print(json.dumps(recipe))
PY
