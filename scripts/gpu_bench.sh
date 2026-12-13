#!/usr/bin/env bash
# One command on any NVIDIA GPU (desktop RTX 5090 or Jetson Orin): exports D-FINE to ONNX, builds the TensorRT engine
# for this GPU, runs TensorRT, ONNX Runtime and PyTorch on a clip and writes fps, p50/p99 latency, peak GPU memory and
# parity against PyTorch to a JSON file. --dry-run does the CPU part only (ONNX Runtime and PyTorch), for CI.
#
#   scripts/gpu_bench.sh [--clip CLIP] [--out FILE] [--batch N] [--iters N]
#   scripts/gpu_bench.sh --dry-run [--out FILE]
#
# Needs the detector extras: torch, transformers, onnx, onnxruntime (and tensorrt and nvidia-ml-py on the GPU,
# the latter for peak GPU memory; without it memory comes from cudaMemGetInfo). SCS_PYTHON picks the
# interpreter (default: python3). It is separate from scripts/bench_clip_export.py, which benchmarks clip export
# (blur and encoding), not the detector.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${SCS_PYTHON:-python3}
CLIP=$REPO/tests/fixtures/video/demo_1.mp4; OUT=$REPO/gpu_bench.json; DRY=0; EXTRA=()
while (($#)); do
  case $1 in
    --dry-run) DRY=1 ;;
    --clip) CLIP=$2; shift ;;
    --out) OUT=$2; shift ;;
    --batch|--iters) EXTRA+=("$1" "$2"); shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
cd "$REPO"
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
if ((DRY)); then
  exec "$PY" -m scs.perception.gpu_bench --cpu --clip "$CLIP" --out "$OUT" --iters 10 "${EXTRA[@]}"
fi
if ! "$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  echo "no CUDA GPU visible to torch; use --dry-run for the CPU check" >&2
  exit 2
fi
MODELS=$REPO/models/dfine-s
"$PY" -m scs.perception.detect_export dfine --onnx-only --out "$MODELS"
if ! "$PY" -m scs.perception.detect_export dfine --out "$MODELS"; then
  echo "TensorRT engine build failed; benchmarking ONNX Runtime and PyTorch anyway" >&2
fi
exec "$PY" -m scs.perception.gpu_bench --clip "$CLIP" --out "$OUT" --models "$MODELS" "${EXTRA[@]}"
