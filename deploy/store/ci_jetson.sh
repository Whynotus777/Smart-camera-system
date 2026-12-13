#!/usr/bin/env bash
# Builds the Jetson image on an arm64 CI host, lists the ffmpeg decoders inside it and writes a PASS or FAIL line and the
# image sizes to the job summary: it proves the build and which decoder name ffmpeg offers, never that hardware decode works.
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
build() {  # build TAG [docker build args...]: three tries, 5 s then 20 s apart (the NGC base and GitHub clones blip)
  local tag=$1 n; shift
  for n in 1 2 3; do
    docker build -f "$REPO/deploy/store/Dockerfile.jetson" -t "$tag" "$@" "$REPO" && return 0
    [[ $n -lt 3 ]] && sleep $((5 * 4 ** (n - 1)))
  done
  return 1
}
mb() { docker image inspect "$1" --format '{{.Size}}' | awk '{printf "%.0f", $1 / 1e6}'; }

t0=$SECONDS
if ! build scs-site:jetson --build-arg WITH_TORCH=1; then
  printf '### Jetson image: FAIL (build failed after %s s)\nSee the job log. Nothing was verified.\n' "$((SECONDS - t0))" | tee -a "$SUMMARY"
  exit 1
fi
built=$((SECONDS - t0))
lean=""; build scs-site:jetson-notorch --build-arg WITH_TORCH=0 && lean=$(mb scs-site:jetson-notorch)
ff() {  # the stubs stand in for the L4T libraries a real Jetson mounts, so ffmpeg can start and list its codecs
  docker run --rm -e LD_LIBRARY_PATH=/usr/local/lib:/opt/ffmpeg/lib:/opt/jetson-stubs --entrypoint ffmpeg scs-site:jetson -hide_banner "$@" 2>&1
}
dec=$(ff -decoders | grep -E "nvv4l2|nvmpi|hevc " || true)
enc=$(ff -encoders | grep -E "nvmpi|libx264 " || true)
py=$(docker run --rm --entrypoint python scs-site:jetson -c "import scs.site, sys; print(sys.version.split()[0])" 2>&1 | tail -1)
run_py() { docker run --rm --entrypoint python scs-site:jetson -c "$1" 2>&1 | tail -1; }
torch=$(run_py "import torch; print('torch', torch.__version__, 'imports; cuda build', torch.version.cuda, '; cuda available:', torch.cuda.is_available())")
deps=$(run_py "import transformers, onnx, onnxruntime, pynvml; print('detector deps import ok: onnxruntime', onnxruntime.__version__)")
trt=$(docker run --rm -e LD_LIBRARY_PATH=/usr/local/lib:/opt/ffmpeg/lib:/usr/local/cuda/lib64:/opt/jetson-stubs --entrypoint python scs-site:jetson -c "import tensorrt; print('tensorrt', tensorrt.__version__, 'imports')" 2>&1 | tail -1)
lean_trt=$(docker run --rm --entrypoint python scs-site:jetson-notorch -c "import tensorrt" 2>&1 | tail -1)
selfcheck=$("$REPO/scripts/orin_selfcheck.sh" --dry-run --out /tmp/orin_selfcheck.json 2>&1); selfcheck_rc=$?
selfcheck_ok=0; [[ $selfcheck_rc == 0 ]] && grep -q "no-stubs *PASS" <<<"$selfcheck" && selfcheck_ok=1
tv=$(run_py "import torchvision, torch; print('torchvision', torchvision.__version__, 'imports')")
torch_ok=0; [[ $torch == torch*imports* && $tv == torchvision*imports* && $deps == *"deps import ok"* && $deps != *Error* && $trt == tensorrt*imports* && $selfcheck_ok == 1 && $lean_trt == *ModuleNotFoundError* ]] && torch_ok=1
report=$(python3 "$REPO/deploy/store/image_report.py" "$REPO/deploy/store/image_baseline.json" \
  with-torch=scs-site:jetson standby=scs-site:jetson-notorch 2>&1); size_rc=$?  # fails past 2% from the recorded baseline
name=$(grep -oE "hevc_nv(v4l2dec|mpi)" <<<"$dec" | head -1 || true)
FENCE='```'
{
  if [[ -n $name ]]; then echo "### Jetson image: PASS (builds; ffmpeg lists $name)"
  else echo "### Jetson image: FAIL (builds, but ffmpeg lists no hevc_nvmpi or hevc_nvv4l2dec)"; fi
  echo "arm64 runner ($(uname -m)), built in $built s, python $py inside."
  echo "torch: $torch"; echo "torchvision: $tv"; echo "$deps"; echo "standby image has no tensorrt: $lean_trt"; echo "tensorrt (driver libraries stubbed on this runner): $trt"
  echo "orin_selfcheck.sh --dry-run: $selfcheck"; echo "(the arm64 runner has no GPU, so cuda available is expected to be False here; a real Orin decides that)"
  echo; echo "| image | size |"; echo "|---|---|"
  echo "| before: single stage on l4t-jetpack, python 3.11, no torch (34a43af) | 10565 MB |"
  echo "| now: multi-stage on l4t-base, with torch | $(mb scs-site:jetson) MB |"
  echo "| now: multi-stage on l4t-base, without torch (standby; no TensorRT, it never runs detection) | ${lean:-build failed} MB (2117 MB when it carried TensorRT, eea6cde) |"
  echo; echo "Image size gate (deploy/store/image_report.py, baseline image_baseline.json): rc=$size_rc"; echo "$report"
  echo; echo "ffmpeg decoders in the image:"; echo "$FENCE"; echo "$dec"; echo "$FENCE"
  echo "ffmpeg encoders in the image:"; echo "$FENCE"; echo "$enc"; echo "$FENCE"
  echo "PASS means the build works and the decoder is compiled in. It does not mean decoding works: that needs a Jetson (run with --runtime nvidia). Not tested here."
} | tee -a "$SUMMARY"
[[ -n $name && $torch_ok == 1 && $size_rc == 0 ]]
