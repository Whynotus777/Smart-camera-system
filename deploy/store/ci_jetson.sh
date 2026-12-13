#!/usr/bin/env bash
# Builds the Jetson image on an arm64 CI host, lists the ffmpeg decoders inside it and writes a PASS or FAIL line to the
# job summary: it proves the build and which decoder name ffmpeg offers, never that hardware decode works (needs a Jetson).
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
t0=$SECONDS
built=""
for n in 1 2 3; do  # the NGC base image and GitHub clones blip: three tries, 5 s then 20 s apart (layers are cached)
  docker build -f "$REPO/deploy/store/Dockerfile.jetson" -t scs-site:jetson "$REPO" && built=$((SECONDS - t0)) && break
  [[ $n -lt 3 ]] && sleep $((5 * 4 ** (n - 1)))
done
if [[ -z $built ]]; then
  printf '### Jetson image: FAIL (build failed after %s s)\nSee the job log. Nothing was verified.\n' "$((SECONDS - t0))" | tee -a "$SUMMARY"
  exit 1
fi
ff() {  # the stubs stand in for the L4T libraries a real Jetson mounts, so ffmpeg can start and list its codecs
  docker run --rm -e LD_LIBRARY_PATH=/usr/local/lib:/opt/ffmpeg/lib:/opt/jetson-stubs --entrypoint ffmpeg scs-site:jetson -hide_banner "$@" 2>&1
}
dec=$(ff -decoders | grep -E "nvv4l2|nvmpi|hevc " || true)
enc=$(ff -encoders | grep -E "nvmpi|libx264 " || true)
py=$(docker run --rm --entrypoint python scs-site:jetson -c "import scs.site, sys; print(sys.version.split()[0])" 2>&1 | tail -1)
size=$(docker image inspect scs-site:jetson --format '{{.Size}}' | awk '{printf "%.0f", $1 / 1e6}')
name=$(grep -oE "hevc_nv(v4l2dec|mpi)" <<<"$dec" | head -1 || true)
FENCE='```'
{
  if [[ -n $name ]]; then echo "### Jetson image: PASS (builds; ffmpeg lists $name)"
  else echo "### Jetson image: FAIL (builds, but ffmpeg lists no hevc_nvmpi or hevc_nvv4l2dec)"; fi
  echo "arm64 runner ($(uname -m)), built in $built s, $size MB, python $py inside."
  echo; echo "ffmpeg decoders in the image:"; echo "$FENCE"; echo "$dec"; echo "$FENCE"
  echo "ffmpeg encoders in the image:"; echo "$FENCE"; echo "$enc"; echo "$FENCE"
  echo "PASS means the build works and the decoder is compiled in. It does not mean decoding works: that needs a Jetson (run with --runtime nvidia). Not tested here."
} | tee -a "$SUMMARY"
[[ -n $name ]]
