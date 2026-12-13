#!/usr/bin/env bash
# Builds the Jetson image on an arm64 CI host, lists the ffmpeg decoders inside it and writes a plain verdict to the
# job summary: it proves the build and what ffmpeg offers, never that hardware decode works (that needs a Jetson).
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
t0=$SECONDS
if ! docker build -f "$REPO/deploy/store/Dockerfile.jetson" -t scs-site:jetson "$REPO"; then
  printf '### Jetson image: build FAILED after %s s\nSee the job log. Nothing was verified.\n' "$((SECONDS - t0))" | tee -a "$SUMMARY"
  exit 1
fi
built=$((SECONDS - t0))
dec=$(docker run --rm --entrypoint ffmpeg scs-site:jetson -hide_banner -decoders 2>&1 | grep -E "nvv4l2|nvmpi|hevc " || true)
enc=$(docker run --rm --entrypoint ffmpeg scs-site:jetson -hide_banner -encoders 2>&1 | grep -E "nvmpi|libx264 " || true)
py=$(docker run --rm --entrypoint python scs-site:jetson -c "import scs.site, sys; print(sys.version.split()[0])" 2>&1 | tail -1)
size=$(docker image inspect scs-site:jetson --format '{{.Size}}' | awk '{printf "%.0f", $1 / 1e6}')
{
  echo "### Jetson image (arm64, $(uname -m) runner)"
  echo "Built in $built s, $size MB, python $py inside."
  echo; echo "ffmpeg decoders in the image:"; echo '```'; echo "$dec"; echo '```'
  echo "ffmpeg encoders in the image:"; echo '```'; echo "$enc"; echo '```'
  if grep -q hevc_nvv4l2dec <<<"$dec"; then echo "**hevc_nvv4l2dec is listed.**"
  elif grep -q hevc_nvmpi <<<"$dec"; then echo "**hevc_nvv4l2dec is NOT in this build; the jetson-ffmpeg decoder is hevc_nvmpi.**"
  else echo "**Neither hevc_nvv4l2dec nor hevc_nvmpi is listed.**"; fi
  echo "Listing a decoder is not decoding: running it needs a Jetson (\`--runtime nvidia\` mounts the real L4T libraries). Not tested here."
} | tee -a "$SUMMARY"
