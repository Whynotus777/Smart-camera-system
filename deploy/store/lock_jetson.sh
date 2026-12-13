#!/usr/bin/env bash
# Regenerates the hash-pinned Python requirements of the Jetson image from uv.lock (python 3.10), so what the image installs
# cannot move between builds: torch and torchvision come from the pinned Jetson wheels and the CUDA wheels (nvidia-*, triton)
# are left out because the Jetson torch uses the toolkit copied from the build base.
set -euo pipefail
cd "$(dirname "$0")"
filter() {  # drop the requirement blocks of packages the Jetson image must not install
  python3 -c '
import re, sys
keep, text = True, sys.stdin.read()
out = []
for line in text.splitlines(keepends=True):
    if re.match(r"[A-Za-z0-9]", line):
        keep = not re.match(r"(nvidia-.*-cu12|triton|cuda-)", line)
    if keep:
        out.append(line)
sys.stdout.write("".join(out))'
}
export_reqs() { uv export --frozen --format requirements-txt --no-emit-project --no-header --no-dev --python 3.10 "$@" | filter; }
export_reqs --extra perception --extra upload > requirements-jetson-lean.txt
export_reqs --extra perception --extra upload --extra engine --extra torch --no-emit-package torch --no-emit-package torchvision \
  > requirements-jetson.txt
