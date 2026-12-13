#!/usr/bin/env python3
"""Reports per-layer image sizes and fails when an image's total moves over 2% from image_baseline.json.

A floating input or a careless COPY then shows up in CI instead of on a customer's disk.

  image_report.py BASELINE NAME=IMAGE...            # report and compare; exit 1 past the tolerance
  image_report.py BASELINE NAME=IMAGE... --update   # record the current sizes as the new baseline
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

TOLERANCE = 0.02
MIN_LAYER_MB = 5.0  # layers below this are noise in the report


def history(image: str) -> list[dict]:
    """Layers newest first as {mb, by}; by is the build step with the ARG prefix cut off."""
    cmd = ["docker", "history", "--no-trunc", "--human=false", "--format", "{{.Size}}\t{{.CreatedBy}}", image]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout  # noqa: S603 - fixed argv
    layers = []
    for line in out.splitlines():
        size, _, by = line.partition("\t")
        by = re.sub(r"^\|\d+ [^/]*?(?= /bin/sh)", "", by)
        by = by.replace("/bin/sh -c ", "").replace("#(nop) ", "").strip()
        layers.append({"mb": round(int(size) / 1e6, 1), "by": by[:110]})
    return layers


def total(layers: list[dict]) -> float:
    return round(sum(layer["mb"] for layer in layers), 1)


def compare(base: dict, now: list[dict], tolerance: float = TOLERANCE) -> tuple[bool, list[str]]:
    """(ok, notes): the total against the baseline, then each layer that moved by more than the tolerance."""
    was, is_ = base["total_mb"], total(now)
    drift = (is_ - was) / was if was else 0.0
    notes = [f"total {was:.0f} MB -> {is_:.0f} MB ({drift:+.1%}, tolerance {tolerance:.0%})"]
    old = {layer["by"]: layer["mb"] for layer in base["layers"]}
    for layer in now:
        before = old.get(layer["by"])
        if before is None:
            if layer["mb"] >= MIN_LAYER_MB:
                notes.append(f"new layer {layer['mb']:.1f} MB: {layer['by']}")
        elif abs(layer["mb"] - before) > max(MIN_LAYER_MB, tolerance * before):
            notes.append(f"layer {before:.1f} -> {layer['mb']:.1f} MB: {layer['by']}")
    for by, mb in old.items():
        if mb >= MIN_LAYER_MB and by not in {layer["by"] for layer in now}:
            notes.append(f"gone layer {mb:.1f} MB: {by}")
    return abs(drift) <= tolerance, notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("images", nargs="+", help="NAME=IMAGE")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    a = ap.parse_args(argv)
    base = json.loads(a.baseline.read_text()) if a.baseline.exists() else {}
    ok, current = True, {}
    for spec in a.images:
        name, _, image = spec.partition("=")
        layers = history(image)
        current[name] = {"total_mb": total(layers), "layers": [x for x in layers if x["mb"] >= MIN_LAYER_MB]}
        print(f"### {name} ({image}): {total(layers):.0f} MB\n\n| MB | layer |\n|---|---|")
        for layer in layers:
            if layer["mb"] >= MIN_LAYER_MB:
                print(f"| {layer['mb']:.1f} | {layer['by'].replace('|', '/')} |")
        if name in base and not a.update:
            good, notes = compare(base[name], layers, a.tolerance)
            ok = ok and good
            print("\n" + ("PASS" if good else "FAIL") + " against baseline: " + "\n- ".join(notes))
        elif not a.update:
            print("\nNo baseline recorded for this image.")
    print("\nBASELINE_JSON " + json.dumps(current))
    if a.update:
        a.baseline.write_text(json.dumps(current, indent=1) + "\n")
        print(f"baseline written to {a.baseline}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
