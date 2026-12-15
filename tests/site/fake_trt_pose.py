"""A CPU stand-in for a TensorRT pose engine at a set cost per crop, for orin_selfcheck.sh off an Orin."""

import os
import time

import numpy as np

from scs.site.pose_bench import ReferenceBackend


class FakeEngine(ReferenceBackend):
    """Reports runtime tensorrt and sleeps SCS_FAKE_MS_PER_CROP ms per crop in infer."""

    model_id = "fake-trt@test"
    runtime = "tensorrt"

    def infer(self, crops):  # type: ignore[no-untyped-def]
        time.sleep(float(os.environ.get("SCS_FAKE_MS_PER_CROP", "0")) * len(crops) / 1000)
        return np.full((len(crops), 17, 3), 0.5)
