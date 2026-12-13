"""Tests the memory peak sampler and the no-GPU fallback of the GPU benchmark without needing a GPU."""

import time

from scs.perception.gpu_bench import GpuMem


def test_peak_is_the_highest_sample_above_the_level_at_entry():
    mem = GpuMem(enabled=False)
    levels = iter([1_000_000_000, 1_000_000_000, 1_300_000_000, 1_900_000_000, 1_200_000_000])
    last = [1_200_000_000]

    def used() -> int:
        last[0] = next(levels, last[0])
        return last[0]

    mem.source, mem.used = "fake", used
    with mem.peak(every_s=0.001) as out:
        time.sleep(0.05)
    assert out["mb"] == 900.0


def test_no_gpu_means_no_memory_figure():
    mem = GpuMem(enabled=False)
    assert mem.source is None
    with mem.peak() as out:
        pass
    assert out == {}
