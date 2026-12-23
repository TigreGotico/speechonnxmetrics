"""Peak memory of the resampler for rates with a small common divisor."""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from speechonnxmetrics._dsp import resample

MiB = 2**20


@pytest.mark.xfail(strict=True, reason="the kernel of all phases is built from float64 arrays")
@pytest.mark.parametrize("preset", [resample.kaiser_resample, resample.hann_resample])
def test_a_coprime_pair_resamples_without_the_kernel_of_all_phases(preset):
    x = np.zeros(1601, np.float32)  # as float32 the kernel of all phases is about 20 MiB
    tracemalloc.start()
    try:
        preset(x, 1601, 3200)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 24 * MiB


@pytest.mark.parametrize("preset", [resample.kaiser_resample, resample.hann_resample])
def test_the_size_of_a_kernel_block_does_not_change_the_output(monkeypatch, preset):
    x = np.random.default_rng(0).uniform(-1, 1, 2001).astype(np.float32)
    whole = preset(x, 2001, 3200)
    monkeypatch.setattr(resample, "_BLOCK", 1, raising=False)  # one phase at a time
    assert np.array_equal(preset(x, 2001, 3200), whole)
