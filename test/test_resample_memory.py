"""Peak memory and accuracy of the resampler for rates with a small common divisor."""
from __future__ import annotations

import math
import tracemalloc

import numpy as np
import pytest

from speechonnxmetrics._dsp import resample

MiB = 2**20
RATES = (8000, 16000, 22050, 24000, 44100, 48000)


@pytest.mark.parametrize("preset", [resample.kaiser_resample, resample.hann_resample])
@pytest.mark.parametrize("orig_sr, new_sr", [(1601, 3200), (8001, 16000)])
def test_a_coprime_pair_resamples_without_the_kernel_of_all_phases(preset, orig_sr, new_sr):
    x = np.zeros(orig_sr, np.float32)  # one second
    tracemalloc.start()
    try:
        preset(x, orig_sr, new_sr)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 48 * MiB


def _direct_sum(x, orig_sr, new_sr, lpw, rolloff, beta):
    """torchaudio's resampler as one float64 sum over the input for each output sample."""
    g = math.gcd(orig_sr, new_sr)
    orig, new = orig_sr // g, new_sr // g
    base = min(orig, new) * rolloff
    out = np.empty(-(-len(x) * new // orig))
    for n in range(len(out)):
        frame, phase = divmod(n, new)
        # torchaudio's Hann preset holds the phase offsets in float32
        offset = -phase / new if beta else float(np.float32(-phase) / np.float32(new))
        t = ((np.arange(len(x)) - frame * orig) / orig + offset) * base
        near = np.abs(t) < lpw
        if beta:
            window = np.i0(beta * np.sqrt(1 - (t[near] / lpw) ** 2)) / np.i0(beta)
        else:
            window = np.cos(np.pi * t[near] / lpw / 2) ** 2
        out[n] = np.sum(x[near] * np.sinc(t[near]) * window) * base / orig
    return out


@pytest.mark.parametrize("preset, args", [
    (resample.kaiser_resample, (16, 0.945, 14.769656459379492)),
    (resample.hann_resample, (6, 0.99, None)),
])
@pytest.mark.parametrize("orig_sr", [1601, 8001, 44056])
def test_coprime_rates_match_a_float64_sum(preset, args, orig_sr):
    new_sr = 3200 if orig_sr == 1601 else 16000  # each grid needs several kernel blocks
    x = np.random.default_rng(0).uniform(-1, 1, 400).astype(np.float32)
    assert np.max(np.abs(preset(x, orig_sr, new_sr) - _direct_sum(x, orig_sr, new_sr, *args))) < 1e-6


@pytest.mark.parametrize("preset", [resample.kaiser_resample, resample.hann_resample])
def test_each_pair_of_common_rates_is_one_kernel_block(monkeypatch, preset):
    x = np.random.default_rng(0).uniform(-1, 1, 4800).astype(np.float32)
    cases = [(a, b) for a in RATES for b in RATES]
    default = [preset(x, a, b) for a, b in cases]
    monkeypatch.setattr(resample, "_BLOCK", 1 << 30)
    for (a, b), y in zip(cases, default):
        assert np.array_equal(preset(x, a, b), y), (a, b)
