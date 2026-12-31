"""Tests for the Kaldi filterbank in `speechonnxmetrics._dsp.fbank`.

Every expected value comes from plain loops over the Kaldi definition, written here.
"""
from __future__ import annotations

import cmath
import math

import numpy as np
import pytest

from speechonnxmetrics._dsp.fbank import fbank, hamming, mel_banks, povey

SR = 16000


def _mel(freq: float) -> float:
    return 1127.0 * math.log(1.0 + freq / 700.0)


def _banks(num_bins, padded_window, sample_rate, low_freq=20.0, high_freq=None):
    """Triangles with corners evenly spaced in mel, sampled at each FFT bin below Nyquist."""
    high_freq = sample_rate / 2 if high_freq is None else high_freq
    delta = (_mel(high_freq) - _mel(low_freq)) / (num_bins + 1)
    rows = []
    for b in range(num_bins):
        left, center, right = (_mel(low_freq) + (b + i) * delta for i in range(3))
        row = []
        for k in range(padded_window // 2):
            m = _mel(k * sample_rate / padded_window)
            row.append(max(0.0, min((m - left) / (center - left), (right - m) / (right - center))))
        rows.append(row)
    return rows


def _hamming(n: int) -> list[float]:
    return [0.54 - 0.46 * math.cos(2 * math.pi * k / (n - 1)) for k in range(n)]


@pytest.mark.parametrize(
    "num_bins, padded_window, sample_rate, edges, expected_edges",
    [
        (23, 512, SR, {}, {}),
        (80, 512, SR, {}, {}),
        # a negative high_freq is an offset from Nyquist
        (40, 256, 8000, {"low_freq": 40.0, "high_freq": -200.0},
         {"low_freq": 40.0, "high_freq": 3800.0}),
    ],
)
def test_kaldi_mel_banks_match_the_definition(
    num_bins, padded_window, sample_rate, edges, expected_edges
):
    expected = _banks(num_bins, padded_window, sample_rate, **expected_edges)
    actual = mel_banks(num_bins, padded_window, sample_rate, **edges)
    assert actual.shape == (num_bins, padded_window // 2)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def test_hamming_matches_the_formula():
    np.testing.assert_allclose(hamming(400), _hamming(400), rtol=0, atol=1e-9)


def test_povey_matches_the_formula():
    expected = [(0.5 - 0.5 * math.cos(2 * math.pi * k / 399)) ** 0.85 for k in range(400)]
    np.testing.assert_allclose(povey(400), expected, rtol=0, atol=1e-9)


def test_fbank_matches_a_loop_implementation():
    """Snipped frames, DC removal, pre-emphasis, window, zero padding, power, banks, log."""
    wave = np.random.default_rng(0).uniform(-0.5, 0.5, 750) + 0.25  # the offset is DC
    win, hop, padded, bins = 400, 160, 512, 23
    window = _hamming(win)
    banks = _banks(bins, padded, SR)
    twiddle = [cmath.exp(-2j * math.pi * k / padded) for k in range(padded)]

    expected = []
    for start in range(0, len(wave) - win + 1, hop):
        frame = [float(v) for v in wave[start:start + win]]
        mean = sum(frame) / win
        frame = [v - mean for v in frame]
        frame = [frame[i] - 0.97 * frame[max(i - 1, 0)] for i in range(win)]
        frame = [v * w for v, w in zip(frame, window)]
        # the samples past `win` are zero, so the DFT sum stops at `win`
        power = [
            abs(sum(v * twiddle[(k * n) % padded] for n, v in enumerate(frame))) ** 2
            for k in range(padded // 2)
        ]
        expected.append([math.log(sum(p * w for p, w in zip(power, row))) for row in banks])

    actual = fbank(wave, SR, win, hop, bins)
    assert actual.shape == (3, bins)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


def test_fbank_peaks_at_the_tone_bin():
    tone = 0.5 * np.sin(2 * np.pi * 1000.0 * np.arange(SR) / SR)
    bins = 80
    delta = (_mel(SR / 2) - _mel(20.0)) / (bins + 1)
    centres_hz = [
        700.0 * (math.exp((_mel(20.0) + (b + 1) * delta) / 1127.0) - 1.0) for b in range(bins)
    ]
    nearest = min(range(bins), key=lambda b: abs(centres_hz[b] - 1000.0))

    features = fbank(tone, SR, 400, 160, bins)
    assert int(features.mean(axis=0).argmax()) == nearest
