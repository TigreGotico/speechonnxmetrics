"""``soxr_hq_resample`` against soxr.

``fixtures/generate_soxr_fixture.py`` made the expected values with librosa and soxr.
"""
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp.resample import soxr_hq_resample

FIXTURE = np.load(Path(__file__).parent / "fixtures" / "soxr_hq_reference.npz")
OUTPUTS = [key for key in FIXTURE.files if "/" in key]


@pytest.mark.parametrize("key", OUTPUTS)
def test_equals_soxr(key):
    signal, orig_sr, new_sr = key.split("/")
    out = soxr_hq_resample(FIXTURE[signal], int(orig_sr), int(new_sr))
    assert out.dtype == np.float32
    assert out.shape == FIXTURE[key].shape
    # soxr sums in float32 through an FFT, which gives an error of a few 1e-6
    assert np.abs(out - FIXTURE[key]).max() < 1e-5


@pytest.mark.parametrize("x", [np.zeros(0, dtype=np.float32), np.ones(7, dtype=np.float32)])
def test_same_rate_and_no_samples_change_nothing(x):
    np.testing.assert_array_equal(soxr_hq_resample(x, 16000, 16000), x)
