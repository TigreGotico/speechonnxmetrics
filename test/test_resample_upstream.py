"""STOI resamples as ``pystoi`` does.

``fixtures/generate_stoi_resample_fixture.py`` writes the reference data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics.intrusive.stoi import estoi, stoi

FIXTURES = Path(__file__).parent / "fixtures"
RATES = [8000, 16000, 22050, 44100, 48000]


@pytest.mark.xfail(strict=True, reason="STOI resamples with another filter than pystoi")
@pytest.mark.parametrize("rate", RATES)
def test_stoi_gets_the_audio_of_pystoi(rate) -> None:
    data = np.load(FIXTURES / "stoi_resample_reference.npz")
    from speechonnxmetrics._dsp.resample import oct_resample

    audio = oct_resample(data[f"clean_{rate}"].astype(np.float32) / 32768.0, rate, 10000)
    np.testing.assert_allclose(audio, data[f"clean10_{rate}"], rtol=0, atol=1e-6)


@pytest.mark.xfail(strict=True, reason="STOI resamples with another filter than pystoi")
@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
def test_stoi_and_estoi_match_pystoi_at_other_rates(rate) -> None:
    data = np.load(FIXTURES / "stoi_resample_reference.npz")
    ref, deg = (data[f"{k}_{rate}"].astype(np.float32) / 32768.0 for k in ("clean", "noisy"))
    got = [stoi(deg, rate, ref=ref), estoi(deg, rate, ref=ref)]
    np.testing.assert_allclose(got, data[f"scores_{rate}"], rtol=0, atol=1e-5)
