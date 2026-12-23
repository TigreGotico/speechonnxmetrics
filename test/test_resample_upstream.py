"""STOI and Allosaurus resample as their upstream packages do.

``fixtures/generate_stoi_resample_fixture.py`` and
``fixtures/generate_allosaurus_reference.py`` write the reference data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics.intrusive.stoi import estoi, stoi
from speechonnxmetrics.lect_fidelity.backends import AllosaurusBackend, allosaurus_features

FIXTURES = Path(__file__).parent / "fixtures"
XFAIL = pytest.mark.xfail(strict=True, reason="differs from the upstream code")
RATES = [8000, 16000, 22050, 44100, 48000]


@XFAIL
@pytest.mark.parametrize("rate", RATES)
def test_stoi_gets_the_audio_of_pystoi(rate) -> None:
    data = np.load(FIXTURES / "stoi_resample_reference.npz")
    from speechonnxmetrics._dsp.resample import oct_resample

    audio = oct_resample(data[f"clean_{rate}"].astype(np.float32) / 32768.0, rate, 10000)
    np.testing.assert_allclose(audio, data[f"clean10_{rate}"], rtol=0, atol=1e-6)


@XFAIL
@pytest.mark.parametrize("rate", RATES)
def test_stoi_and_estoi_match_pystoi_at_other_rates(rate) -> None:
    data = np.load(FIXTURES / "stoi_resample_reference.npz")
    ref, deg = (data[f"{k}_{rate}"].astype(np.float32) / 32768.0 for k in ("clean", "noisy"))
    got = [stoi(deg, rate, ref=ref), estoi(deg, rate, ref=ref)]
    np.testing.assert_allclose(got, data[f"scores_{rate}"], rtol=0, atol=1e-5)


@XFAIL
def test_allosaurus_gets_the_audio_of_allosaurus() -> None:
    ref = np.load(FIXTURES / "allosaurus_features_reference.npz")
    audio, sr = AllosaurusBackend()._load(ref["pcm"].astype(np.float32) / 32768.0, int(ref["rate"]))
    assert sr == 8000
    np.testing.assert_allclose(audio * 32768.0, ref["resampled"], rtol=0, atol=0.05)
    assert np.abs(allosaurus_features(audio) - ref["feats"]).max() < 1e-3
