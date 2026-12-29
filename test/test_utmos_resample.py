"""UTMOS and UTMOST resample as their upstream models do.

``fixtures/generate_utmos_resample_fixture.py`` writes the reference data with upstream
SpeechMOS and UTMOST.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics.mos.utmos import UTMOS
from speechonnxmetrics.mos.utmost import UTMOST

FIXTURES = Path(__file__).parent / "fixtures"
RESAMPLES = FIXTURES / "utmos_resample_reference.npz"
SCORES = FIXTURES / "utmos_resample_fixture.json"
RATES = [8000, 22050, 48000]

#: the UTMOST graph is 1.7 GB, so CI fetches it in one job of the Python matrix
one_ci_python = pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") == "true" and sys.version_info[:2] != (3, 13),
    reason="the 1.7 GB UTMOST parity runs in the Python 3.13 job only",
)


class _Session:
    def run(self, _names, feed):
        self.wave = feed["wave"]
        return [np.array([3.0], dtype=np.float32)]


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("cls", [UTMOS, UTMOST], ids=lambda c: c.name)
def test_the_model_gets_the_upstream_audio(cls, rate) -> None:
    data = np.load(RESAMPLES)
    metric = cls()
    metric._session = _Session()
    metric(data[f"clip_{rate}"], rate)
    # upstream builds the whole kernel in float32, so the outputs differ by less than 3e-5
    np.testing.assert_allclose(metric._session.wave[0], data[f"hann16_{rate}"], rtol=0, atol=5e-5)


@pytest.mark.models
@pytest.mark.parametrize(
    "cls",
    [UTMOS, pytest.param(UTMOST, marks=one_ci_python)],
    ids=lambda c: c.name,
)
def test_parity_with_upstream_at_other_rates(cls) -> None:
    want = json.loads(SCORES.read_text())[cls.name]
    data = np.load(RESAMPLES)
    with cls() as metric:
        got = {str(rate): metric(data[f"clip_{rate}"], rate) for rate in RATES}
    assert got == pytest.approx(want, abs=1e-4)
