"""SQUIM objective against torchaudio.

``fixtures/generate_squim_objective_fixture.py`` writes the reference scores.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp.audio import load_audio
from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics.mos.squim import SquimObjective

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "squim_objective_fixture.json").read_text())
SR = 16000


class _Session:
    def run(self, _names, feed):
        self.wave = feed["wave"]
        return [np.array([v], dtype=np.float32) for v in (0.5, 2.0, -3.0)]


def test_the_outputs_are_named() -> None:
    metric = SquimObjective()
    metric._session = _Session()
    clip = np.linspace(-0.5, 0.5, 400, dtype=np.float32)
    assert metric(clip, SR) == {"stoi": 0.5, "pesq": 2.0, "si_sdr": -3.0}
    np.testing.assert_array_equal(metric._session.wave, clip[None])


def test_a_clip_below_one_frame_is_rejected() -> None:
    with pytest.raises(ValueError, match="too short"):
        SquimObjective()(np.full(63, 0.5, dtype=np.float32), SR)


@pytest.mark.models
def test_parity_with_torchaudio() -> None:
    with SquimObjective() as metric:
        for clip in REFERENCE["clips"]:
            x, rate = load_audio(FIXTURES / "audio" / clip["file"], sample_rate=None)
            if clip["samples"]:
                x = np.resize(x[SR:], clip["samples"])
            if clip.get("resampled"):
                x = hann_resample(x, rate, clip["rate"])
                rate = clip["rate"]
            got, want = metric(x, rate), clip["scores"]
            assert got["stoi"] == pytest.approx(want["stoi"], abs=1e-4), clip
            assert got["pesq"] == pytest.approx(want["pesq"], abs=1e-3), clip
            assert got["si_sdr"] == pytest.approx(want["si_sdr"], abs=1e-2), clip
