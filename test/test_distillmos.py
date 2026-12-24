"""DistillMOS against Microsoft's package.

``fixtures/generate_distillmos_fixture.py`` writes the reference scores with PyPI
``distillmos`` 0.9.1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp.audio import load_audio
from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics.mos.distillmos import WINDOW_SAMPLES, DistillMOS, windows

FIXTURES = Path(__file__).parent / "fixtures"
SR = 16000
REFERENCE = json.loads((FIXTURES / "distillmos_fixture.json").read_text())


class _Session:
    def __init__(self) -> None:
        self.batches: list[int] = []

    def run(self, _names, feed):
        self.batches.append(len(feed["wave"]))
        return [feed["wave"][:, :1]]


@pytest.mark.parametrize(
    "samples,starts",
    [
        (400, [0]),
        (WINDOW_SAMPLES, [0]),
        (WINDOW_SAMPLES + 1, [0, 1]),
        (WINDOW_SAMPLES + 16000, [0, 16000]),
        (WINDOW_SAMPLES + 16001, [0, 8000, 16001]),
    ],
)
def test_windows_are_spaced_evenly_at_most_one_second_apart(samples, starts) -> None:
    clip = np.arange(samples, dtype=np.float32)
    out = windows(clip)
    assert out.shape == (len(starts), WINDOW_SAMPLES)
    assert out[:, 0].tolist() == starts


def test_a_short_clip_is_padded_with_zeros() -> None:
    out = windows(np.ones(400, dtype=np.float32))
    assert out[0, :400].sum() == 400 and not out[0, 400:].any()


def test_a_long_clip_runs_in_batches_and_gives_the_mean_of_its_windows() -> None:
    metric = DistillMOS()
    metric._session = _Session()
    clip = np.linspace(0.1, 0.5, WINDOW_SAMPLES + 20 * 16000, dtype=np.float32)
    score = metric(clip, 16000)
    assert metric._session.batches == [8, 8, 5]
    assert score == pytest.approx(float(np.mean(windows(clip)[:, 0])), abs=1e-6)


@pytest.mark.models
def test_parity_with_the_publisher() -> None:
    with DistillMOS() as metric:
        for clip in REFERENCE["clips"]:
            x, rate = load_audio(FIXTURES / "audio" / clip["file"], sample_rate=None)
            if clip["samples"]:
                x = np.resize(x[SR:], clip["samples"])
            if clip.get("resampled"):
                x = hann_resample(x, rate, clip["rate"])
                rate = clip["rate"]
            assert metric(x, rate) == pytest.approx(clip["mos"], abs=1e-4), clip
