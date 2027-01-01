"""Audiobox-Aesthetics: windows, masks and the weighted mean against data of Meta's package,
the runs on a stub session, the registry entry and (network-marked) parity of the scores.

``fixtures/generate_audiobox_aesthetics_fixture.py`` writes the reference data with the
unmodified ``audiobox_aesthetics`` package.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import SilentAudioError, api, registry
from speechonnxmetrics.mos import AudioboxAesthetics
from speechonnxmetrics.mos.audiobox_aesthetics import WINDOW, windows

FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIXTURES))
from generate_audiobox_aesthetics_fixture import RATES, ramp, speech_at, stereo  # noqa: E402

REFERENCE = json.loads((FIXTURES / "audiobox_aesthetics_fixture.json").read_text())
SCORES = REFERENCE["scores"]


class StubSession:
    """Returns the rows of ``scores`` on successive runs."""

    def __init__(self, scores: list[list[float]]) -> None:
        self.scores = scores
        self.feeds: list[dict[str, np.ndarray]] = []

    def run(self, _names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds.append(feed)
        return [np.array([self.scores[len(self.feeds) - 1]], dtype=np.float32)]


def stubbed(scores: list[list[float]]) -> tuple[AudioboxAesthetics, StubSession]:
    metric = AudioboxAesthetics()
    metric._session = session = StubSession(scores)
    return metric, session


@pytest.mark.parametrize("n_samples", sorted(map(int, REFERENCE["windows"])))
def test_windows_and_masks_equal_the_reference_windows(n_samples: int) -> None:
    want = REFERENCE["windows"][str(n_samples)]
    wav, mask = windows(ramp(n_samples))
    assert mask.sum(axis=1).tolist() == want["real_samples"]
    assert (wav.dtype, mask.dtype) == (np.float32, np.bool_)
    assert hashlib.sha256(wav.tobytes()).hexdigest() == want["wav_sha256"]
    assert hashlib.sha256(mask.tobytes()).hexdigest() == want["mask_sha256"]


def test_the_reference_window_scores_pool_to_the_reference_scores() -> None:
    pooling = REFERENCE["pooling"]
    metric, session = stubbed(pooling["windows"])
    got = metric(str(FIXTURES.parent.parent / pooling["clip"]), None)
    assert len(session.feeds) == 2
    want = {axis.lower(): value for axis, value in SCORES[pooling["clip"]].items()}
    assert got == pytest.approx(want, abs=1e-5)


def test_each_window_is_one_run_with_a_batch_of_one() -> None:
    metric, session = stubbed([[1, 2, 3, 4], [5, 6, 7, 8]])
    got = metric(ramp(WINDOW + WINDOW // 4), 16000)
    assert [(f["wav"].shape, f["mask"].shape) for f in session.feeds] == [((1, WINDOW), (1, WINDOW))] * 2
    # The second window holds a quarter of the samples of the first: (4 * a + b) / 5.
    assert got == pytest.approx({"ce": 1.8, "cu": 2.8, "pc": 3.8, "pq": 4.8})


def test_audio_at_another_rate_is_resampled_to_16_khz() -> None:
    metric, session = stubbed([[1, 2, 3, 4]])
    metric(np.full(48000, 0.1, dtype=np.float32), 48000)
    assert session.feeds[0]["mask"].sum() == 16000


@pytest.mark.parametrize("rate", RATES)
def test_the_resampler_is_the_one_of_the_reference_package(rate: int) -> None:
    # The 16 kHz clips come from torchaudio's Resample transform. The functional form, which
    # Meta's package calls, stays within 5e-5 of it. The Kaiser preset differs by 0.009 or more.
    clips = np.load(FIXTURES / "scoreq_resample_reference.npz")
    want = clips[f"b16_{rate}"]
    metric, session = stubbed([[1, 2, 3, 4]])
    metric(clips[f"b_{rate}"], rate)
    np.testing.assert_allclose(session.feeds[0]["wav"][0, : want.size], want, rtol=0, atol=5e-5)


def test_stereo_audio_is_averaged() -> None:
    metric, session = stubbed([[1, 2, 3, 4]])
    metric(np.tile(np.float32([0.25, 0.5]), (16000, 1)), 16000)
    np.testing.assert_array_equal(session.feeds[0]["wav"][0, :16000], np.float32(0.375))


def test_score_flattens_the_four_axes(monkeypatch: pytest.MonkeyPatch) -> None:
    metric = registry.get("audiobox_aesthetics").fn
    monkeypatch.setattr(metric, "_session", StubSession([[1, 2, 3, 4]]))
    assert api.score(ramp(16000), ["audiobox_aesthetics"], sr=16000) == {
        "audiobox_aesthetics.ce": 1.0,
        "audiobox_aesthetics.cu": 2.0,
        "audiobox_aesthetics.pc": 3.0,
        "audiobox_aesthetics.pq": 4.0,
    }


def test_digital_silence_and_empty_audio_never_reach_the_model() -> None:
    metric, session = stubbed([])
    with pytest.raises(SilentAudioError):
        metric(np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="empty"):
        metric(np.zeros(0, dtype=np.float32), 16000)
    assert session.feeds == []


def test_scores_outside_the_nominal_scale_are_not_clamped() -> None:
    metric, _ = stubbed([[0.5, 11.5, -2.0, 10.25]])
    assert metric(ramp(16000), 16000) == {"ce": 0.5, "cu": 11.5, "pc": -2.0, "pq": 10.25}


def test_a_non_finite_score_raises() -> None:
    metric, _ = stubbed([[1, float("nan"), 3, 4]])
    with pytest.raises(ValueError, match="non-finite"):
        metric(ramp(16000), 16000)


def test_registered_with_a_model_pinned_to_a_commit() -> None:
    entry = registry.get("audiobox_aesthetics")
    assert entry.kind == "audio" and entry.requires_download and not entry.intrusive
    assert entry.range == (1.0, 10.0) and entry.higher_is_better
    assert "not a MOS" in entry.description
    assert entry.fn.model.license == "CC-BY-4.0"
    assert entry.fn.model_info == {
        "repo_id": "OpenVoiceOS-Model-Exports/audiobox-aesthetics-onnx",
        "filename": "audiobox-aesthetics.onnx",
        "revision": "6ed11a04fcd2076a16cf41b3d3987cc616e09180",
    }


SIGNALS = {"stereo": lambda: (stereo(), 16000)} | {
    f"speech at {rate} Hz": lambda rate=rate: (speech_at(rate), rate) for rate in RATES
}


@pytest.mark.models
@pytest.mark.parametrize("name", sorted(SCORES))
def test_parity_with_the_reference_package(name: str) -> None:
    audio, sr = SIGNALS[name]() if name in SIGNALS else (str(FIXTURES.parent.parent / name), None)
    want = {axis.lower(): value for axis, value in SCORES[name].items()}
    assert registry.get("audiobox_aesthetics").fn(audio, sr) == pytest.approx(want, abs=5e-5)
