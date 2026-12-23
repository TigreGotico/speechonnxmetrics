"""PLCMOS: the frontend against features of Microsoft's reference script, the runs on a
stub session, the registry entry and (network-marked) parity with the reference scores.

``fixtures/generate_plcmos_fixture.py`` writes the reference data with the unmodified
``PLCMOS/plc_mos.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import SilentAudioError, registry
from speechonnxmetrics.mos import PLCMOS
from speechonnxmetrics.mos.plcmos import MIN_SAMPLES, features

FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(FIXTURES))
from generate_plcmos_fixture import held_signal, signal  # noqa: E402

REFERENCE = np.load(FIXTURES / "plcmos_reference.npz")
SCORES = json.loads((FIXTURES / "plcmos_fixture.json").read_text())


class StubSession:
    """Returns 1, 2, 3, ... on successive runs."""

    def __init__(self) -> None:
        self.feeds: list[dict[str, np.ndarray]] = []

    def run(self, _names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds.append(feed)
        return [np.array([len(self.feeds)], dtype=np.float32)]


def stubbed() -> tuple[PLCMOS, StubSession]:
    metric = PLCMOS()
    metric._session = session = StubSession()
    return metric, session


def test_features_equal_the_reference_features() -> None:
    got = features(signal())
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, REFERENCE["features"])


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.0.0",
    reason="the stored bins of rounding noise come from the FFT of NumPy 2",
)
def test_features_of_a_held_level_equal_the_reference_features() -> None:
    np.testing.assert_array_equal(features(held_signal()), REFERENCE["held_features"])


@pytest.mark.parametrize("n_samples,frames", [(1281, 7), (1536, 7), (1537, 8), (16000, 64)])
def test_the_last_frame_is_padded_to_full_length(n_samples: int, frames: int) -> None:
    assert features(np.full(n_samples, 0.1)).shape == (frames, 257)


def test_one_run_for_each_of_the_reference_embeddings_and_the_mean_of_the_scores() -> None:
    metric, session = stubbed()
    assert metric(signal(), 16000) == 8.0  # mean of 1..15
    assert len(session.feeds) == 15
    np.testing.assert_array_equal(
        np.concatenate([f["rater_embed"] for f in session.feeds]), REFERENCE["embeds"]
    )
    for feed in session.feeds:
        assert feed["degraded_audio"].shape == (1, 1, 17, 257)
        np.testing.assert_array_equal(feed["degraded_audio"][0, 0], REFERENCE["features"])


def test_the_global_random_state_is_not_touched() -> None:
    np.random.seed(5)
    want = np.random.random(3)
    np.random.seed(5)
    stubbed()[0](signal(), 16000)
    np.testing.assert_array_equal(np.random.random(3), want)


def test_audio_at_another_rate_is_resampled_to_16_khz() -> None:
    metric, session = stubbed()
    metric(np.full(48000, 0.1, dtype=np.float32), 48000)
    assert session.feeds[0]["degraded_audio"].shape == (1, 1, 64, 257)


@pytest.mark.parametrize("n_samples", [0, 1, MIN_SAMPLES - 1])
def test_audio_below_seven_frames_is_rejected(n_samples: int) -> None:
    metric, session = stubbed()
    with pytest.raises(ValueError, match="at least 1281 samples"):
        metric(np.full(n_samples, 0.1, dtype=np.float32), 16000)
    assert session.feeds == []


def test_digital_silence_never_reaches_the_model() -> None:
    metric, session = stubbed()
    with pytest.raises(SilentAudioError):
        metric(np.zeros(16000, dtype=np.float32), 16000)
    assert session.feeds == []


def test_registered_with_a_model_pinned_by_url_and_sha256() -> None:
    entry = registry.get("plcmos")
    assert entry.kind == "audio" and entry.requires_download and not entry.intrusive
    assert entry.range == (1.0, 5.0) and entry.higher_is_better
    assert entry.fn._session is None
    assert entry.fn.model.license == "MIT"
    assert entry.fn.model_info == {
        "url": "https://raw.githubusercontent.com/microsoft/PLC-Challenge/"
        "5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/plcmos_v2.onnx",
        "sha256": "c0ad3fc64ef9682b4749c0e96636b41c73b4b30bd123b9348feea06a96895286",
    }


@pytest.mark.models
@pytest.mark.parametrize("clip", sorted(SCORES))
def test_parity_with_the_reference_script(clip: str) -> None:
    got = PLCMOS()(str(FIXTURES.parent.parent / clip), None)
    # The thread count of ONNX Runtime moves a score by up to 2e-6.
    assert got == pytest.approx(SCORES[clip], abs=1e-4)


@pytest.mark.models
def test_the_shortest_accepted_clip_scores() -> None:
    audio = np.random.RandomState(0).uniform(-0.5, 0.5, MIN_SAMPLES).astype(np.float32)
    assert 1.0 <= PLCMOS()(audio, 16000) <= 5.0
