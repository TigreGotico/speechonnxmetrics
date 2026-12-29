"""UTMOST metric: frontend contract against a tiny local ONNX graph, registry entry and
(network-marked) parity with the upstream torch model."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import registry, resolver
from speechonnxmetrics.mos import UTMOST
from speechonnxmetrics.mos.utmost import MIN_SAMPLES

FIXTURES = Path(__file__).parent / "fixtures"
TINY_GRAPH = FIXTURES / "tiny_utmost.onnx"

#: the graph is 1.7 GB, so CI fetches it in one job of the Python matrix
one_ci_python = pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") == "true" and sys.version_info[:2] != (3, 13),
    reason="the 1.7 GB UTMOST parity runs in the Python 3.13 job only",
)


@pytest.fixture
def metric(monkeypatch: pytest.MonkeyPatch) -> UTMOST:
    monkeypatch.setattr(resolver, "resolve", lambda *a, **k: str(TINY_GRAPH))
    return UTMOST()


def test_registered_as_a_noncommercial_download_backed_metric() -> None:
    entry = registry.get("utmost")
    assert entry.kind == "audio" and entry.requires_download and not entry.intrusive
    assert entry.range == (1.0, 5.0) and entry.higher_is_better
    assert "NonCommercial" in entry.description
    assert UTMOST().model.license == "CC-BY-NC-4.0"
    assert UTMOST().model.hf_repo == "OpenVoiceOS-Model-Exports/utmost-onnx"
    assert len(UTMOST().model.revision) == 40


def test_construction_creates_no_session() -> None:
    assert UTMOST()._session is None


def test_scores_through_the_graph_with_a_batched_float32_waveform(metric: UTMOST) -> None:
    audio = np.full(16000, 0.25, dtype=np.float32)
    assert metric(audio, 16000) == pytest.approx(3.25)
    assert metric.session.get_inputs()[0].name == "wave"


def test_frontend_shape_and_dtype() -> None:
    audio = np.linspace(-0.5, 0.5, 8000).astype(np.float64)
    feed = UTMOST()._frontend(audio, 16000)
    assert list(feed) == ["wave"]
    assert feed["wave"].shape == (1, 8000) and feed["wave"].dtype == np.float32
    assert np.allclose(feed["wave"][0], audio)


@pytest.mark.parametrize("n_samples", [1, 100, MIN_SAMPLES - 1])
def test_short_audio_is_zero_padded_to_one_wavlm_frame(n_samples: int) -> None:
    wave = UTMOST()._frontend(np.full(n_samples, 0.1, dtype=np.float32), 16000)["wave"]
    assert wave.shape == (1, MIN_SAMPLES)
    assert np.all(wave[0, :n_samples] == np.float32(0.1)) and np.all(wave[0, n_samples:] == 0)


def test_empty_audio_is_rejected(metric: UTMOST) -> None:
    with pytest.raises(ValueError, match="empty audio"):
        metric(np.array([], dtype=np.float32), 16000)


def test_audio_at_another_rate_is_resampled_to_16_khz(metric: UTMOST) -> None:
    tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000)).astype(np.float32)
    seen = []
    original = metric._frontend
    metric._frontend = lambda audio, sr: seen.append((audio.size, sr)) or original(audio, sr)
    metric(tone, 48000)
    assert seen == [(16000, 16000)]


def test_non_finite_output_raises() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        UTMOST()._postprocess([np.array([np.nan], dtype=np.float32)])


def test_ci_runs_the_python_of_the_utmost_parity() -> None:
    workflow = (Path(__file__).parents[1] / ".github" / "workflows" / "build-tests.yml").read_text()
    versions = re.search(r"python_versions: '(.*)'", workflow).group(1)
    assert "3.13" in json.loads(versions)


@pytest.mark.models
@one_ci_python
def test_parity_with_the_upstream_torch_model() -> None:
    """``utmost_fixture.json`` holds the qMOS of upstream ``utmost.load(fp16=False).predict``
    for the clip, a LibriSpeech test-clean utterance, as printed by the export job."""
    fixture = json.loads((FIXTURES / "utmost_fixture.json").read_text())
    for key, want in fixture.items():
        got = UTMOST()(str(FIXTURES.parent.parent / key), None)
        assert got == pytest.approx(want, abs=1e-3), key
