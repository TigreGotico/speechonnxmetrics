"""UTMOST metric: frontend contract against a tiny local ONNX graph, registry entry and
(network-marked) parity with the upstream torch model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from huggingface_hub import get_token
from onnx import TensorProto, helper

from speechonnxmetrics import registry, resolver
from speechonnxmetrics.mos import UTMOST
from speechonnxmetrics.mos.utmost import MIN_SAMPLES

FIXTURES = Path(__file__).parent / "fixtures"

needs_weights = pytest.mark.skipif(
    not get_token(), reason="UTMOST weights are not downloadable here (no HF token)"
)


@pytest.fixture
def tiny_graph(tmp_path: Path) -> Path:
    """Graph with UTMOST's I/O names and dynamic time axis: ``mos = 3 + mean(wave)``."""
    wave = helper.make_tensor_value_info("wave", TensorProto.FLOAT, [1, "time"])
    mos = helper.make_tensor_value_info("mos", TensorProto.FLOAT, [1])
    three = helper.make_tensor("three", TensorProto.FLOAT, [1], [3.0])
    nodes = [
        helper.make_node("ReduceMean", ["wave"], ["mean"], axes=[1], keepdims=0),
        helper.make_node("Add", ["mean", "three"], ["mos"]),
    ]
    graph = helper.make_graph(nodes, "tiny", [wave], [mos], initializer=[three])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "utmost.onnx"
    onnx.save(model, path)
    return path


@pytest.fixture
def metric(tiny_graph: Path, monkeypatch: pytest.MonkeyPatch) -> UTMOST:
    monkeypatch.setattr(resolver, "resolve", lambda *a, **k: str(tiny_graph))
    return UTMOST()


def test_registered_as_a_noncommercial_download_backed_metric() -> None:
    entry = registry.get("utmost")
    assert entry.kind == "audio" and entry.requires_download and not entry.intrusive
    assert entry.range == (1.0, 5.0) and entry.higher_is_better
    assert "NonCommercial" in entry.description
    assert UTMOST().model.license == "CC-BY-NC-4.0"
    assert UTMOST().model.hf_repo == "TigreGotico/utmost-onnx"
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


@pytest.mark.models
@needs_weights
def test_parity_with_the_upstream_torch_model() -> None:
    """``utmost_fixture.json`` holds the qMOS of upstream ``utmost.load(fp16=False).predict``
    for the clip, a LibriSpeech test-clean utterance, as printed by the export job."""
    fixture = json.loads((FIXTURES / "utmost_fixture.json").read_text())
    for key, want in fixture.items():
        got = UTMOST()(str(FIXTURES.parent.parent / key), None)
        assert got == pytest.approx(want, abs=1e-3), key
