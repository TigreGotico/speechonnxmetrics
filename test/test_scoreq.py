"""SCOREQ: the input contract and the two-input distance with stub sessions, and
(network-marked) parity with the upstream ``scoreq`` package."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import SilentAudioError, api, registry
from speechonnxmetrics.mos import SCOREQ, SCOREQRef, SCOREQRefSynthetic, SCOREQSynthetic

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "test" / "fixtures" / "scoreq_fixture.json"
TONE = (0.1 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)).astype(np.float32)
ALL = [SCOREQ, SCOREQSynthetic, SCOREQRef, SCOREQRefSynthetic]
ZENODO = "https://zenodo.org/records/15739280/files/"


class _Session:
    """Returns the queued outputs in order and records each input."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.feeds = []

    def run(self, names, feed):
        self.feeds.append(feed["audio_input"])
        return [np.asarray(self.outputs.pop(0), dtype=np.float32)]


@pytest.mark.parametrize(
    "cls,name,filename",
    [
        (SCOREQ, "scoreq", "adapt_nr_telephone.onnx"),
        (SCOREQSynthetic, "scoreq_synthetic", "adapt_nr_synthetic.onnx"),
        (SCOREQRef, "scoreq_ref", "fixed_nmr_telephone.onnx"),
        (SCOREQRefSynthetic, "scoreq_ref_synthetic", "fixed_nmr_synthetic.onnx"),
    ],
)
def test_each_name_loads_the_file_that_upstream_loads(cls, name, filename) -> None:
    metric = cls()
    assert metric.name == name
    assert metric.model_info["url"] == ZENODO + filename
    assert len(metric.model_info["sha256"]) == 64
    assert metric.model.license == "CC-BY-NC-4.0"
    assert metric._session is None


@pytest.mark.parametrize(
    "name,intrusive,rng,higher",
    [
        ("scoreq", False, None, True),
        ("scoreq_synthetic", False, None, True),
        ("scoreq_ref", True, (0.0, 2.0), False),
        ("scoreq_ref_synthetic", True, (0.0, 2.0), False),
    ],
)
def test_registry_entry(name, intrusive, rng, higher) -> None:
    entry = registry.get(name)
    assert entry.kind == "audio" and entry.requires_download
    assert (entry.intrusive, entry.range, entry.higher_is_better) == (intrusive, rng, higher)
    assert "NonCommercial" in entry.description


@pytest.mark.parametrize(
    "n_samples,padded",
    [(1, 640), (320, 640), (321, 640), (640, 640), (641, 960), (16000, 16000), (16001, 16320)],
)
def test_audio_is_zero_padded_to_a_multiple_of_320(n_samples, padded) -> None:
    wave_in = SCOREQ()._frontend(np.full(n_samples, 0.5, dtype=np.float32), 16000)["audio_input"]
    assert wave_in.shape == (1, padded) and wave_in.dtype == np.float32
    assert np.all(wave_in[0, :n_samples] == 0.5) and np.all(wave_in[0, n_samples:] == 0)


@pytest.mark.parametrize("cls", [SCOREQ, SCOREQSynthetic])
def test_no_reference_score_is_the_model_output(cls) -> None:
    metric = cls()
    metric._session = _Session([[3.25]])
    assert metric(TONE, 16000) == 3.25
    np.testing.assert_array_equal(metric._session.feeds[0][0], TONE)


@pytest.mark.parametrize("cls", [SCOREQRef, SCOREQRefSynthetic])
def test_reference_score_is_the_euclidean_distance_of_the_embeddings(cls) -> None:
    metric = cls()
    metric._session = _Session([[1.0, 0.0]], [[0.0, 1.0]])
    assert metric(TONE, 16000, ref=TONE[:8000]) == pytest.approx(2**0.5)
    assert [f.shape for f in metric._session.feeds] == [(1, 16000), (1, 8000)]


def test_reference_keeps_its_own_rate_and_length() -> None:
    metric = SCOREQRef()
    metric._session = _Session([[1.0]], [[1.0]])
    metric(TONE, 16000, ref=np.full(3 * 48000, 0.1, dtype=np.float32), ref_sr=48000)
    assert [f.shape for f in metric._session.feeds] == [(1, 16000), (1, 48000)]


def test_reference_rate_defaults_to_the_rate_of_the_clip() -> None:
    metric = SCOREQRef()
    metric._session = _Session([[1.0]], [[1.0]])
    metric(np.full(8000, 0.1, dtype=np.float32), 8000, ref=np.full(4000, 0.1, dtype=np.float32))
    assert [f.shape for f in metric._session.feeds] == [(1, 16000), (1, 8000)]


def test_reference_mode_needs_a_reference() -> None:
    with pytest.raises(ValueError, match="scoreq_ref.*requires ref"):
        SCOREQRef()(TONE, 16000)
    with pytest.raises(ValueError, match="scoreq_ref.*requires refs"):
        api.score(TONE, ["scoreq_ref"], sr=16000)


def test_score_batch_passes_the_reference(monkeypatch) -> None:
    metric = registry.get("scoreq_ref").fn
    monkeypatch.setattr(metric, "_session", _Session([[0.0, 0.0]], [[0.6, 0.8]]))
    row = api.score(TONE, ["scoreq_ref"], ref=TONE[:4000], sr=16000)
    assert row == {"scoreq_ref": pytest.approx(1.0)}
    assert [f.shape for f in metric._session.feeds] == [(1, 16000), (1, 4160)]


@pytest.mark.parametrize("cls", [SCOREQ, SCOREQSynthetic])
def test_no_reference_mode_refuses_digital_silence(cls) -> None:
    metric = cls()
    metric._session = _Session()
    with pytest.raises(SilentAudioError, match="digital silence"):
        metric(np.zeros(16000, dtype=np.float32), 16000)
    assert metric._session.feeds == []


def test_reference_mode_accepts_digital_silence_as_upstream_does() -> None:
    metric = SCOREQRef()
    metric._session = _Session([[1.0, 0.0]], [[1.0, 0.0]])
    assert metric(np.zeros(16000), 16000, ref=np.zeros(16000)) == 0.0


@pytest.mark.parametrize("cls", ALL)
def test_empty_audio_is_rejected(cls) -> None:
    metric = cls()
    metric._session = _Session()
    with pytest.raises(ValueError, match="empty audio"):
        metric(np.array([], dtype=np.float32), 16000, ref=TONE)


def test_non_finite_output_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        SCOREQ()._postprocess([np.array([[np.nan]])])
    with pytest.raises(ValueError, match="non-finite"):
        SCOREQRef()._postprocess([np.array([[np.nan]]), np.array([[0.0]])])


@pytest.mark.models
@pytest.mark.parametrize("cls", ALL, ids=lambda c: c.name)
def test_parity_with_the_upstream_package(cls, tmp_path) -> None:
    """``scoreq_fixture.json`` holds the scores of ``scoreq`` 1.0.1, made by
    ``fixtures/generate_scoreq_fixture.py``."""
    cases = json.loads(FIXTURE.read_text())[cls.name]
    silent = tmp_path / "silence.wav"
    with wave.open(str(silent), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(bytes(32000))

    def path(name):
        return str(silent) if name == "silence" else str(ROOT / name)

    with cls() as metric:
        for case in cases:
            ref = path(case["ref"]) if "ref" in case else None
            got = metric(path(case["deg"]), 16000, ref=ref)
            assert got == pytest.approx(case["score"], abs=1e-5), case


RATES = [8000, 10000, 22050, 44100, 48000]
#: clips at other rates and the 16 kHz audio that ``scoreq`` makes from them
RESAMPLES = ROOT / "test" / "fixtures" / "scoreq_resample_reference.npz"


def _write_wav(path: Path, samples: np.ndarray, rate: int) -> str:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return str(path)


@pytest.mark.parametrize("rate", RATES)
def test_arrays_and_files_are_resampled_as_upstream_does(rate, tmp_path) -> None:
    data = np.load(RESAMPLES)
    a, b = data[f"a_{rate}"], data[f"b_{rate}"]
    want = [data[f"a16_{rate}"], data[f"b16_{rate}"]]
    for deg, ref in ((a, b), (_write_wav(tmp_path / "a.wav", a, rate), _write_wav(tmp_path / "b.wav", b, rate))):
        metric = SCOREQRef()
        metric._session = _Session([[1.0]], [[1.0]])
        metric(deg, rate, ref=ref)
        for fed, expected in zip(metric._session.feeds, want):
            np.testing.assert_allclose(fed[0, : expected.size], expected, rtol=0, atol=1e-6)
            assert not fed[0, expected.size :].any()


@pytest.mark.models
@pytest.mark.parametrize("cls", ALL, ids=lambda c: c.name)
def test_parity_at_other_rates(cls) -> None:
    want = json.loads(FIXTURE.read_text())["other_rates"][cls.name]
    data = np.load(RESAMPLES)
    with cls() as metric:
        for rate in RATES:
            ref = data[f"b_{rate}"] if metric.intrusive else None
            got = metric(data[f"a_{rate}"], rate, ref=ref)
            assert got == pytest.approx(want[str(rate)], abs=1e-5), rate
