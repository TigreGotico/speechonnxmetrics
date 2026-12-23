"""score()/score_batch(): flattening, batch session reuse, and failure isolation."""
from __future__ import annotations

import os
import sys
import wave

import numpy as np
import pytest

import speechonnxmetrics.registry as registry
from speechonnxmetrics import SilentAudioError, score, score_batch
from speechonnxmetrics._dsp.audio import AudioLoadError
from speechonnxmetrics.base import ModelEntry, OnnxMetric

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "audio")
SOURCE_WAV = os.path.join(FIXTURES, "source.wav")


class _FakeSession:
    def __init__(self, outputs):
        self._outputs = outputs

    def run(self, output_names, feed):
        return self._outputs


class _CountingMetric(OnnxMetric):
    """Fake ONNX metric that never touches onnxruntime, counting session creations."""

    name = "fake_counting"
    intrusive = False

    def __init__(self, outputs=(np.array([0.42], dtype=np.float32),), fail_on: set[int] | None = None):
        super().__init__(model=ModelEntry(alias="fake", hf_repo="r", hf_file="f", sample_rate=None))
        self.creations = 0
        self._outputs = outputs
        self._fail_on = fail_on or set()
        self._calls = 0

    def _create_session(self):
        self.creations += 1
        return _FakeSession(self._outputs)

    def _frontend(self, audio, sr):
        return {}

    def _postprocess(self, outputs):
        self._calls += 1
        if self._calls in self._fail_on:
            raise RuntimeError(f"boom on call {self._calls}")
        return float(outputs[0][0])


class _DictMetric(_CountingMetric):
    name = "fake_dict"

    def _postprocess(self, outputs):
        return {"sig": 1.0, "bak": 2.0, "ovrl": 3.0}


@pytest.fixture
def register_fake():
    registered = []

    def _register(entry: registry.RegistryEntry):
        registry.register(entry)
        registered.append(entry.name)
        return entry

    yield _register
    for name in registered:
        registry._REGISTRY.pop(name.lower(), None)


def test_score_flattens_dict_returning_metric(register_fake):
    metric = _DictMetric()
    register_fake(registry.RegistryEntry(name="fake_dict", kind="audio", intrusive=False, requires_download=True, fn=metric))
    result = score(SOURCE_WAV, ["fake_dict"])
    assert result == {"fake_dict.sig": 1.0, "fake_dict.bak": 2.0, "fake_dict.ovrl": 3.0}


def test_score_batch_creates_session_exactly_once(register_fake):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    score_batch([SOURCE_WAV, SOURCE_WAV, SOURCE_WAV], ["fake_counting"])
    assert metric.creations == 1


def test_score_batch_isolates_per_item_failure(register_fake):
    metric = _CountingMetric(fail_on={2})
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    results = score_batch([SOURCE_WAV, SOURCE_WAV, SOURCE_WAV], ["fake_counting"])
    assert results[0]["fake_counting"] == pytest.approx(0.42)
    assert results[1]["fake_counting"] is None
    assert "fake_counting" in results[1]["_errors"]
    assert results[2]["fake_counting"] == pytest.approx(0.42)


def test_score_batch_none_audio_isolated_not_batch_aborting(register_fake):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    results = score_batch([None, SOURCE_WAV], ["fake_counting"])
    assert results[0]["fake_counting"] is None
    assert "fake_counting" in results[0]["_errors"]
    assert results[1]["fake_counting"] == pytest.approx(0.42)


def _write_pcm16(path, samples: np.ndarray, sr: int = 16000) -> str:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.astype(np.int16).tobytes())
    return str(path)


@pytest.fixture(params=["soundfile", "stdlib-wave"])
def decoder(request, monkeypatch):
    """Run a test once through soundfile and once through the stdlib WAV fallback."""
    if request.param == "soundfile":
        import soundfile  # noqa: F401 - the audio extra is part of the test install
    else:
        monkeypatch.setitem(sys.modules, "soundfile", None)
    return request.param


def test_score_batch_reports_an_undecodable_file_and_finishes_the_batch(register_fake, decoder, tmp_path):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"root:x:0:0:root:/root:/bin/bash\n" * 64)
    results = score_batch([SOURCE_WAV, str(corrupt), SOURCE_WAV], ["fake_counting"])
    assert [row["fake_counting"] for row in results] == [pytest.approx(0.42), None, pytest.approx(0.42)]
    assert "cannot decode audio" in results[1]["_errors"]["fake_counting"]
    assert "_errors" not in results[0] and "_errors" not in results[2]


def test_score_batch_reports_a_silent_clip_as_invalid(register_fake, tmp_path):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    silent = _write_pcm16(tmp_path / "silent.wav", np.zeros(2 * 16000))
    results = score_batch([SOURCE_WAV, silent], ["fake_counting"])
    assert results[0]["fake_counting"] == pytest.approx(0.42)
    assert results[1]["fake_counting"] is None
    assert "digital silence" in results[1]["_errors"]["fake_counting"]


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="score() returns None and _errors")
@pytest.mark.parametrize("case, error", [
    ("undecodable", AudioLoadError),
    ("silent", SilentAudioError),
    ("metric_fails", RuntimeError),
])
def test_score_raises_what_score_batch_records(register_fake, tmp_path, case, error):
    # the first clip that reaches the metric succeeds, and the second one fails
    metric = _CountingMetric(fail_on={2} if case == "metric_fails" else None)
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    bad = SOURCE_WAV
    if case == "undecodable":
        bad = tmp_path / "corrupt.wav"
        bad.write_bytes(b"not audio" * 64)
        bad = str(bad)
    elif case == "silent":
        bad = _write_pcm16(tmp_path / "silent.wav", np.zeros(2 * 16000))
    rows = score_batch([SOURCE_WAV, bad, SOURCE_WAV], ["fake_counting"])
    assert [row["fake_counting"] for row in rows] == [pytest.approx(0.42), None, pytest.approx(0.42)]
    assert list(rows[1]["_errors"]) == ["fake_counting"]

    metric._calls = 1
    with pytest.raises(error):
        score(bad, ["fake_counting"])


def test_a_clip_at_one_16_bit_step_is_scored(register_fake, tmp_path):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    quiet = np.zeros(2 * 16000)
    quiet[::2] = 1  # one step of 16-bit PCM, the quietest sound such a file holds
    row = score(_write_pcm16(tmp_path / "quiet.wav", quiet), ["fake_counting"])
    assert row == {"fake_counting": pytest.approx(0.42)}


def test_a_silent_clip_raises_a_named_error_on_direct_call():
    with pytest.raises(SilentAudioError):
        _CountingMetric()(np.zeros(16000, dtype=np.float32), 16000)


def test_intrusive_metric_without_ref_raises_named_error():
    with pytest.raises(ValueError, match="stoi.*requires refs"):
        score_batch([SOURCE_WAV], ["stoi"])


def test_unknown_metric_lists_available():
    with pytest.raises(KeyError, match="unknown metric"):
        score_batch([SOURCE_WAV], ["not-a-metric"])


def test_empty_metric_list_raises():
    with pytest.raises(ValueError, match="metrics must not be empty"):
        score_batch([SOURCE_WAV], [])


def test_duplicate_metric_names_raise():
    with pytest.raises(ValueError, match="duplicate metric name"):
        score_batch([SOURCE_WAV], ["stoi", "stoi"], refs=[SOURCE_WAV])


def test_duplicate_metric_names_case_insensitive_raise():
    with pytest.raises(ValueError, match="duplicate metric name"):
        score_batch([SOURCE_WAV], ["stoi", "STOI"], refs=[SOURCE_WAV])


def test_mismatched_audios_and_refs_length_raises():
    with pytest.raises(ValueError, match="refs .* audios"):
        score_batch([SOURCE_WAV, SOURCE_WAV], ["stoi"], refs=[SOURCE_WAV])


def test_score_batch_with_real_intrusive_metric():
    results = score_batch([SOURCE_WAV], ["stoi"], refs=[SOURCE_WAV])
    assert results[0]["stoi"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------- #
# providers= threading and per-providers session caching
# ---------------------------------------------------------------------- #
import speechonnxmetrics.api as api  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_providers_cache():
    yield
    api._providers_cache.clear()


def test_score_batch_providers_binds_onnx_metric_to_a_clone(register_fake):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    score_batch([SOURCE_WAV], ["fake_counting"], providers=["CPUExecutionProvider"])
    assert metric.creations == 0  # the original singleton was never touched
    cached = api._providers_cache[("fake_counting", ("CPUExecutionProvider",))]
    assert cached is not metric
    assert cached.creations == 1


def test_score_batch_providers_none_uses_original_instance(register_fake):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    score_batch([SOURCE_WAV], ["fake_counting"])
    assert metric.creations == 1
    assert api._providers_cache == {}


def test_score_batch_providers_cache_reused_across_calls(register_fake):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    score_batch([SOURCE_WAV], ["fake_counting"], providers=["CPUExecutionProvider"])
    score_batch([SOURCE_WAV], ["fake_counting"], providers=["CPUExecutionProvider"])
    cached = api._providers_cache[("fake_counting", ("CPUExecutionProvider",))]
    assert cached.creations == 1  # reused, not rebuilt on the second call


def test_score_batch_different_providers_get_different_cache_entries(register_fake):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    score_batch([SOURCE_WAV], ["fake_counting"], providers=["CPUExecutionProvider"])
    score_batch([SOURCE_WAV], ["fake_counting"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert len(api._providers_cache) == 2


def test_score_providers_arg_threads_through_to_score_batch(register_fake):
    metric = _CountingMetric()
    register_fake(registry.RegistryEntry(name="fake_counting", kind="audio", intrusive=False, requires_download=True, fn=metric))
    score(SOURCE_WAV, ["fake_counting"], providers=["CPUExecutionProvider"])
    assert ("fake_counting", ("CPUExecutionProvider",)) in api._providers_cache
    assert metric.creations == 0


def test_score_batch_providers_ignored_for_non_onnx_metric():
    results = score_batch([SOURCE_WAV], ["stoi"], refs=[SOURCE_WAV], providers=["CUDAExecutionProvider"])
    assert results[0]["stoi"] == pytest.approx(1.0, abs=1e-6)
    assert api._providers_cache == {}


def test_arrays_with_different_rates_score_as_their_files_do(tmp_path):
    """A 24 kHz clip against a 16 kHz reference: the arrays give the score of the files."""
    rng = np.random.default_rng(0)
    ref = np.convolve(rng.normal(size=32000), np.ones(8) / 8, mode="same")
    ref = (ref / np.abs(ref).max() * 20000).astype(np.int16)
    deg = np.interp(np.arange(48000) / 24000, np.arange(32000) / 16000, ref).astype(np.int16)
    ref_path = _write_pcm16(tmp_path / "ref.wav", ref, 16000)
    deg_path = _write_pcm16(tmp_path / "deg.wav", deg, 24000)

    expected = score(deg_path, ["mcd", "stoi"], ref=ref_path)
    assert score(deg, ["mcd", "stoi"], ref=ref, sr=24000, ref_sr=16000) == expected
    assert score_batch([deg], ["mcd", "stoi"], refs=[ref], sr=24000, ref_sr=16000) == [expected]


def test_the_reference_rate_defaults_to_sr():
    x = np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32)
    noisy = x + 0.1 * np.cos(np.arange(16000)).astype(np.float32)
    assert score(noisy, ["si_sdr"], ref=x, sr=16000) == score(noisy, ["si_sdr"], ref=x, sr=16000, ref_sr=16000)
