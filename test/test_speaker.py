import builtins
import subprocess
import sys

import numpy as np
import pytest

import speechonnxmetrics
from speechonnxmetrics.speaker import (
    SpeakerSimilarity,
    eer,
    equal_error_threshold,
    min_dcf,
)

# --- module surface: dir() lists the lazy names ---------------------------------------------


def test_dir_lists_the_lazy_speaker_names():
    import speechonnxmetrics.speaker as speaker

    names = dir(speaker)
    assert "SpeakerSimilarity" in names
    assert "speaker_similarity" in names


def test_help_and_completion_work_without_the_speaker_extra():
    code = """
from importlib.machinery import PathFinder

find_spec = PathFinder.find_spec
PathFinder.find_spec = lambda name, *args: None if name == "speakeronnx" else find_spec(name, *args)

import pydoc
import rlcompleter
import speechonnxmetrics.speaker as speaker

assert "min_dcf" in pydoc.render_doc(speaker)
assert rlcompleter.Completer({"speaker": speaker}).complete("speaker.", 0)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# --- EER / min_dcf on hand-computed score sets ----------------------------------------------


def test_eer_zero_on_perfectly_separable_scores():
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    labels = np.array([1, 1, 1, 0, 0, 0])
    assert eer(scores, labels) == pytest.approx(0.0)


def test_eer_half_on_fully_overlapping_distributions():
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([1, 1, 0, 0])
    assert eer(scores, labels) == pytest.approx(0.5)


def test_equal_error_threshold_lies_at_separation_point():
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    labels = np.array([1, 1, 1, 0, 0, 0])
    threshold = equal_error_threshold(scores, labels)
    assert 0.3 <= threshold <= 0.7


def test_min_dcf_perfectly_separable_is_near_zero():
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    labels = np.array([1, 1, 1, 0, 0, 0])
    assert min_dcf(scores, labels, p_target=0.01) == pytest.approx(0.0, abs=1e-9)


def test_min_dcf_requires_p_target_in_open_unit_interval():
    scores = np.array([0.9, 0.1])
    labels = np.array([1, 0])
    with pytest.raises(ValueError):
        min_dcf(scores, labels, p_target=0.0)
    with pytest.raises(ValueError):
        min_dcf(scores, labels, p_target=1.0)


# --- symmetry / monotonicity properties -----------------------------------------------------


def test_eer_symmetry_under_score_and_label_negation():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=40)
    labels = rng.integers(0, 2, size=40)
    if labels.sum() in (0, 40):
        labels[0] = 1 - labels[0]
    direct = eer(scores, labels)
    flipped = eer(-scores, 1 - labels)
    assert direct == pytest.approx(flipped)


def test_eer_monotonicity_as_separation_increases():
    rng = np.random.default_rng(1)
    labels = np.array([1] * 25 + [0] * 25)

    def scores_with_gap(gap):
        genuine = rng.normal(loc=gap / 2, scale=1.0, size=25)
        impostor = rng.normal(loc=-gap / 2, scale=1.0, size=25)
        return np.concatenate([genuine, impostor])

    small_gap_eer = eer(scores_with_gap(0.5), labels)
    large_gap_eer = eer(scores_with_gap(6.0), labels)
    assert large_gap_eer <= small_gap_eer


# --- adversarial cases -----------------------------------------------------------------------


def test_eer_rejects_all_same_label():
    scores = np.array([0.1, 0.2, 0.3])
    labels = np.array([1, 1, 1])
    with pytest.raises(ValueError, match="genuine.*impostor|impostor.*genuine"):
        eer(scores, labels)


def test_eer_rejects_empty_arrays():
    with pytest.raises(ValueError, match="empty"):
        eer(np.array([]), np.array([]))


def test_eer_rejects_single_sample():
    with pytest.raises(ValueError, match="more than one"):
        eer(np.array([0.5]), np.array([1]))


def test_eer_rejects_nan_scores():
    with pytest.raises(ValueError, match="NaN|inf"):
        eer(np.array([0.1, np.nan, 0.3]), np.array([1, 0, 1]))


def test_eer_rejects_inf_scores():
    with pytest.raises(ValueError, match="NaN|inf"):
        eer(np.array([0.1, np.inf, 0.3]), np.array([1, 0, 1]))


def test_eer_rejects_non_binary_labels():
    with pytest.raises(ValueError, match="binary"):
        eer(np.array([0.1, 0.5, 0.9]), np.array([0, 1, 2]))


def test_eer_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="shapes|length"):
        eer(np.array([0.1, 0.2, 0.3]), np.array([1, 0]))


def test_min_dcf_rejects_same_adversarial_inputs_as_eer():
    with pytest.raises(ValueError):
        min_dcf(np.array([0.1, 0.2]), np.array([1, 1]))


def test_equal_error_threshold_rejects_same_adversarial_inputs_as_eer():
    with pytest.raises(ValueError):
        equal_error_threshold(np.array([]), np.array([]))


# --- optional speakeronnx dependency: clear ImportError when missing -----------------------


def test_missing_speakeronnx_raises_actionable_import_error(monkeypatch):
    for mod in list(sys.modules):
        if mod == "speakeronnx" or mod.startswith("speakeronnx."):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    # A new import also rebinds the package attribute, which delitem does not restore.
    monkeypatch.setattr(speechonnxmetrics, "speaker", speechonnxmetrics.speaker)
    for mod in list(sys.modules):
        if mod == "speechonnxmetrics.speaker" or mod.startswith("speechonnxmetrics.speaker."):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "speakeronnx" or name.startswith("speakeronnx."):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match=r"pip install speechonnxmetrics\[speaker\]"):
        from speechonnxmetrics.speaker import SpeakerSimilarity  # noqa: F401


def test_import_error_test_restores_the_speaker_module():
    before = speechonnxmetrics.speaker
    with pytest.MonkeyPatch.context() as monkeypatch:
        test_missing_speakeronnx_raises_actionable_import_error(monkeypatch)
    after = speechonnxmetrics.speaker
    speechonnxmetrics.speaker = before
    assert after is sys.modules["speechonnxmetrics.speaker"]


def test_verification_metrics_import_without_speakeronnx():
    probe = (
        "import sys; sys.modules['speakeronnx'] = None; "
        "from speechonnxmetrics.speaker import eer, min_dcf, equal_error_threshold; "
        "print(eer([0.9, 0.8, 0.7, 0.3, 0.2, 0.1], [1, 1, 1, 0, 0, 0]), "
        "eer([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]))"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert [float(v) for v in out.stdout.split()] == [0.0, 0.5]


# --- construction is lazy: no network/disk touched until first use -------------------------


def test_speaker_similarity_construction_does_not_load_embedder():
    scorer = SpeakerSimilarity()
    assert "embedder" not in scorer.__dict__


# --- resampling --------------------------------------------------------------------------------


class _BandEmbedder:
    """Stand-in embedder: normalised energy of 8 equal bands of the magnitude spectrum."""

    sample_rate = 16000

    def __init__(self, model=None):
        pass

    def embed(self, audio, sample_rate=None):
        assert audio.dtype == np.float32 and np.abs(audio).max() <= 1.0
        spec = np.abs(np.fft.rfft(audio))
        bands = np.array([b.sum() for b in np.array_split(spec, 8)])
        return bands / np.linalg.norm(bands)


def _tones(sr, dtype=np.float32):
    t = np.arange(sr) / sr
    x = sum(np.sin(2 * np.pi * f * t) for f in (300, 1200, 2500, 5000)) / 8
    return (x * 32767).astype(np.int16) if dtype == np.int16 else x.astype(np.float32)


def _similarity(monkeypatch, clip, sr, ref=None, ref_sr=None):
    import warnings

    from speechonnxmetrics.speaker import similarity as sim

    monkeypatch.setattr(sim, "SpeakerEmbedder", _BandEmbedder)
    ref = _tones(16000) if ref is None else ref
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return sim.speaker_similarity(clip, sr, ref=ref, ref_sr=ref_sr or 16000)


def test_similarity_is_rate_independent(monkeypatch):
    at_16k = _similarity(monkeypatch, _tones(16000), 16000)
    at_48k = _similarity(monkeypatch, _tones(48000), 48000)
    assert at_16k == pytest.approx(1.0, abs=1e-3)
    assert abs(at_48k - at_16k) <= 0.02


def test_similarity_int16_input(monkeypatch):
    as_float = _similarity(monkeypatch, _tones(48000), 48000)
    as_int = _similarity(monkeypatch, _tones(48000, np.int16), 48000)
    assert abs(as_int - as_float) <= 0.01
