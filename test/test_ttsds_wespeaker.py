"""The clip loader and the WeSpeaker feature of TTSDS2 against upstream.

``fixtures/generate_ttsds_wespeaker_fixture.py`` made the expected values.
"""
import io
import tarfile
import wave
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import ttsds_features

FIXTURE = np.load(Path(__file__).parent / "fixtures" / "ttsds_wespeaker.npz")
CLIPS = ["short", "half", "one", "tiny", "odd", "long"]


def load(name):
    return ttsds_features.load_clip(FIXTURE[f"{name}/file"], int(FIXTURE[f"{name}/rate"]))


@pytest.mark.parametrize("name", CLIPS)
def test_clip_equals_upstream(name):
    # the peak normalisation makes the difference of the resamplers larger
    np.testing.assert_allclose(load(name), FIXTURE[f"{name}/loaded"], atol=5e-5)


def test_clip_is_resampled_with_the_given_resampler():
    calls = []

    def resample(x, orig_sr, new_sr):
        calls.append((orig_sr, new_sr))
        return x

    ttsds_features.load_clip(np.ones(20000, dtype=np.float32), 48000, resample=resample)
    assert calls == [(48000, 22050)]


def test_noise_clips_are_trimmed_as_upstream_trims(tmp_path, monkeypatch):
    archive = tmp_path / "noise.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("trim", "zeros"):
            data = io.BytesIO()
            with wave.open(data, "wb") as out:
                out.setparams((1, 2, 22050, 0, "NONE", ""))
                out.writeframes(FIXTURE[f"{name}/file"].tobytes())
            member = tarfile.TarInfo(f"{name}.wav")
            member.size = len(data.getvalue())
            data.seek(0)
            tar.addfile(member, data)
    monkeypatch.setattr(ttsds_features, "download_url", lambda *a, **k: str(archive))

    trimmed, zeros = ttsds_features.load_noise_clips("noise_all_zeros")
    np.testing.assert_array_equal(trimmed, FIXTURE["trim/loaded"])
    np.testing.assert_array_equal(zeros, FIXTURE["zeros/loaded"])


@pytest.mark.parametrize("name", CLIPS)
def test_window_count_equals_upstream(name):
    windows = ttsds_features._windows(FIXTURE[f"{name}/at_16k"])
    assert len(windows) == len(FIXTURE[f"{name}/embeddings"])


def test_window_features_equal_pyannote():
    features = ttsds_features._features(FIXTURE["one/at_16k"])
    # float32 in torchaudio, float64 here before the logarithm
    np.testing.assert_allclose(features, FIXTURE["one/fbank"], atol=1e-3)


@pytest.mark.models
def test_embeddings_equal_upstream():
    embeddings = ttsds_features.WeSpeaker()(load(name) for name in CLIPS)
    expected = np.vstack([FIXTURE[f"{name}/embeddings"] for name in CLIPS])
    np.testing.assert_allclose(embeddings, expected, atol=1e-4)
