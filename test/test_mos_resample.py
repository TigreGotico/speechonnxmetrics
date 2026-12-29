"""DNSMOS and SIGMOS resample, and P.808 makes its features, as their upstream code does.

``fixtures/generate_mos_resample_fixture.py`` writes the reference data with librosa 0.8.1
and resampy 0.4.3, and with resampy 0.2.2 for that argument, and
``fixtures/generate_mos_speechmos_fixture.py`` the values of ``speechmos``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import score
from speechonnxmetrics._dsp.mel import mel_filterbank
from speechonnxmetrics.mos import DNSMOS, DNSMOSP808, SIGMOS
from speechonnxmetrics.mos.dnsmos import _p808_melspec

FIXTURES = Path(__file__).parent / "fixtures"
RESAMPLES = FIXTURES / "mos_resample_reference.npz"


@pytest.mark.parametrize("rate", [8000, 22050, 48000])
@pytest.mark.parametrize("cls", [DNSMOS, DNSMOSP808], ids=lambda c: c.name)
def test_dnsmos_gets_the_upstream_audio(cls, rate) -> None:
    data = np.load(RESAMPLES)
    audio, sr = cls()._load(data[f"clip_{rate}"], rate)
    assert sr == 16000
    np.testing.assert_allclose(audio, data[f"kaiser_best16_{rate}"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("rate", [8000, 16000, 22050])
def test_sigmos_gets_the_upstream_audio(rate) -> None:
    data = np.load(RESAMPLES)
    audio, sr = SIGMOS()._load(data[f"clip_{rate}"], rate)
    assert sr == 48000
    np.testing.assert_allclose(audio, data[f"fft48_{rate}"], rtol=0, atol=1e-6)


def test_p808_features_are_upstreams() -> None:
    data = np.load(RESAMPLES)
    audio = data["clip_16000"].astype(np.float32) / 32768.0
    np.testing.assert_allclose(_p808_melspec(audio), data["p808_features16"], rtol=0, atol=1e-5)


def test_speechmos_features_are_speechmos() -> None:
    data = np.load(RESAMPLES)
    audio = data["clip_16000"].astype(np.float32) / 32768.0
    np.testing.assert_allclose(
        _p808_melspec(audio, speechmos=True), data["p808_features16_speechmos"], rtol=0, atol=1e-5
    )


def test_the_default_frequency_grid_is_k_sr_over_n() -> None:
    expected = np.load(RESAMPLES)["mel321_grid_k_sr_over_n"]
    np.testing.assert_allclose(mel_filterbank(16000, 321, 120), expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("n_fft", [320, 512, 1024, 4096])
def test_the_frequency_grids_agree_for_an_even_fft_length(n_fft) -> None:
    np.testing.assert_array_equal(
        mel_filterbank(48000, n_fft, 48, freq_grid_to_nyquist=True),
        mel_filterbank(48000, n_fft, 48),
    )


@pytest.mark.models
def test_sigmos_scores_a_48_khz_clip_as_upstream() -> None:
    data = np.load(RESAMPLES)
    score = SIGMOS()(data["clip_48000"].astype(np.float32) / 32768.0, 48000)
    np.testing.assert_allclose(list(score.values()), data["sigmos48"], rtol=0, atol=5e-5)


@pytest.mark.parametrize("rate", [8000, 22050, 48000])
def test_the_resampy_022_argument_gets_its_upstream_audio(rate) -> None:
    data = np.load(RESAMPLES)
    audio, sr = DNSMOS(resampy="0.2.2")._load(data[f"clip_{rate}"], rate)
    assert sr == 16000
    # resampy 0.2.2 adds up its output times in floating point
    np.testing.assert_allclose(audio, data[f"kaiser022_16_{rate}"], rtol=0, atol=5e-5)


@pytest.mark.models
def test_the_resampy_022_argument_scores_as_upstream_with_that_release() -> None:
    fixture = json.loads((FIXTURES / "mos_fixture.json").read_text())
    clips = {k: v["dnsmos_resampy022"] for k, v in fixture.items() if "dnsmos_resampy022" in v}
    assert len(clips) == 3
    for key, want in clips.items():
        path = str(FIXTURES.parent.parent / key)
        assert DNSMOSP808(resampy="0.2.2")(path, None) == pytest.approx(want["p808"], abs=1e-5)
        assert DNSMOS(resampy="0.2.2")(path, None) == pytest.approx(want["default"], abs=1e-5)
        got = DNSMOS(personalized=True, resampy="0.2.2")(path, None)
        assert got == pytest.approx(want["personalized"], abs=5e-4)  # as TOL in test_mos.py


@pytest.mark.parametrize("cls", [DNSMOS, DNSMOSP808], ids=lambda c: c.name)
def test_an_unknown_resampy_release_is_refused(cls) -> None:
    with pytest.raises(ValueError, match="resampy must be one of"):
        cls(resampy="0.3.0")


@pytest.mark.models
@pytest.mark.parametrize("name", ["dnsmos_two_model", "dnsmos_p808_speechmos"])
def test_each_version_scores_as_its_upstream(name) -> None:
    fixture = json.loads((FIXTURES / "mos_fixture.json").read_text())
    clips = {k: v[name] for k, v in fixture.items() if name in v}
    assert len(clips) == 3
    for key, want in clips.items():
        path = str(FIXTURES / "audio" / key)
        assert score(path, [name]) == pytest.approx(
            {f"{name}.{k}": v for k, v in want.items()} if isinstance(want, dict) else {name: want}, abs=1e-5
        )


def test_personalized_true_is_the_personalized_version() -> None:
    for metric in (DNSMOS(personalized=True), DNSMOS(True), DNSMOS(version="personalized")):
        assert metric.name == "dnsmos_personalized"
        assert metric.model.hf_file == "personalized/pdnsmos_sig_bak_ovr.onnx"


def test_the_speechmos_version_refuses_another_rate() -> None:
    with pytest.raises(ValueError, match="takes 16000 Hz audio, not 8000 Hz"):
        DNSMOSP808(version="speechmos")(np.full(16000, 0.1, dtype=np.float32), 8000)


def test_the_two_model_version_refuses_a_clip_under_2_s() -> None:
    with pytest.raises(ValueError, match="at least 2 s"):
        DNSMOS(version="two_model")(np.full(31999, 0.1, dtype=np.float32), 16000)


@pytest.mark.parametrize("kwargs", [{"version": "v0"}, {"version": "two_model", "personalized": True}])
def test_an_unknown_version_is_refused(kwargs) -> None:
    with pytest.raises(ValueError, match="version"):
        DNSMOS(**kwargs)
