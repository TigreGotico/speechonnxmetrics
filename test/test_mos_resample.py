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

from speechonnxmetrics import registry, score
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
@pytest.mark.parametrize("name, count, tolerance", [
    ("dnsmos_personalized", 6, 5e-4),  # as TOL in test_mos.py
    ("dnsmos_two_model", 3, 1e-5),
    ("dnsmos_p808", 6, 1e-5),
    ("dnsmos_p808_speechmos", 3, 1e-5),
])
def test_each_version_scores_as_its_upstream(name, count, tolerance) -> None:
    fixture = json.loads((FIXTURES / "mos_fixture.json").read_text())
    clips = {k: v[name] for k, v in fixture.items() if name in v}
    assert len(clips) == count
    for key, want in clips.items():
        path = FIXTURES / "audio" / key if key.startswith("demo/") else FIXTURES.parent.parent / key
        assert score(str(path), [name]) == pytest.approx(
            {f"{name}.{k}": v for k, v in want.items()} if isinstance(want, dict) else {name: want}, abs=tolerance
        )


class _FixedOutput:
    """An ``InferenceSession`` whose model gives ``row`` for each window."""

    def __init__(self, *row: float) -> None:
        self.row = np.array([row])

    def run(self, _outputs, _feed):
        return [self.row]


#: the raw model outputs sig 3.25, bak 2.5 and ovrl 3.75 through ``get_polyfit_val`` of
#: ``dnsmos_local.py`` (DNS-Challenge 6412bc5), and through the coefficients of 79c4190
_FITTED = {
    "dnsmos": (_FixedOutput(3.25, 2.5, 3.75), (3.0860098837499996, 2.80391189, 3.277509353125)),
    "dnsmos_personalized": (_FixedOutput(3.25, 2.5, 3.75), (3.5834449887499997, 2.54738053875, 4.105479534531251)),
    "dnsmos_two_model": ((_FixedOutput(3.25), _FixedOutput(0.0, 2.5, 3.75)), (3.907561898567537, 1.9409925070424645, 4.439985731637857)),
}


@pytest.mark.parametrize("name", _FITTED)
def test_the_registered_name_maps_the_model_output_as_its_upstream(name, monkeypatch) -> None:
    session, want = _FITTED[name]
    monkeypatch.setattr(registry.get(name).fn, "_session", session)
    got = score(np.full(16000 * 10, 0.1, dtype=np.float32), [name], sr=16000)
    assert got == pytest.approx(dict(zip((f"{name}.sig", f"{name}.bak", f"{name}.ovrl"), want)), abs=1e-9)


def test_personalized_true_is_the_personalized_version() -> None:
    for metric in (DNSMOS(personalized=True), DNSMOS(True), DNSMOS(version="personalized")):
        assert metric.name == "dnsmos_personalized"
        assert metric.model.hf_file == "personalized/pdnsmos_sig_bak_ovr.onnx"


def test_the_speechmos_version_refuses_another_rate() -> None:
    with pytest.raises(ValueError, match="takes 16000 Hz audio, not 8000 Hz"):
        DNSMOSP808(version="speechmos")(np.full(16000, 0.1, dtype=np.float32), 8000)


def test_the_speechmos_version_has_its_name_and_takes_no_resampy_release() -> None:
    assert DNSMOSP808(version="speechmos").name == "dnsmos_p808_speechmos"
    with pytest.raises(ValueError, match="does not resample with resampy"):
        DNSMOSP808(version="speechmos", resampy="0.2.2")


def test_the_two_model_version_refuses_a_clip_under_2_s() -> None:
    metric = DNSMOS(version="two_model")
    metric._session = _FITTED["dnsmos_two_model"][0]
    with pytest.raises(ValueError, match="at least 2 s"):
        metric(np.full(31999, 0.1, dtype=np.float32), 16000)
    assert set(metric(np.full(32000, 0.1, dtype=np.float32), 16000)) == {"sig", "bak", "ovrl"}


def test_the_two_model_version_names_both_model_files() -> None:
    info = DNSMOS(version="two_model").model_info
    assert (info["filename"], info["filename_bak_ovr"]) == ("sig.onnx", "bak_ovr.onnx")


_CONSTANT_10_S = np.full(16000 * 10, 0.1, dtype=np.float32)


# raw outputs whose fitted scores are all negative
@pytest.mark.parametrize("version, session, want", [
    ("default", _FixedOutput(-1.0, -1.0, -1.0), (-1.29956841, -2.13686948, -1.13710216)),
    ("personalized", _FixedOutput(-1.0, 10.0, -1.0), (-1.4015505, -6.16429068, -1.28251391)),
    ("two_model", (_FixedOutput(-4.0), _FixedOutput(0.0, 0.0, -4.0)), (-0.46035255, -3.73346001, -0.53549489)),
])
def test_the_p835_scores_have_no_lower_clamp(version, session, want) -> None:
    metric = DNSMOS(version=version)
    metric._session = session
    scores = metric(_CONSTANT_10_S, 16000)
    assert scores == pytest.approx(dict(zip(("sig", "bak", "ovrl"), want)), abs=1e-7)


# the polynomials of the default version have a maximum below 5
@pytest.mark.parametrize("version, session", [
    ("personalized", _FixedOutput(5.5, 5.5, 5.5)),
    ("two_model", (_FixedOutput(6.0), _FixedOutput(0.0, 6.0, 6.0))),
])
def test_the_p835_scores_are_not_clamped_at_5(version, session) -> None:
    metric = DNSMOS(version=version)
    metric._session = session
    scores = metric(_CONSTANT_10_S, 16000)
    assert all(value > 5 for value in scores.values()), scores


@pytest.mark.parametrize("version", ["default", "speechmos"])
@pytest.mark.parametrize("raw", [0.5, 5.5])
def test_the_p808_score_is_not_clamped(version, raw) -> None:
    metric = DNSMOSP808(version=version)
    metric._session = _FixedOutput(raw)
    assert metric(_CONSTANT_10_S, 16000) == raw


def test_the_two_model_version_has_no_range() -> None:
    assert DNSMOS(version="two_model").range is None and registry.get("dnsmos_two_model").range is None


@pytest.mark.parametrize("kwargs", [{"version": "v0"}, {"version": "two_model", "personalized": True}])
def test_an_unknown_version_is_refused(kwargs) -> None:
    with pytest.raises(ValueError, match="version"):
        DNSMOS(**kwargs)
