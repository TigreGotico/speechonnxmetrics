"""DNSMOS Pro against the publisher's code.

``fixtures/generate_dnsmos_pro_fixture.py`` writes the reference data with the publisher's
``utils.stft`` and TorchScript files.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp.audio import load_audio
from speechonnxmetrics.mos.dnsmos_pro import VERSIONS, DNSMOSPro

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "dnsmos_pro_fixture.json").read_text())
SR = 16000


class _Session:
    def run(self, _names, feed):
        self.spec = feed["spec"]
        return [np.array([[3.5, 0.25]], dtype=np.float32)]


def _speech() -> np.ndarray:
    return load_audio(FIXTURES / "audio" / "demo" / "source.wav", sample_rate=None)[0]


def _stubbed(**kwargs) -> DNSMOSPro:
    metric = DNSMOSPro(**kwargs)
    metric._session = _Session()
    return metric


def test_the_front_end_is_the_publisher_stft() -> None:
    metric = _stubbed()
    assert metric(_speech()[SR : SR + 481], SR) == {"mos": 3.5, "var": 0.25}
    np.testing.assert_allclose(metric._session.spec[0, 0], np.array(REFERENCE["spectrogram"]), rtol=0, atol=1e-4)


@pytest.mark.parametrize("samples", [320, 8000, 480000])
def test_crop_10s_gives_the_model_10_seconds(samples) -> None:
    metric = _stubbed(crop_10s=True)
    metric(np.resize(_speech()[SR:], samples), SR)
    assert metric._session.spec.shape == (1, 1, 1001, 161)


def test_the_default_gives_the_model_the_whole_clip() -> None:
    metric = _stubbed()
    metric(np.resize(_speech(), 480000), SR)
    assert metric._session.spec.shape == (1, 1, 3001, 161)


def test_a_clip_below_two_hops_is_rejected() -> None:
    with pytest.raises(ValueError, match="too short"):
        _stubbed()(_speech()[SR : SR + 319], SR)


def test_an_unknown_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="version must be one of"):
        DNSMOSPro(version="voicemos")


def test_each_version_has_its_own_file() -> None:
    assert [DNSMOSPro(version=v).model.hf_file for v in VERSIONS] == [
        "dnsmos_pro_nisqa.onnx", "dnsmos_pro_bvcc.onnx", "dnsmos_pro_vcc2018.onnx",
    ]


@pytest.mark.models
@pytest.mark.parametrize("crop_10s", [False, True], ids=["whole", "crop_10s"])
@pytest.mark.parametrize("version", VERSIONS)
def test_parity_with_the_publisher(version, crop_10s) -> None:
    want = REFERENCE["scores"][version]["crop_10s" if crop_10s else "whole"]
    with DNSMOSPro(version=version, crop_10s=crop_10s) as metric:
        for clip, (mos, var) in zip(REFERENCE["clips"], want):
            x = load_audio(FIXTURES / "audio" / clip["file"], sample_rate=None)[0]
            if clip["samples"]:
                x = np.resize(x[SR:], clip["samples"])
            assert metric(x, SR) == pytest.approx({"mos": mos, "var": var}, abs=1e-4), clip


@pytest.mark.models
@pytest.mark.parametrize("version", VERSIONS)
def test_other_rates_stay_within_the_measured_difference(version) -> None:
    gaps = REFERENCE["preset_max_difference"]["kaiser_best_022_resample"]
    clips = np.load(FIXTURES / "dnsmos_pro_rates.npz")
    with DNSMOSPro(version=version) as metric:
        for key, (mos, var) in REFERENCE["rate_scores"][version].items():
            _, label, rate = key.split("|")
            got = metric(clips[key], int(rate))
            mos_gap, var_gap = gaps[f"{label}|{rate}"]
            assert got["mos"] == pytest.approx(mos, abs=mos_gap + 1e-4), key
            assert got["var"] == pytest.approx(var, abs=var_gap + 1e-4), key
