"""Registry: lookup, filtering, and the audio-vs-text metric split."""
from __future__ import annotations

import subprocess
import sys

import pytest

import speechonnxmetrics.registry as registry


def test_known_audio_metrics_registered():
    names = {e.name for e in registry.list_metrics(kind="audio")}
    assert {
        "stoi", "estoi", "visqol_speech", "visqol_audio", "si_sdr", "sdr", "snr", "mcd", "log_f0_rmse", "vuv_error",
        "lsd", "msd", "mel_l1",
    } <= names


def test_known_text_metrics_registered():
    names = {e.name for e in registry.list_metrics(kind="text")}
    assert names == {"wer", "cer", "mer", "wil", "wip"}


def test_get_is_case_insensitive():
    assert registry.get("STOI") is registry.get("stoi")


def test_get_unknown_metric_lists_available():
    with pytest.raises(KeyError, match="unknown metric"):
        registry.get("not-a-real-metric")


def test_list_metrics_filters_by_intrusive():
    assert all(e.intrusive for e in registry.list_metrics(intrusive=True))


def test_list_metrics_filters_by_requires_download():
    assert all(not e.requires_download for e in registry.list_metrics(requires_download=False))
    # the metrics that run an ONNX model; everything else is pure numpy
    assert {e.name for e in registry.list_metrics(requires_download=True)} == {
        "dnsmos", "dnsmos_p808", "sigmos",
        "dnsmos_pro", "dnsmos_pro_nisqa", "dnsmos_pro_bvcc", "dnsmos_pro_vcc2018", "utmos", "utmost", "nisqa",
        "plcmos", "audiobox_aesthetics",
        "nisqa_dim", "nisqa_mos_only", "nisqa_tts",
        "plcmos_v0", "plcmos_v1", "plcmos_v1_intrusive", "plcmos_v2_val", "plcmos_v2",
        "scoreq", "scoreq_synthetic", "scoreq_ref", "scoreq_ref_synthetic",
    }


def test_registry_import_does_not_import_onnxruntime():
    """Importing the package must not pull in onnxruntime, torch, or the network.

    Checked in a subprocess: asserting on this process's ``sys.modules`` only holds
    if no earlier test imported onnxruntime, which makes the result depend on test
    ordering rather than on the package.
    """
    probe = (
        "import sys, speechonnxmetrics; "
        "print(int('onnxruntime' in sys.modules), int('torch' in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out == ["0", "0"], f"import pulled in heavy deps: onnxruntime={out[0]} torch={out[1]}"


def _in_range(value, rng):
    low, high = rng if rng is not None else (None, None)
    return (low is None or value >= low) and (high is None or value <= high)


def test_cer_range_admits_insertion_heavy_error_rate():
    from speechonnxmetrics.asr import cer

    # 5 insertions over a 2-character reference: 5 / 2 = 2.5.
    value = cer("ab", "abcdefg")
    assert value == 2.5
    assert _in_range(value, registry.get("cer").range)


def test_estoi_range_is_a_correlation():
    # ESTOI is a mean sample correlation (Jensen & Taal 2016), so it spans [-1, 1].
    assert registry.get("estoi").range == (-1.0, 1.0)


def test_wip_direction_matches_its_values():
    from speechonnxmetrics.asr import wip

    perfect = wip("the cat sat", "the cat sat")
    wrong = wip("the cat sat", "a dog ran")
    assert perfect == 1.0 and wrong == 0.0
    assert registry.get("wip").higher_is_better is (perfect > wrong)


_HF = "https://huggingface.co/"
_GH = "https://github.com/"
_DNSMOS = "https://pypi.org/project/speechmos/0.0.1.1/"
_PACKAGE = "https://github.com/TigreGotico/speechonnxmetrics/blob/dev/LICENSE"
_VISQOL = "https://github.com/google/visqol/blob/a1598b143e73441b19d7ca054f55cd8f920565bf/LICENSE"
_SCOREQ = "https://zenodo.org/records/15739280"
_DNSMOS_PRO = "https://github.com/fcumlin/DNSMOSPro/blob/72f0fa4f71a41e70f12718be214665b1bf4fcbec/LICENSE"

#: what the publisher of each model states
_MODEL_LICENSES = {
    "dnsmos": ("MIT", "yes", _DNSMOS),
    "dnsmos_p808": ("MIT", "yes", _DNSMOS),
    "sigmos": ("MIT", "yes", _GH + "microsoft/SIG-Challenge/blob/bf4525153b6ed998f19d9e79ff1fd00f55dec42b/LICENSE"),
    "utmos": ("MIT", "yes", _GH + "sarulab-speech/UTMOS22/blob/2d6d612cdf5bc610fde1a1b913c2d6c6fac8e063/LICENSE"),
    "dnsmos_pro": ("MIT", "yes", _DNSMOS_PRO),
    "dnsmos_pro_nisqa": ("MIT", "yes", _DNSMOS_PRO),
    "dnsmos_pro_bvcc": ("MIT", "yes", _DNSMOS_PRO),
    "dnsmos_pro_vcc2018": ("MIT", "yes", _DNSMOS_PRO),
    "utmost": ("CC-BY-NC-4.0", "no", _HF + "sarulab-speech/UTMOST/blob/b2c77d39a40a7ff097b2cd722c2be910d69cc818/README.md"),
    "nisqa": (
        "CC-BY-NC-SA-4.0", "no",
        _GH + "gabrielmittag/NISQA/blob/fe84f0f252abec382b24367d5b22498a7ce34dbb/weights/LICENSE_model_weights",
    ),
    "plcmos": ("MIT", "yes", _GH + "microsoft/PLC-Challenge/blob/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/LICENSE"),
    "audiobox_aesthetics": (
        "CC-BY-4.0", "yes",
        _HF + "facebook/audiobox-aesthetics/blob/9b1dd8e5df9af7216e836a98974fe3b82c56ded6/README.md",
    ),
    "scoreq": ("CC-BY-NC-4.0", "no", _SCOREQ),
    "scoreq_synthetic": ("CC-BY-NC-4.0", "no", _SCOREQ),
    "scoreq_ref": ("CC-BY-NC-4.0", "no", _SCOREQ),
    "scoreq_ref_synthetic": ("CC-BY-NC-4.0", "no", _SCOREQ),
    "visqol_speech": ("Apache-2.0", "yes", _VISQOL),
    "visqol_audio": ("Apache-2.0", "yes", _VISQOL),
}
_NO_MODEL = [
    "stoi", "estoi", "si_sdr", "sdr", "snr", "mcd", "log_f0_rmse", "vuv_error", "lsd", "msd", "mel_l1",
    "wer", "cer", "mer", "wil", "wip",
]


for _name in ("nisqa_dim", "nisqa_mos_only", "nisqa_tts"):
    _MODEL_LICENSES[_name] = _MODEL_LICENSES["nisqa"]
for _name in ("plcmos_v0", "plcmos_v1", "plcmos_v1_intrusive", "plcmos_v2_val", "plcmos_v2"):
    _MODEL_LICENSES[_name] = _MODEL_LICENSES["plcmos"]


def test_each_metric_states_the_licence_of_its_model():
    want = _MODEL_LICENSES | {name: ("no model", "yes", _PACKAGE) for name in _NO_MODEL}
    got = {e.name: (e.license, e.commercial_use, e.license_url) for e in registry.list_metrics()}
    assert got == want


def test_list_metrics_filters_by_commercial_use():
    forbidden = {name for name, (_, use, _) in _MODEL_LICENSES.items() if use == "no"}
    assert {e.name for e in registry.list_metrics(commercial_use="no")} == forbidden
    assert forbidden.isdisjoint(e.name for e in registry.list_metrics(commercial_use="yes"))


@pytest.mark.parametrize("licence", ["unknown", "", "some-new-licence"])
def test_a_licence_that_is_not_known_gives_unknown(licence):
    entry = registry.RegistryEntry(
        name="x", kind="audio", intrusive=False, requires_download=True, fn=print, license=licence
    )
    assert entry.commercial_use == "unknown"


@pytest.mark.parametrize("value", ["No", "true", True, False, ""])
def test_list_metrics_refuses_another_value_of_commercial_use(value):
    with pytest.raises(ValueError, match="commercial_use"):
        registry.list_metrics(commercial_use=value)
