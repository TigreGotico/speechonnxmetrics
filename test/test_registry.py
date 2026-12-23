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
        "dnsmos", "dnsmos_p808", "sigmos", "utmos", "utmost", "nisqa",
        "plcmos", "audiobox_aesthetics",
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
_EXPORTS = _HF + "OpenVoiceOS-Model-Exports/"
_DNSMOS = _EXPORTS + "dnsmos-onnx/blob/27691a53aa069b27be6ac957013d43b3c442da9d/LICENSE.txt"
_PACKAGE = "https://github.com/TigreGotico/speechonnxmetrics/blob/dev/LICENSE"
_VISQOL = "https://github.com/google/visqol/blob/a1598b143e73441b19d7ca054f55cd8f920565bf/LICENSE"
_SCOREQ = "https://zenodo.org/records/15739280"

#: what the publisher of each model states at the pinned revision
_MODEL_LICENSES = {
    "dnsmos": ("MIT", "yes", _DNSMOS),
    "dnsmos_p808": ("MIT", "yes", _DNSMOS),
    "sigmos": ("MIT", "yes", _EXPORTS + "sigmos-onnx/blob/33ccd4fca5b8ffe03828530753f0b35769b8e880/LICENSE.txt"),
    "utmos": ("MIT", "yes", _EXPORTS + "utmos-onnx/blob/ff41b8f440cb12ecda18261f9ff7326d058275ce/README.md"),
    "utmost": (
        "CC-BY-NC-4.0", "no",
        _EXPORTS + "utmost-onnx/blob/0fb5d7e3328531ff8f06c3b7f1963974fcb24840/LICENSE_model_weights",
    ),
    "nisqa": (
        "CC-BY-NC-SA-4.0", "no",
        _EXPORTS + "nisqa-onnx/blob/3de0221b7bb4919dc2ba9a891da7fba76b06e573/LICENSE_model_weights",
    ),
    "plcmos": (
        "MIT", "yes",
        "https://github.com/microsoft/PLC-Challenge/blob/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/LICENSE",
    ),
    "audiobox_aesthetics": (
        "CC-BY-4.0", "yes",
        _HF + "jenyasn/audiobox-aesthetics-onnx/blob/ef5cfe4f19a7c77987fc855b75a3b9017731e4db/README.md",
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
