"""utmosv2 against upstream UTMOSv2.

``fixtures/generate_utmosv2_fixture.py`` writes the reference from the upstream code. The
model test runs fold 0, whose file is 816 MB. The files of the other folds are not
downloaded: their SHA-256 sums on the Hub are compared with those of the checked exports.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import speechonnxmetrics.mos.utmosv2 as utmosv2
from speechonnxmetrics.mos.utmosv2 import UTMOSv2, UTMOSv2FiveFold, graph_inputs

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = np.load(FIXTURES / "utmosv2_reference.npz")
#: of each graph at ``HF_REVISION``
FOLD_SHA256 = {
    "utmosv2_fold0.onnx": "0b4e22ccd1c818711a819d0fd40bd719e6824a75d71c10a0fede25e35b2ccc9c",
    "utmosv2_fold1.onnx": "0822abd11c3631c24b8a4fc10edc9a1a3573866dd1e892ab3872edcb97d6baaf",
    "utmosv2_fold2.onnx": "7daf44bea21e2308ab6a60a5002ef2bc9eb80ac23e3c74cb1bcbd96a5b4665da",
    "utmosv2_fold3.onnx": "c7572a6de2d4a87556688c2ede1526a210236ebd3298bcbece54b0e6ea9dbd6b",
    "utmosv2_fold4.onnx": "374180bd1fd9aaa1ec1912e0903be2203698023b6839a4dd0a7046be3248605e",
}


def _clips():
    a, sr = sf.read(FIXTURES / "audio" / "source.wav", dtype="float32")
    b, _ = sf.read(FIXTURES / "audio" / "bicodec_aria.wav", dtype="float32")
    return {"short": (a, sr), "long": (np.concatenate([a, b]), sr)}


@pytest.mark.parametrize("name", ["short", "long"])
def test_the_inputs_of_the_graph_are_those_of_upstream(name):
    audio, sr = _clips()[name]
    x, _ = UTMOSv2()._load(audio, sr)
    wave, specs = graph_inputs(x, np.random.RandomState(42))
    assert wave.shape == (1, 48000) and specs.shape == (1, 8, 512, 512)
    np.testing.assert_allclose(wave[0, ::100], REFERENCE[f"{name}_wave"], atol=1e-4)
    np.testing.assert_allclose(specs[0, :, ::16, ::16], REFERENCE[f"{name}_specs"], atol=1e-4)


class _Session:
    def __init__(self, score, log):
        self.score, self.log = score, log

    def run(self, _, inputs):
        self.log.append((self.score, int(inputs["domain"].argmax())))
        return [np.array([self.score], np.float32)]


def test_the_score_is_the_mean_over_folds_and_repetitions(monkeypatch):
    log, opened = [], []

    def session(self, hf_file=None):
        opened.append(hf_file)
        return _Session(float(hf_file[len("utmosv2_fold")]), log)

    monkeypatch.setattr(UTMOSv2, "_create_session", session)
    monkeypatch.setattr(utmosv2, "graph_inputs", lambda x, rng: (np.zeros((1, 48000)), np.zeros(1)))
    score = UTMOSv2FiveFold()(np.full(16000, 0.1, np.float32), 16000)
    assert score == 2.0  # the folds give 0 to 4
    assert opened == [f"utmosv2_fold{k}.onnx" for k in range(5)]
    assert [s for s, _ in log] == [float(k) for k in range(5) for _ in range(5)]
    assert {d for _, d in log} == {1}  # sarulab


def test_each_call_draws_the_same_crops():
    x = np.random.default_rng(0).normal(0, 0.1, 80000).astype(np.float32)
    metric = UTMOSv2(num_repetitions=2)
    first = [inputs["wave"] for _, inputs in metric._draws(x)]
    again = [inputs["wave"] for _, inputs in metric._draws(x)]
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first[0], first[1])  # the repetitions differ


@pytest.mark.parametrize("kwargs, message", [
    ({"folds": ()}, "folds"),
    ({"folds": (5,)}, "folds"),
    ({"num_repetitions": 0}, "num_repetitions"),
    ({"predict_dataset": "vctk"}, "predict_dataset"),
])
def test_bad_arguments_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        UTMOSv2(**kwargs)


def test_each_clip_has_its_own_crops():
    a = np.random.default_rng(0).normal(0, 0.1, 80000).astype(np.float32)
    b = a * 1.000001  # other samples of the same sound: equal crops would give equal inputs
    metric = UTMOSv2()
    (_, first), = metric._draws(a)
    (_, other), = metric._draws(b)
    (_, again), = metric._draws(a.copy())
    np.testing.assert_array_equal(first["wave"], again["wave"])
    assert not np.allclose(first["wave"], other["wave"], atol=1e-2)


def test_without_a_seed_per_clip_the_crops_are_those_of_upstream():
    x = np.random.default_rng(0).normal(0, 0.1, 80000).astype(np.float32)
    (_, inputs), = UTMOSv2(seed_per_clip=False)._draws(x)
    wave, specs = graph_inputs(x, np.random.RandomState(42))
    np.testing.assert_array_equal(inputs["wave"], wave)
    np.testing.assert_array_equal(inputs["specs"], specs)


def test_model_info_names_each_fold_that_it_reads():
    assert UTMOSv2().model_info["filename"] == "utmosv2_fold0.onnx"
    five = UTMOSv2FiveFold()
    assert five.model_info["filename"] == ", ".join(f"utmosv2_fold{k}.onnx" for k in range(5))
    assert (UTMOSv2().model.alias, five.model.alias) == ("utmosv2", "utmosv2_5fold")


def test_the_registered_names_have_the_two_settings():
    assert (UTMOSv2().folds, UTMOSv2().num_repetitions) == ((0,), 1)
    assert (UTMOSv2FiveFold().folds, UTMOSv2FiveFold().num_repetitions) == ((0, 1, 2, 3, 4), 5)


@pytest.mark.models
@pytest.mark.parametrize("name", ["short", "long"])
def test_fold_0_gives_the_score_of_upstream(name):
    audio, sr = _clips()[name]
    assert UTMOSv2(seed_per_clip=False)(audio, sr) == pytest.approx(float(REFERENCE[f"{name}_score"]), abs=1e-3)


@pytest.mark.models
def test_the_files_on_the_hub_are_the_checked_exports():
    from huggingface_hub import HfApi

    names = [f"utmosv2_fold{k}.onnx" for k in utmosv2.FOLDS]
    files = HfApi().get_paths_info(utmosv2.HF_REPO, names, revision=utmosv2.HF_REVISION)
    assert {f.path: f.lfs.sha256 for f in files} == FOLD_SHA256
