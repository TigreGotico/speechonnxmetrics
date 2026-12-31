"""Parity of ViSQOL with google/visqol v3.3.3, and its behaviour on unusual input.

``test/fixtures/visqol_fixture.json`` holds the output of the reference code for the pairs
of ``visqol_cases.py``. ``test/fixtures/generate_visqol_fixture.py`` makes it.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp.resample import kaiser_resample
from speechonnxmetrics.intrusive import IntrusiveMetricError, visqol, visqol_audio, visqol_speech
from visqol_cases import cases

REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "visqol_fixture.json").read_text())
CASES = cases()
MODES = {"speech": visqol._SPEECH, "audio": visqol._AUDIO}
# The C++ code and this package differ by at most 2e-11, on ``fvdegenergy``, and by 2e-9 on a
# spread near zero: it is the root of a difference, which turns a rounding of 1e-16 into 1e-8.
ATOL = 1e-9
SPREAD_ATOL = 1e-8
# TensorFlow Lite adds the 4096 vertices of each lattice in float32, one by one, so its own
# rounding moves the score by up to 1e-4.
LATTICE_ATOL = 1e-4
BOTH = pytest.mark.parametrize("metric, sr", [(visqol_speech, 16000), (visqol_audio, 48000)], ids=["speech", "audio"])


def test_the_fixture_covers_every_case():
    assert REFERENCE.keys() == CASES.keys()


@pytest.mark.parametrize("name", CASES)
def test_matches_the_reference_code(name):
    mode, sr, ref, deg = CASES[name]
    expected = REFERENCE[name]
    similarity = visqol._band_similarity(ref, deg, sr, MODES[mode])
    np.testing.assert_allclose(similarity.mean, expected["fvnsim"], rtol=0, atol=ATOL)
    np.testing.assert_allclose(similarity.lowest, expected["fvnsim10"], rtol=0, atol=ATOL)
    np.testing.assert_allclose(similarity.std, expected["fstdnsim"], rtol=0, atol=SPREAD_ATOL)
    np.testing.assert_allclose(similarity.degraded_level, expected["fvdegenergy"], rtol=0, atol=ATOL)
    if np.mean(similarity.mean) < 0.15:
        assert expected["mos"] == 1.0
    elif mode == "audio":
        assert visqol._svr_mos(similarity) == pytest.approx(expected["mos"], abs=ATOL)
    else:
        assert visqol._exponential_mos(similarity) == pytest.approx(expected["mos"], abs=ATOL)
        assert visqol._lattice_mos(similarity) == pytest.approx(expected["lattice_mos"], abs=LATTICE_ATOL)


@pytest.mark.parametrize("name", ["speech_noise_20db", "speech_noise_-10db", "speech_silent_degraded", "speech_unrelated"])
def test_speech_score(name):
    _, sr, ref, deg = CASES[name]
    expected = REFERENCE[name]
    assert visqol_speech(deg, sr, ref=ref) == pytest.approx(expected["lattice_mos"], abs=LATTICE_ATOL)
    assert visqol_speech(deg, sr, ref=ref, mapping="exponential") == pytest.approx(expected["mos"], abs=1e-5)


@pytest.mark.parametrize("name", ["audio_noise_20db", "audio_silent_degraded", "audio_unrelated"])
def test_audio_score(name):
    _, sr, ref, deg = CASES[name]
    assert visqol_audio(deg, sr, ref=ref) == pytest.approx(REFERENCE[name]["mos"], abs=1e-5)


def test_the_degraded_patch_is_searched_60_patches_away():
    patch = np.random.default_rng(0).uniform(10.0, 40.0, (8, 1))
    for offset, found in ((60, True), (61, False)):
        degraded = np.zeros((100, 8, 1))
        degraded[offset] = patch
        (match, lost), = visqol._match_patches(patch[None], np.array([0]), degraded)
        assert (match == offset, lost) == (found, False)


def test_matched_patches_keep_their_order():
    patches = np.random.default_rng(1).uniform(10.0, 40.0, (3, 8, 4))
    # Patch 1 comes after patch 2 in the degraded signal, so one of the two is lost.
    path = visqol._match_patches(patches, np.array([0, 4, 8]), patches[[0, 2, 1]])
    assert path[0] == (0, False)
    assert sorted(lost for _, lost in path) == [False, False, True]


def test_voice_activity_ends_after_three_quiet_hops():
    loud, quiet = np.full(4, 0.5), np.full(4, 0.05)
    signal = np.concatenate([quiet, quiet, quiet, loud, quiet, quiet, quiet, quiet, loud])
    voiced = visqol._voiced(signal, hop=4, num_frames=9, first_sample=0)
    assert voiced.tolist() == [True, True, False, True, True, True, False, False, True]


@BOTH
def test_identical_signals_get_the_top_of_the_mapping(metric, sr):
    mode = "speech" if metric is visqol_speech else "audio"
    _, _, ref, _ = CASES[f"{mode}_identical"]
    best = {"speech": 4.43135, "audio": 4.73210}[mode]  # visqol_fixture.json
    assert metric(ref, sr, ref=ref) == pytest.approx(best, abs=LATTICE_ATOL)


def test_the_exponential_mapping_gives_5_to_identical_signals():
    _, sr, ref, _ = CASES["speech_identical"]
    assert visqol_speech(ref, sr, ref=ref, mapping="exponential") == pytest.approx(5.0, abs=1e-6)


@BOTH
def test_level_of_the_degraded_signal_does_not_count(metric, sr):
    _, _, ref, deg = CASES["speech_noise_20db" if sr == 16000 else "audio_noise_20db"]
    assert metric(0.1 * deg, sr, ref=ref) == pytest.approx(metric(deg, sr, ref=ref), abs=1e-4)


def test_input_is_resampled_to_the_rate_of_the_mode():
    # The resampler attenuates 7 to 8 kHz, which moves this score by 0.06.
    _, _, ref, deg = CASES["speech_noise_20db"]
    at_16k = visqol_speech(deg, 16000, ref=ref)
    ref_48k, deg_48k = kaiser_resample(ref, 16000, 48000), kaiser_resample(deg, 16000, 48000)
    assert visqol_speech(deg_48k, 48000, ref=ref_48k) == pytest.approx(at_16k, abs=0.1)
    assert visqol_speech(deg, 16000, ref=ref_48k, ref_sr=48000) == pytest.approx(at_16k, abs=0.1)


@pytest.mark.parametrize("metric, sr, shortest", [(visqol_speech, 16000, 10240), (visqol_audio, 48000, 46080)])
def test_a_reference_below_one_patch_raises(metric, sr, shortest):
    _, _, ref, _ = CASES["speech_shortest" if sr == 16000 else "audio_shortest"]
    assert ref.size == shortest
    assert 1.0 <= metric(ref, sr, ref=ref) <= 5.0
    with pytest.raises(IntrusiveMetricError, match="ViSQOL needs at least"):
        metric(ref[:-1], sr, ref=ref[:-1])


@BOTH
def test_a_silent_reference_raises(metric, sr):
    with pytest.raises(IntrusiveMetricError, match="all-zero"):
        metric(np.ones(2 * sr) * 0.1, sr, ref=np.zeros(2 * sr))


def test_a_duration_difference_above_one_second_warns():
    _, sr, ref, deg = CASES["speech_degraded_shorter"]
    with pytest.warns(UserWarning, match="differ by more than 1 s"):
        visqol_speech(deg, sr, ref=ref)


def test_an_unknown_mapping_raises():
    _, sr, ref, deg = CASES["speech_identical"]
    with pytest.raises(ValueError, match="mapping must be one of"):
        visqol_speech(deg, sr, ref=ref, mapping="svr")
