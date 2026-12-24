"""TTSDS2 distances and set score against upstream's own functions.

``fixtures/generate_ttsds_fixture.py`` made the expected values.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics import ttsds

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = json.loads((FIXTURES / "ttsds_fixture.json").read_text())
INPUTS = np.load(FIXTURES / "ttsds_inputs.npz")

# The trace of the matrix square root comes from an eigendecomposition here and from a
# Schur decomposition in scipy. On singular covariances the two differ by the square
# root of the round-off: 3e-7 in 85 for the rank-deficient case.
REL, ABS = 1e-6, 1e-6


def approx(value):
    return pytest.approx(value, rel=REL, abs=ABS, nan_ok=True)


def pair(kind, name):
    return INPUTS[f"{kind}/{name}/x"], INPUTS[f"{kind}/{name}/y"]


def sets(names):
    return {
        name: {key: INPUTS[f"set/{name}/{key}"] for key in ttsds.FEATURES} for name in names
    }


def score(test):
    return ttsds.score_sets(test, sets(["ref_a", "ref_b"]), sets(["zeros", "ones", "normal"]))


@pytest.fixture(scope="module")
def test_set():
    return sets(["test"])["test"]


@pytest.mark.parametrize("name", EXPECTED["distances"])
def test_distance_equals_upstream(name):
    x, y = pair("distance", name)
    function = ttsds.wasserstein_distance if x.ndim == 1 else ttsds.frechet_distance
    assert function(x, y) == approx(EXPECTED["distances"][name])


def test_statistics_stand_for_a_set():
    x, y = pair("distance", "nd_full_rank")
    statistics = (np.mean(y, axis=0), np.cov(y, rowvar=False))
    assert ttsds.frechet_distance(x, statistics) == approx(EXPECTED["distance_to_statistics"])


@pytest.mark.parametrize("name", ["nd_nan", "nd_one_row"])
def test_distance_fails_where_upstream_fails(name):
    with pytest.raises(ValueError):
        ttsds.frechet_distance(*pair("error", name))


@pytest.mark.parametrize("rows", [(1, 1), (1, 9), (9, 1)])
def test_a_set_of_one_row_raises(rows):
    x, y = (np.arange(n * 3.0).reshape(n, 3) for n in rows)
    with pytest.raises(ValueError, match="two rows"):
        ttsds.frechet_distance(x, y)


def test_a_value_below_zero_is_not_clipped():
    # as round-off makes it: a covariance with eigenvalues just below zero
    statistics = (np.zeros(2), np.eye(2) * -1e-12)
    assert ttsds.frechet_distance(statistics, statistics) == pytest.approx(-4e-12)


def test_statistics_do_not_stand_for_a_one_dimensional_set():
    values = np.random.default_rng(0).normal(5, 1, 50)
    with pytest.raises(ValueError, match="pitch takes"):
        ttsds.score_sets(
            {"pitch": values}, {"r": {"pitch": (5.0, 1.0)}}, {"n": {"pitch": np.zeros(50)}}
        )


def test_the_global_random_stream_is_not_touched():
    np.random.seed(5)
    expected = np.random.random()
    np.random.seed(5)
    ttsds.wasserstein_distance(*pair("distance", "1d_first_larger"))
    assert np.random.random() == expected


def test_features_and_weights_are_upstreams():
    assert ttsds.FEATURES == EXPECTED["features"]
    assert ttsds.FACTOR_WEIGHTS == EXPECTED["weights"]


def test_set_score_equals_upstream(test_set):
    result = score(test_set)
    upstream = EXPECTED["set"]
    for name, expected in upstream["features"].items():
        feature = result.features[name]
        assert feature.score == approx(expected["score"])
        assert (feature.reference, feature.noise) == (expected["reference"], expected["noise"])
    assert result.factors == approx(upstream["factors"])
    assert result.total == approx(upstream["total"])


def test_absent_feature_removes_its_factor_and_the_total(test_set):
    result = score({k: v for k, v in test_set.items() if k != "pitch"})
    assert set(result.factors) == {"generic", "speaker", "intelligibility"}
    assert result.total is None


def test_nan_feature_removes_its_factor_and_the_total(test_set):
    pitch = test_set["pitch"].copy()
    pitch[0] = np.nan
    result = score({**test_set, "pitch": pitch})
    assert np.isnan(result.features["pitch"].score)
    assert "prosody" not in result.factors
    assert result.total is None


def test_unknown_feature_is_an_error():
    with pytest.raises(ValueError, match="unknown features"):
        score({"mos": np.ones(3)})


@pytest.mark.parametrize("count", EXPECTED["first_reference"])
def test_first_reference_clips_are_upstreams(count):
    names = [f"{i:04}.wav" for i in range(int(count))]
    expected = [names[i] for i in EXPECTED["first_reference"][count]]
    assert ttsds.reference_clips(reversed(names)) == expected
    assert ttsds.reference_clips(reversed(names), all_clips=True) == names


@pytest.mark.parametrize(
    "feature, value",
    [
        ("pitch", (np.float64(0.0), np.float64(1.0))),
        ("pitch", np.zeros((5, 2))),
        ("hubert", np.zeros(5)),
    ],
)
@pytest.mark.parametrize("side", ["test", "reference", "noise"])
def test_wrong_kind_of_distribution_raises(test_set, feature, value, side):
    test = {feature: test_set[feature]}
    references, noise = sets(["ref_a"]), sets(["zeros"])
    target = {"test": test, "reference": references["ref_a"], "noise": noise["zeros"]}[side]
    target[feature] = value
    with pytest.raises(ValueError, match=f"{feature} takes"):
        ttsds.score_sets(test, references, noise)


def test_one_dimensional_features_are_upstreams():
    assert ttsds.ONE_DIMENSIONAL == {"pitch", "hubert_token_sr", "allosaurus_sr"}
