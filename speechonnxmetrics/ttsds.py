"""TTSDS2: a distribution score for a set of synthetic speech clips.

The functions take feature values, not audio. They are a numpy port of TTSDS 2.1.3
by Christoph Minixhofer (https://github.com/ttsds/ttsds, commit
8ce85ad9e1072a542dc2a6735932a991ebf6e442). Upstream declares the MIT licence in its
``pyproject.toml`` and README. The code is the reference, not the paper.

A distribution is one of:

* a 1-D array, one value for each clip (or window);
* a 2-D array ``(rows, dimensions)``, the embeddings or frames of all clips, at least
  two rows;
* a ``(mean, covariance)`` tuple that stands for a 2-D array.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Union

import numpy as np

Distribution = Union[np.ndarray, tuple[np.ndarray, np.ndarray]]

#: Factor of each feature of upstream's default suite (``ttsds.py``, ``BENCHMARKS``).
#: The multilingual suite uses other models for the same eleven places.
FEATURES = {
    "hubert": "generic",
    "wav2vec2": "generic",
    "wavlm": "generic",
    "wespeaker": "speaker",
    "dvector": "speaker",
    "pitch": "prosody",
    "mpm": "prosody",
    "hubert_token_sr": "prosody",
    "allosaurus_sr": "prosody",
    "wav2vec2_activations": "intelligibility",
    "whisper_activations": "intelligibility",
}

#: The features with one value for each clip or window (``BenchmarkDimension.ONE_DIMENSIONAL``).
ONE_DIMENSIONAL = frozenset({"pitch", "hubert_token_sr", "allosaurus_sr"})

#: ``category_weights`` of ``BenchmarkSuite``; the environment factor is off.
FACTOR_WEIGHTS = {
    "generic": 0.25,
    "speaker": 0.25,
    "prosody": 0.25,
    "intelligibility": 0.25,
}


def wasserstein_distance(x: np.ndarray, y: np.ndarray) -> float:
    """2-Wasserstein distance (not squared) between two 1-D samples.

    As ``util/distances.py``: the larger sample is cut to the size of the smaller one
    with the ``np.random`` stream of seed 0. Upstream computes the same cut sample
    ten times and takes the mean, which is the value of one time. A NaN gives NaN.
    """
    random = np.random.RandomState(0)
    if len(x) > len(y):
        x = x[random.choice(len(x), len(y), replace=False)]
    elif len(y) > len(x):
        y = y[random.choice(len(y), len(x), replace=False)]
    return np.mean((np.sort(x) - np.sort(y)) ** 2) ** 0.5


def _statistics(x: Distribution) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(x, tuple):
        mean, cov = x
    else:
        if len(x) < 2:
            raise ValueError("a set needs at least two rows")
        mean, cov = np.mean(x, axis=0), np.cov(x, rowvar=False)
    return np.atleast_1d(mean), np.atleast_2d(cov)


def frechet_distance(x: Distribution, y: Distribution) -> float:
    """Squared Fréchet distance between the Gaussians fitted to ``x`` and ``y``.

    As ``util/distances.py``, the value is not the square root and is not clipped at
    zero. The trace of ``sqrtm(C1 C2)`` is the sum of the square roots of the
    eigenvalues of the symmetric matrix ``sqrt(C1) C2 sqrt(C1)``.
    """
    mu1, sigma1 = _statistics(x)
    mu2, sigma2 = _statistics(y)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError(f"the sets have different dimensions: {mu1.shape}, {mu2.shape}")
    if not (np.isfinite(sigma1).all() and np.isfinite(sigma2).all()):
        raise ValueError("a feature is NaN or infinite")

    values, vectors = np.linalg.eigh(sigma1)
    root = (vectors * np.sqrt(values.clip(0))) @ vectors.T
    trace = np.sqrt(np.linalg.eigvalsh(root @ sigma2 @ root).clip(0)).sum()

    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * trace)


@dataclass(frozen=True)
class FeatureScore:
    """Score of one feature, and the closest reference and noise sets."""

    score: float
    reference: str
    reference_distance: float
    noise: str
    noise_distance: float


@dataclass(frozen=True)
class SetScore:
    """Scores of one set of clips, 100 for the reference and 0 for noise.

    ``factors`` holds only the factors for which each feature has a score.
    ``total`` is ``None`` unless ``factors`` holds all four.
    """

    features: dict[str, FeatureScore]
    factors: dict[str, float]
    total: float | None


def _closest(x: Distribution, sets: Mapping[str, Mapping[str, Distribution]], feature: str):
    one_dimensional = feature in ONE_DIMENSIONAL
    for value in (x, *(features[feature] for features in sets.values())):
        is_one_dimensional = not isinstance(value, tuple) and np.ndim(value) == 1
        if is_one_dimensional != one_dimensional:
            shape = "a 1-D array" if one_dimensional else "a 2-D array or (mean, covariance)"
            raise ValueError(f"{feature} takes {shape}")
    distance = wasserstein_distance if one_dimensional else frechet_distance
    distances = {name: distance(x, features[feature]) for name, features in sets.items()}
    # min() keeps a NaN only when it is first, as upstream does.
    name = min(distances, key=distances.get)
    return name, distances[name]


def score_sets(
    test: Mapping[str, Distribution],
    references: Mapping[str, Mapping[str, Distribution]],
    noise: Mapping[str, Mapping[str, Distribution]],
) -> SetScore:
    """Score a set of synthetic clips against sets of real speech and of noise.

    ``test`` maps a feature name of :data:`FEATURES` to the distribution over the
    set. ``references`` and ``noise`` map a set name to the same kind of mapping,
    which holds at least the features of ``test``.

    Each feature score is ``100 * noise / (noise + reference)``, where each term is
    the distance to the closest set (``benchmark.py``, ``compute_score``). A factor
    is the mean of its feature scores, and the total is the weighted sum of the
    factors (``ttsds.py``, ``aggregate_df``). Upstream gives a factor and a total
    also when features are absent or NaN. This function does not.
    """
    unknown = sorted(set(test) - set(FEATURES))
    if unknown:
        raise ValueError(f"unknown features: {unknown}")

    features = {}
    for name, x in test.items():
        reference, reference_distance = _closest(x, references, name)
        noise_name, noise_distance = _closest(x, noise, name)
        score = noise_distance / (reference_distance + noise_distance) * 100
        features[name] = FeatureScore(
            score, reference, reference_distance, noise_name, noise_distance
        )

    factors = {}
    for factor in FACTOR_WEIGHTS:
        scores = [
            features[name].score if name in features else np.nan
            for name, its_factor in FEATURES.items()
            if its_factor == factor
        ]
        if not np.isnan(scores).any():
            factors[factor] = float(np.mean(scores))

    total = None
    if len(factors) == len(FACTOR_WEIGHTS):
        total = sum(factors[factor] * weight for factor, weight in FACTOR_WEIGHTS.items())
    return SetScore(features, factors, total)


def reference_clips(clips: Iterable, all_clips: bool = False) -> list:
    """The clips of the first reference set, in the order that upstream uses them.

    Upstream samples ``reference_datasets[0]`` twice to make the clusters of the
    HuBERT speaking rate (``ttsds.py``), and ``Dataset.sample`` changes the set. So
    each feature sees only the first 100 clips of that set, in a seeded order. The
    order changes :func:`wasserstein_distance` when the sizes differ. Upstream takes
    the file order of the file system; this function sorts ``clips``. Apply it to
    the first reference set only. ``all_clips=True`` returns all clips, sorted.
    """
    clips = sorted(clips)
    if all_clips:
        return clips
    count = min(100, len(clips))
    order = np.random.default_rng(42).choice(count, size=count, replace=False)
    return [clips[i] for i in order]
