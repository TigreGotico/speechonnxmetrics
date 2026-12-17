"""The CTC forward sum with alternative readings, against a brute-force sum."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from speechonnxmetrics.lect_fidelity.ctc import (
    TooFewFrames,
    forward_sum,
    min_frames,
    site_evidence,
)

BLANK = 0


def _collapse(labels: tuple[int, ...]) -> tuple[int, ...]:
    """The CTC collapse: merge repeated labels, then drop the blanks."""
    merged = [a for i, a in enumerate(labels) if i == 0 or a != labels[i - 1]]
    return tuple(a for a in merged if a != BLANK)


def _brute_force(log_probs: np.ndarray, words: list[list[tuple[int, ...]]]):
    """Sum over every frame labelling and every choice of readings: a choice counts
    each labelling that collapses to the concatenation of its readings."""
    frames, symbols = log_probs.shape
    prob_of: dict[tuple[int, ...], float] = {}
    for labels in itertools.product(range(symbols), repeat=frames):
        p = float(np.exp(sum(log_probs[t, a] for t, a in enumerate(labels))))
        key = _collapse(labels)
        prob_of[key] = prob_of.get(key, 0.0) + p
    total = 0.0
    masses = [np.zeros(len(w)) for w in words]
    for choice in itertools.product(*(range(len(w)) for w in words)):
        p = prob_of.get(tuple(s for i, r in enumerate(choice) for s in words[i][r]), 0.0)
        total += p
        for i, r in enumerate(choice):
            masses[i][r] += p
    with np.errstate(divide="ignore"):
        return np.log(total), [np.log(m) for m in masses]


def _log_softmax(x: np.ndarray) -> np.ndarray:
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


TOY_CASES = [
    (2, [[(1,)]]),
    (3, [[(1,), (2,)]]),
    (4, [[(1, 1)], [(2,)]]),
    (4, [[(1,), (1, 2)], [(2,), (3,)]]),
    (5, [[(2,)], [(1, 2), (3,), (2, 2)], [(1,)]]),
    (5, [[(1,), (2,)], [(1,)], [(3, 1), (1,)]]),
    (6, [[(1, 2), (2,)], [(2, 3), (1, 1)]]),
    (6, [[(3,)], [(1,), (2, 1), (3,)], [(2,)]]),
    # two choices that spell the same string are two sets of paths
    (5, [[(1,), (1, 2)], [(2, 3), (3,)]]),
    # a reading too long for the clip has no mass
    (2, [[(1,), (1, 2, 3)]]),
]


@pytest.mark.parametrize("frames,words", TOY_CASES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_sum_equals_brute_force(frames, words, seed):
    log_probs = _log_softmax(np.random.default_rng(seed).normal(0.0, 2.0, (frames, 4)))
    total, masses = _brute_force(log_probs, words)
    result = forward_sum(log_probs, words)
    assert result.total == pytest.approx(total, abs=1e-9)
    for got, want in zip(result.masses, masses):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


def test_lects_with_the_same_reading_get_the_same_evidence():
    log_probs = _log_softmax(np.random.default_rng(3).normal(0.0, 2.0, (12, 5)))
    readings = {
        "north": [(1, 2), (3,), (4, 1)],
        "south": [(1, 2), (3,), (4, 4)],
        "east": [(1, 2), (3,), (4, 1)],
    }
    [site] = site_evidence(log_probs, readings)
    assert site.word == 2
    assert site.readings == ((4, 1), (4, 4))
    assert site.evidence["north"] == site.evidence["east"]
    assert site.evidence["north"] != site.evidence["south"]
    # each evidence is its reading's mass against the mean probability of the two readings
    mean = np.log(np.exp(site.masses).mean())
    assert site.evidence["south"] == pytest.approx(site.masses[1] - mean, abs=1e-12)


def test_a_clip_with_no_site_gives_no_evidence():
    log_probs = _log_softmax(np.zeros((3, 4)))
    assert site_evidence(log_probs, {"a": [(1,), (2, 3)], "b": [(1,), (2, 3)]}) == []


def test_a_transcript_longer_than_the_clip_is_refused():
    # 1 1 needs a blank between the two, so the shortest choice needs 3 + 1 frames
    words = [[(1, 1), (1, 2, 3)], [(2,)]]
    assert min_frames(words) == 4
    log_probs = _log_softmax(np.zeros((3, 4)))
    with pytest.raises(TooFewFrames, match="needs at least 4 frames, the clip has 3") as refusal:
        forward_sum(log_probs, words)
    assert (refusal.value.needed, refusal.value.frames) == (4, 3)
    with pytest.raises(TooFewFrames):
        site_evidence(log_probs, {"a": [(1, 1), (2,)], "b": [(1, 2, 3), (2,)]})
    assert forward_sum(_log_softmax(np.zeros((4, 4))), words).total > -np.inf


@pytest.mark.parametrize(
    "words",
    [[], [[]], [[(1,), ()]], [[(1,), (1,)]], [[(0, 1)]], [[(4,)]]],
)
def test_malformed_transcripts_raise(words):
    with pytest.raises(ValueError):
        forward_sum(np.zeros((5, 4)), words)
