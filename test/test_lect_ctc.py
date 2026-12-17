"""The CTC forward sum with alternative readings, against a brute-force sum."""
from __future__ import annotations

import itertools
import pickle

import numpy as np
import pytest

from speechonnxmetrics.lect_fidelity.ctc import (
    TooFewFrames,
    forward_sum,
    min_frames,
    site_evidence,
)

BLANK = 0


def _collapse(labels: tuple[int, ...], blank: int = BLANK) -> tuple[int, ...]:
    """The CTC collapse: merge repeated labels, then drop the blanks."""
    merged = [a for i, a in enumerate(labels) if i == 0 or a != labels[i - 1]]
    return tuple(a for a in merged if a != blank)


def _brute_force(log_probs: np.ndarray, words: list[list[tuple[int, ...]]], blank: int = BLANK):
    """Sum over every frame labelling and every choice of readings: a choice counts
    each labelling that collapses to the concatenation of its readings."""
    frames, symbols = log_probs.shape
    prob_of: dict[tuple[int, ...], float] = {}
    for labels in itertools.product(range(symbols), repeat=frames):
        p = float(np.exp(sum(log_probs[t, a] for t, a in enumerate(labels))))
        key = _collapse(labels, blank)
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


def test_too_few_frames_survives_a_pickle_round_trip():
    copy = pickle.loads(pickle.dumps(TooFewFrames(4, 3)))
    assert (type(copy), copy.needed, copy.frames) == (TooFewFrames, 4, 3)
    assert str(copy) == "the transcript needs at least 4 frames, the clip has 3"


@pytest.mark.parametrize("blank", [-1, 4, 9])
def test_a_blank_outside_the_symbols_raises(blank):
    log_probs = _log_softmax(np.zeros((5, 4)))
    with pytest.raises(ValueError, match="blank"):
        forward_sum(log_probs, [[(1,)]], blank=blank)
    with pytest.raises(ValueError, match="blank"):
        site_evidence(log_probs, {"a": [(1,)], "b": [(2,)]}, blank=blank)


def test_min_frames_counts_equal_symbols_across_a_word_boundary():
    # 1 | 1 needs a blank between the words: 1 _ 1
    assert min_frames([[[1]], [[1]]]) == 3
    # 2 | 1 needs none, so the shortest choice takes 2
    assert min_frames([[(1,), (2,)], [(1,)]]) == 2
    # 1 2 | 2 3 needs one blank, 1 2 | 3 none
    assert min_frames([[(1, 2)], [(2, 3), (3,)]]) == 3
    for words in ([], [[()]], [[()], [(1,)]], [[(1,)], []]):
        with pytest.raises(ValueError, match="no word"):
            min_frames(words)


@pytest.mark.parametrize("blank", [1, 3])
def test_forward_sum_and_evidence_with_a_blank_that_is_not_zero(blank):
    symbols = [s for s in range(4) if s != blank]
    words = [[(symbols[0],)], [(symbols[1],), (symbols[0], symbols[2])]]
    log_probs = _log_softmax(np.random.default_rng(7).normal(0.0, 2.0, (5, 4)))
    total, masses = _brute_force(log_probs, words, blank)
    result = forward_sum(log_probs, words, blank=blank)
    assert result.total == pytest.approx(total, abs=1e-9)
    np.testing.assert_allclose(result.masses[1], masses[1], rtol=0, atol=1e-9)

    readings = {"a": [words[0][0], words[1][0]], "b": [words[0][0], words[1][1]]}
    [site] = site_evidence(log_probs, readings, blank=blank)
    mean = np.log(np.exp(masses[1]).mean())
    assert site.evidence["a"] == pytest.approx(masses[1][0] - mean, abs=1e-9)
    assert site.evidence["b"] == pytest.approx(masses[1][1] - mean, abs=1e-9)


def test_a_reading_that_does_not_fit_has_evidence_of_minus_infinity():
    log_probs = _log_softmax(np.zeros((2, 4)))
    [site] = site_evidence(log_probs, {"short": [(1,)], "long": [(1, 2, 3)]})
    assert site.evidence["long"] == -np.inf and np.isfinite(site.evidence["short"])


def test_two_choices_that_spell_the_same_symbols_count_twice():
    # 1 | 2 3 and 1 2 | 3 both spell 1 2 3; three frames read 1 2 3 with probability ~1
    sure = np.log(np.eye(4)[[1, 2, 3]] * (1 - 3e-9) + 1e-9)
    words = [[(1,), (1, 2)], [(2, 3), (3,)]]
    total, _ = _brute_force(sure, words)
    assert forward_sum(sure, words).total == pytest.approx(total, abs=1e-9)
    assert forward_sum(sure, words).total == pytest.approx(np.log(2), abs=1e-6)


def test_malformed_inputs_raise():
    with pytest.raises(ValueError, match="NaN"):
        forward_sum(np.full((3, 4), np.nan), [[(1,)]])
    with pytest.raises(ValueError, match="one lect or more"):
        site_evidence(np.zeros((3, 4)), {})
