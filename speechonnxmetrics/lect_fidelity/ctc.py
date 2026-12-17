"""The CTC forward sum over a transcript with alternative readings at some words.

A transcript is a sequence of words, and each word has one or more distinct readings,
each a sequence of symbol ids of the acoustic model. The words in sequence, with one
branch for each reading, make one CTC graph: a blank may come before, between and after
the symbols, a symbol may repeat over frames, and two equal symbols in sequence need a
blank between them.

One forward and one backward pass over this graph give the total log-probability of the
emissions, summed over every reading of every word, and the log mass of each reading:
the summed probability of the paths that go through it. All readings of a word are
scored on the same frames, so their masses compare one reading with another directly.

:func:`site_evidence` turns the masses into evidence for each lect at each word where
the readings of the lects differ.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

Reading = tuple[int, ...]


class TooFewFrames(ValueError):
    """The transcript needs more frames than the clip has. The two counts are the
    arguments, so the exception survives a pickle round trip between processes."""

    def __init__(self, needed: int, frames: int) -> None:
        super().__init__(needed, frames)

    @property
    def needed(self) -> int:
        return self.args[0]

    @property
    def frames(self) -> int:
        return self.args[1]

    def __str__(self) -> str:
        return f"the transcript needs at least {self.needed} frames, the clip has {self.frames}"


@dataclass(frozen=True)
class ForwardSum:
    """``total`` is the log of the summed probability over all pairs of a choice of
    readings and a frame labelling that spells it. Two choices that spell the same
    symbols count twice, so ``total`` can be above 0.

    ``masses[i][r]`` is the log mass of reading ``r`` of word ``i``; the masses of the
    readings of one word sum to ``total`` in probability. A reading that does not fit in
    the frames has a mass of minus infinity when another reading of the word fits."""

    total: float
    masses: tuple[np.ndarray, ...]


def min_frames(words: Sequence[Sequence[Sequence[int]]]) -> int:
    """The fewest frames that the shortest choice of readings needs: one for each
    symbol, and one more for each pair of equal symbols in sequence, also across a word
    boundary."""
    if not words or not all(words) or not all(r for readings in words for r in readings):
        raise ValueError("the transcript has no word, or a word has no reading or an empty reading")

    def cost(r: Reading) -> int:
        return len(r) + sum(a == b for a, b in pairwise(r))

    best = {r: cost(r) for r in map(tuple, words[0])}
    for readings in words[1:]:
        best = {r: cost(r) + min(n + (p[-1] == r[0]) for p, n in best.items()) for r in map(tuple, readings)}
    return min(best.values())


def _check_log_probs(log_probs: np.ndarray, blank: int) -> np.ndarray:
    log_probs = np.asarray(log_probs, dtype=np.float64)
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must be (frames, symbols), got shape {log_probs.shape}")
    if np.isnan(log_probs).any():
        raise ValueError("log_probs holds NaN")
    if not 0 <= blank < log_probs.shape[1]:
        raise ValueError(f"blank {blank} is outside the {log_probs.shape[1]} symbols")
    return log_probs


def _check(words: Sequence[Sequence[Sequence[int]]], n_symbols: int, blank: int) -> list[list[Reading]]:
    if not words:
        raise ValueError("the transcript has no word")
    out = []
    for i, readings in enumerate(words):
        readings = [tuple(int(s) for s in r) for r in readings]
        if not readings or any(not r for r in readings):
            raise ValueError(f"word {i} has no reading or an empty reading")
        if len(set(readings)) != len(readings):
            raise ValueError(f"word {i} has the same reading twice")
        if any(s == blank or not 0 <= s < n_symbols for r in readings for s in r):
            raise ValueError(f"word {i} has a symbol id that is the blank or outside the {n_symbols} symbols")
        out.append(readings)
    return out


class _Graph:
    """The CTC states of the transcript. State 0 is the leading blank; symbol ``k`` of
    the concatenated branches has state ``2k + 1``, and the blank after it ``2k + 2``."""

    def __init__(self, words: list[list[Reading]], blank: int) -> None:
        labels: list[int] = []
        # previous symbols of each symbol; -1 is the start of the transcript
        previous: list[list[int]] = []
        self.entries: list[list[int]] = []  # word -> state of the first symbol of each reading
        ends = [-1]
        for readings in words:
            firsts, new_ends = [], []
            for reading in readings:
                before = ends
                for symbol in reading:
                    labels.append(symbol)
                    previous.append(before)
                    before = [len(labels) - 1]
                firsts.append(2 * (len(labels) - len(reading)) + 1)
                new_ends += before
            self.entries.append(firsts)
            ends = new_ends

        n = 2 * len(labels) + 1
        preds: list[list[int]] = [[0]]
        for k, symbol in enumerate(labels):
            p = [2 * k + 1]
            for q in previous[k]:
                if q < 0:
                    p.append(0)
                else:
                    p.append(2 * q + 2)
                    if labels[q] != symbol:
                        p.append(2 * q + 1)
            preds.append(p)
            preds.append([2 * k + 2, 2 * k + 1])

        self.size = n
        self.labels = np.full(n, blank)
        self.labels[1::2] = labels
        self.initial = np.zeros(n, dtype=bool)
        self.initial[[0, *self.entries[0]]] = True
        self.final = np.zeros(n, dtype=bool)
        self.final[[2 * k + 1 for k in ends] + [2 * k + 2 for k in ends]] = True
        self.preds = preds
        succs: list[list[int]] = [[] for _ in range(n)]
        for s, p in enumerate(preds):
            for q in p:
                succs[q].append(s)
        self.pred_index = _padded(preds, n)
        self.succ_index = _padded(succs, n)


def _padded(rows: list[list[int]], sentinel: int) -> np.ndarray:
    """``rows`` as one index matrix; short rows are filled with ``sentinel``, the index
    of a column that holds minus infinity."""
    out = np.full((len(rows), max(map(len, rows))), sentinel)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m[~np.isfinite(m)] = 0.0
    with np.errstate(divide="ignore"):
        return np.log(np.sum(np.exp(x - m), axis=axis)) + np.squeeze(m, axis=axis)


def forward_sum(log_probs: np.ndarray, words: Sequence[Sequence[Sequence[int]]], blank: int = 0) -> ForwardSum:
    """The CTC forward sum of ``log_probs`` over ``words``.

    ``log_probs`` holds the log-probabilities of the acoustic model, ``(frames,
    symbols)``. ``words[i]`` is the list of the distinct readings of word ``i``, each a
    sequence of symbol ids; a word with one reading has no alternative. A reading that
    does not fit in the frames gets a mass of minus infinity when another reading of the
    same word fits.

    Raises :class:`TooFewFrames` when no choice of readings fits in the frames, and
    ``ValueError`` when the emissions give every choice zero probability, or for a
    malformed input: a blank outside the symbols, NaN, or a bad reading.
    """
    log_probs = _check_log_probs(log_probs, blank)
    frames = log_probs.shape[0]
    checked = _check(words, log_probs.shape[1], blank)
    needed = min_frames(checked)
    if frames < needed:
        raise TooFewFrames(needed, frames)

    g = _Graph(checked, blank)
    n = g.size
    e = log_probs[:, g.labels]
    # one more column, always minus infinity, for the padding of the index matrices
    alpha = np.full((frames, n + 1), -np.inf)
    alpha[0, :n] = np.where(g.initial, e[0], -np.inf)
    for t in range(1, frames):
        alpha[t, :n] = _logsumexp(alpha[t - 1, g.pred_index], axis=1) + e[t]
    total = float(_logsumexp(alpha[-1, :n][g.final], axis=0))
    if total == -np.inf:
        raise ValueError("the emissions give every reading of the transcript zero probability")

    sites = [i for i, firsts in enumerate(g.entries) if len(firsts) > 1]
    masses = [np.array([total]) for _ in checked]
    if sites:
        beta = np.full((frames, n + 1), -np.inf)
        beta[-1, :n] = np.where(g.final, 0.0, -np.inf)
        after = np.full(n + 1, -np.inf)
        for t in range(frames - 2, -1, -1):
            after[:n] = e[t + 1] + beta[t + 1, :n]
            beta[t, :n] = _logsumexp(after[g.succ_index], axis=1)
        for i in sites:
            masses[i] = np.array([_entry_mass(s, g, alpha, beta, e) for s in g.entries[i]])
    return ForwardSum(total, tuple(masses))


def _entry_mass(s: int, g: _Graph, alpha: np.ndarray, beta: np.ndarray, e: np.ndarray) -> float:
    """The log mass of the paths that enter state ``s``; each path enters the first
    symbol of a reading once."""
    into = [q for q in g.preds[s] if q != s]
    entry = np.full(len(e), -np.inf)
    entry[1:] = _logsumexp(alpha[:-1, into], axis=1) + e[1:, s]
    if g.initial[s]:
        entry[0] = e[0, s]
    return float(_logsumexp(entry + beta[:, s], axis=0))


@dataclass(frozen=True)
class SiteEvidence:
    """One word whose readings differ between the lects.

    ``readings`` are the distinct readings, ``reading_of`` gives the index of the
    reading of each lect, and ``masses`` the log mass of each reading. ``evidence``
    gives each lect the mass of its reading minus the log of the mean probability of
    the distinct readings, so lects with the same reading get the same evidence. A
    reading that does not fit in the frames, while another one fits, has a mass and an
    evidence of minus infinity."""

    word: int
    readings: tuple[Reading, ...]
    reading_of: dict[str, int]
    masses: np.ndarray
    evidence: dict[str, float]


def site_evidence(
    log_probs: np.ndarray, readings: Mapping[str, Sequence[Sequence[int]]], blank: int = 0
) -> list[SiteEvidence]:
    """The evidence for each lect at each site of a clip.

    ``readings[lect][i]`` is the reading of word ``i`` in ``lect`` as symbol ids. A site
    is a word whose readings are not all equal; at every other word all lects share one
    reading. Each site holds the union of the readings of the lects, so the evidence at
    one site assumes no lect at the others. A clip with no site gives an empty list and
    runs no forward sum. Raises :class:`TooFewFrames` as :func:`forward_sum` does.
    """
    log_probs = _check_log_probs(log_probs, blank)
    lects = list(readings)
    if not lects:
        raise ValueError("site_evidence needs the readings of one lect or more")
    counts = {len(readings[lect]) for lect in lects}
    if len(counts) != 1:
        raise ValueError(f"the lects have different word counts: {sorted(counts)}")
    words: list[list[Reading]] = []
    reading_of: list[dict[str, int]] = []
    for i in range(counts.pop()):
        distinct: list[Reading] = []
        which = {}
        for lect in lects:
            r = tuple(int(s) for s in readings[lect][i])
            if r not in distinct:
                distinct.append(r)
            which[lect] = distinct.index(r)
        words.append(distinct)
        reading_of.append(which)
    if all(len(w) == 1 for w in words):
        return []

    masses = forward_sum(log_probs, words, blank).masses
    out = []
    for i, distinct in enumerate(words):
        if len(distinct) == 1:
            continue
        m = masses[i]
        reference = float(_logsumexp(m, axis=0)) - np.log(len(m))
        evidence = {lect: float(m[r] - reference) for lect, r in reading_of[i].items()}
        out.append(SiteEvidence(i, tuple(distinct), reading_of[i], m, evidence))
    return out
