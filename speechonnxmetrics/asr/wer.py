"""Word/character error-rate metrics via a single Levenshtein alignment.

Pure Python, no dependencies. ``compute()`` runs the alignment once and
derives WER, MER, WIL and WIP from the same substitution/deletion/insertion/
hit counts. ``align()`` exposes the underlying edit-op sequence for callers
that want to render a diff. Reference/hypothesis accept either a single
string or a list of strings (corpus mode); corpus mode aggregates counts
across the whole corpus and derives rates from the totals, it does not
average per-utterance rates.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

from speechonnxmetrics.asr.normalize import Normalizer

Text = str | list[str]


class EmptyReferenceError(ValueError):
    """Raised when the (tokenized) reference is empty — the error rate is undefined."""


@dataclass(frozen=True)
class Op:
    """One edit operation aligning reference[ref_start:ref_end] with hypothesis[hyp_start:hyp_end]."""

    tag: str  # "equal" | "sub" | "del" | "ins"
    ref_start: int
    ref_end: int
    hyp_start: int
    hyp_end: int


@dataclass(frozen=True)
class AsrMetrics:
    """Counts and derived rates from one word-level alignment (single utterance or aggregated corpus)."""

    hits: int
    substitutions: int
    deletions: int
    insertions: int
    ref_length: int
    hyp_length: int
    wer: float
    mer: float
    wil: float
    wip: float


def _as_corpus(value: Text, name: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        if not all(isinstance(item, str) for item in value):
            raise TypeError(f"{name} list must contain only strings")
        return value
    raise TypeError(f"{name} must be a str or a list[str], got {type(value).__name__}")


def _delta_columns(ref: Sequence[str], hyp: Sequence[str]) -> Iterator[tuple[int, int]]:
    """Bit-parallel Levenshtein matrix (Myers/Hyyro), one (vp, vn) pair per hypothesis token.

    Bit i of vp (vn) is set when the distance of ref[:i+1] to the hypothesis so far is one
    more (one less) than the distance of ref[:i].
    """
    matches: dict[str, int] = {}
    for i, token in enumerate(ref):
        matches[token] = matches.get(token, 0) | 1 << i
    mask = (1 << len(ref)) - 1
    vp, vn = mask, 0
    for token in hyp:
        eq = matches.get(token, 0)
        d0 = (((eq & vp) + vp) ^ vp) | eq | vn
        hp = vn | (mask ^ ((d0 | vp) & mask))
        hn = d0 & vp
        hp = (hp << 1) | 1
        hn <<= 1
        vp = (hn | ~(d0 | hp)) & mask
        vn = hp & d0 & mask
        yield vp, vn


def _last_column(ref: Sequence[str], hyp: Sequence[str]) -> list[int]:
    """Distances of every ref[:i] to the whole of hyp."""
    for vp, vn in _delta_columns(ref, hyp):
        pass
    column = [len(hyp)]
    for i in range(len(ref)):
        column.append(column[-1] + (vp >> i & 1) - (vn >> i & 1))
    return column


def _edit_tags(ref: Sequence[str], hyp: Sequence[str], bound: int = sys.maxsize) -> list[str]:
    """One tag per aligned position ("equal", "sub", "del" or "ins"), in reference order.

    Among the alignments of equal cost this picks the one that rapidfuzz, and so jiwer,
    picks: the common prefix and suffix match first, a large problem is split at the middle
    of the hypothesis, and the backtrace takes a deletion before an insertion before a
    match or substitution. ``bound`` is an upper bound on the distance.
    """
    shortest = min(len(ref), len(hyp))
    start = 0
    while start < shortest and ref[start] == hyp[start]:
        start += 1
    end = 0
    while end < shortest - start and ref[-1 - end] == hyp[-1 - end]:
        end += 1
    ref, hyp = ref[start : len(ref) - end], hyp[start : len(hyp) - end]
    n, m = len(ref), len(hyp)

    # The size limits are those of rapidfuzz: they decide which alignment is picked.
    band = min(n, 2 * min(bound, max(n, m)) + 1)
    if n >= 65 and m >= 10 and 2 * band * m // 8 >= 1 << 20:
        half = m // 2
        left = _last_column(ref, hyp[:half])
        right = _last_column(ref[::-1], hyp[half:][::-1])
        cut = min(range(n + 1), key=lambda i: left[i] + right[n - i])
        tags = _edit_tags(ref[:cut], hyp[:half], left[cut]) + _edit_tags(ref[cut:], hyp[half:], right[n - cut])
    else:
        columns = list(_delta_columns(ref, hyp))
        tags = []
        i, j = n, m
        while i and j:
            if columns[j - 1][0] >> (i - 1) & 1:
                tags.append("del")
                i -= 1
                continue
            j -= 1
            if j and columns[j - 1][1] >> (i - 1) & 1:
                tags.append("ins")
            else:
                i -= 1
                tags.append("equal" if ref[i] == hyp[j] else "sub")
        tags += ["del"] * i + ["ins"] * j
        tags.reverse()
    return ["equal"] * start + tags + ["equal"] * end


def _aggregate(
    reference: Text, hypothesis: Text, tokenize: Callable[[str], Sequence[str]], normalizer: Normalizer | None
) -> tuple[int, int, int, int]:
    refs = _as_corpus(reference, "reference")
    hyps = _as_corpus(hypothesis, "hypothesis")
    if isinstance(reference, str) != isinstance(hypothesis, str):
        raise TypeError("reference and hypothesis must both be str or both be list[str]")
    if len(refs) != len(hyps):
        raise ValueError(f"reference and hypothesis corpora must have equal length: {len(refs)} != {len(hyps)}")
    total_hits = total_subs = total_dels = total_inss = 0
    for ref, hyp in zip(refs, hyps):
        ref = normalizer(ref) if normalizer else ref
        hyp = normalizer(hyp) if normalizer else hyp
        ref_tok, hyp_tok = tokenize(ref), tokenize(hyp)
        tags = _edit_tags(ref_tok, hyp_tok)
        total_hits += tags.count("equal")
        total_subs += tags.count("sub")
        total_dels += tags.count("del")
        total_inss += tags.count("ins")
    return total_hits, total_subs, total_dels, total_inss


def compute(reference: Text, hypothesis: Text, normalizer: Normalizer | None = None) -> AsrMetrics:
    """Word-level alignment counts plus WER/MER/WIL/WIP, all derived from one pass."""
    hits, subs, dels, inss = _aggregate(reference, hypothesis, str.split, normalizer)
    ref_length = hits + subs + dels
    if ref_length == 0:
        raise EmptyReferenceError("reference has no words; error rate is undefined")
    hyp_length = hits + subs + inss
    wer_ = (subs + dels + inss) / ref_length
    mer_ = (subs + dels + inss) / (subs + dels + inss + hits)
    wil_ = 1.0 if hyp_length == 0 else 1.0 - (hits / ref_length) * (hits / hyp_length)
    return AsrMetrics(
        hits=hits, substitutions=subs, deletions=dels, insertions=inss,
        ref_length=ref_length, hyp_length=hyp_length,
        wer=wer_, mer=mer_, wil=wil_, wip=1.0 - wil_,
    )


def wer(reference: Text, hypothesis: Text, normalizer: Normalizer | None = None) -> float:
    return compute(reference, hypothesis, normalizer).wer


def mer(reference: Text, hypothesis: Text, normalizer: Normalizer | None = None) -> float:
    return compute(reference, hypothesis, normalizer).mer


def wil(reference: Text, hypothesis: Text, normalizer: Normalizer | None = None) -> float:
    return compute(reference, hypothesis, normalizer).wil


def wip(reference: Text, hypothesis: Text, normalizer: Normalizer | None = None) -> float:
    return compute(reference, hypothesis, normalizer).wip


def cer(reference: Text, hypothesis: Text, normalizer: Normalizer | None = None) -> float:
    """Character error rate: (S+D+I)/N over characters instead of words."""
    hits, subs, dels, inss = _aggregate(reference, hypothesis, list, normalizer)
    ref_length = hits + subs + dels
    if ref_length == 0:
        raise EmptyReferenceError("reference has no characters; error rate is undefined")
    return (subs + dels + inss) / ref_length


def align(reference: str, hypothesis: str, normalizer: Normalizer | None = None) -> list[Op]:
    """Word-level edit-op sequence aligning reference to hypothesis, in reference order."""
    ref = normalizer(reference) if normalizer else reference
    hyp = normalizer(hypothesis) if normalizer else hypothesis
    ref_tok, hyp_tok = ref.split(), hyp.split()
    ops: list[Op] = []
    i = j = 0
    for tag in _edit_tags(ref_tok, hyp_tok):
        next_i, next_j = i + (tag != "ins"), j + (tag != "del")
        ops.append(Op(tag, i, next_i, j, next_j))
        i, j = next_i, next_j
    return ops
