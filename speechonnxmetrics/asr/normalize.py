"""Text normalizers applied before ASR scoring.

Every function is a pure ``str -> str`` transform. ``Normalizer`` chains a
configurable sequence of them; ``BASIC`` and ``STRICT`` are ready-made
presets. Scoring functions in :mod:`speechonnxmetrics.asr.wer` never
normalize on their own — callers opt in explicitly via ``normalizer=``.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

_WHITESPACE_RE = re.compile(r"\s+")
_LEGACY_DISALLOWED_RE = re.compile(r"[^a-z' ]")
# A curly quote inside a word. ``\w`` does not match a combining accent (U+0300-U+036F).
_CURLY_APOSTROPHE_RE = re.compile(r"(?<=[\w\u0300-\u036f])[\u2018\u2019](?=\w)")

_CONTRACTIONS = {
    "won't": "will not", "can't": "cannot", "shan't": "shall not",
    "n't": " not", "'re": " are", "'s": " is", "'d": " would",
    "'ll": " will", "'ve": " have", "'m": " am",
}
# A Latin letter or a combining accent after the match means that the quote opens a word. ``\b`` would
# also stop "it's" before a CJK letter. Without re.ASCII, IGNORECASE matches U+017F as "s".
_CONTRACTIONS_RE = re.compile(
    rf"(?:{'|'.join(re.escape(k) for k in _CONTRACTIONS)})(?![a-z\u00c0-\u024f\u0300-\u036f\u1e00-\u1eff])",
    re.IGNORECASE | re.ASCII,
)

_FILLER_WORDS = {"um", "uh", "er", "ah", "hmm", "mhm", "uhh", "umm"}


def lowercase(text: str) -> str:
    return text.lower()


def normalize_apostrophes(text: str) -> str:
    """Replace a curly apostrophe inside a word with ``'``. Quotation marks stay."""
    return _CURLY_APOSTROPHE_RE.sub("'", text)


def compose_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def strip_punctuation(text: str) -> str:
    return "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def remove_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def expand_contractions(text: str) -> str:
    return _CONTRACTIONS_RE.sub(lambda m: _CONTRACTIONS[m.group(0).lower()], text)


def strip_filler_words(text: str) -> str:
    return " ".join(w for w in text.split() if w.lower() not in _FILLER_WORDS)


def strip_non_legacy_chars(text: str) -> str:
    """Replace every character outside ``[a-z' ]`` with a space (legacy tokenizer behavior)."""
    return _LEGACY_DISALLOWED_RE.sub(" ", text)


@dataclass(frozen=True)
class Normalizer:
    """Chains normalizer callables in order, left to right."""

    steps: tuple[Callable[[str], str], ...]

    def __call__(self, text: str) -> str:
        for step in self.steps:
            text = step(text)
        return text


# Lowercase first: some letters (U+01F0) have a composed form only in lowercase.
BASIC = Normalizer((lowercase, compose_unicode, collapse_whitespace))
STRICT = Normalizer((
    normalize_apostrophes,
    lowercase,
    expand_contractions,
    remove_diacritics,
    strip_punctuation,
    collapse_whitespace,
))
#: STRICT plus removal of the English fillers um, uh, er, ah, hmm, mhm, uhh and umm.
#: Other languages use these words with a meaning (German "um" is "around").
STRICT_EN = Normalizer((
    normalize_apostrophes,
    lowercase,
    expand_contractions,
    remove_diacritics,
    strip_punctuation,
    strip_filler_words,
    collapse_whitespace,
))
#: Reproduces the tokenizer baked into ``voiceclonnx/demo/verify_demos.py``,
#: ``tests/test_bicodec.py`` and ``tests/test_facodec.py``:
#: ``re.sub(r"[^a-z' ]", " ", text.lower()).split()``. Kept so migrating those
#: call sites onto :func:`speechonnxmetrics.asr.wer.wer` is provably
#: value-preserving. Not recommended for new code: it discards every
#: non-ASCII character (accented Latin, Arabic, etc.) by replacing it with a
#: space instead of transliterating or normalizing it, silently destroying
#: non-English input.
LEGACY = Normalizer((lowercase, strip_non_legacy_chars, collapse_whitespace))
