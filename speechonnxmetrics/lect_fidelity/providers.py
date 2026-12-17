"""Expected phones: the readings a lect licenses for each word of a text.

A provider turns a text and a lect into one :class:`WordPhones` per orthographic word:
the word's alternative readings, best first, and the free variants of the lect's
segments. Site finding and scoring see only this interface, so any phonemiser can
supply the expected side. Two ship here, both over the ``orthography2ipa`` candidate
lattice:

* :class:`Orthography2ipaProvider` (the default) reads the lect spec as it is;
* :class:`TugaphoneProvider` adds ``tugaphone``'s stages for the Portuguese-family
  lects: number verbalisation, sense-based homograph marking and the ``tugalex``
  pronunciation lexicon.

The readings of a word are its reading inside the sentence, with cross-word sandhi, and
its reading in isolation; where a process is optional (European word-final reduced e
before a vowel-initial word, a sandhi voicing) the two differ, and both are licensed. The free
variants are the lect spec's ``allophones`` table. A provider writing a notation other
than IPA names it in :attr:`PhoneProvider.notation`, and scriptconv converts it.
"""
from __future__ import annotations

import abc
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from speechonnxmetrics.lect_fidelity.notation import to_ipa
from speechonnxmetrics.lect_fidelity.phones import canonical, segment

_EXTRA = {
    "orthography2ipa": "speechonnxmetrics[lect]",
    "tugaphone": "speechonnxmetrics[lect-tugaphone]",
    "arbtok": "speechonnxmetrics[lect-arabic]",
}


def _require(module: str):
    try:
        return __import__(module)
    except ImportError as exc:
        raise ImportError(
            f"this expected-phone provider requires {module}: pip install {_EXTRA[module]}"
        ) from exc


@dataclass(frozen=True)
class WordPhones:
    """The expected phones of one word in one lect.

    ``readings`` are alternative segment sequences, best first; ``variants`` maps a
    segment to the segments the lect realises it as freely, itself included, with
    ``""`` standing for no segment.
    """

    word: str
    readings: tuple[tuple[str, ...], ...]
    variants: dict[str, frozenset[str]] = field(default_factory=dict)

    @property
    def primary(self) -> tuple[str, ...]:
        return self.readings[0]


class PhoneProvider(abc.ABC):
    """Text and lect in, the lect's candidate phones per word out."""

    #: the provider's name in :data:`PROVIDERS` and in calibration tables
    name: str
    #: the scriptconv notation the provider writes; ``"ipa"`` needs no conversion
    notation: str = "ipa"

    @abc.abstractmethod
    def candidates(self, text: str, lect: str) -> list[WordPhones]:
        """One :class:`WordPhones` per orthographic word of ``text``, in order."""

    @abc.abstractmethod
    def inventory(self, lect: str) -> frozenset[str]:
        """Every phone the lect may realise, as canonical IPA segments."""

    def _segments(self, phones: str) -> tuple[str, ...]:
        return tuple(segment(to_ipa(phones, self.notation)))


class _LatticeProvider(PhoneProvider):
    """A provider reading an ``orthography2ipa`` engine: sentence and isolated readings
    of each word, and the spec's ``allophones`` as free variants."""

    def __init__(self, *, free_variants: bool = True) -> None:
        self.free_variants = free_variants

    @abc.abstractmethod
    def engine(self, lect: str):
        """The ``orthography2ipa.G2P`` engine for ``lect``."""

    def _variants(self, lect: str) -> dict[str, frozenset[str]]:
        if not self.free_variants:
            return {}
        table = self.engine(lect).spec.allophones or {}
        out: dict[str, frozenset[str]] = {}
        for phone, realisations in table.items():
            if not realisations:
                continue
            key = canonical(to_ipa(phone, self.notation))
            out[key] = frozenset(canonical(to_ipa(r, self.notation)) for r in realisations) | {key}
        return out

    @lru_cache(maxsize=None)
    def inventory(self, lect: str) -> frozenset[str]:
        from orthography2ipa import emission_inventory

        phones = {
            canonical(s) for p in emission_inventory(self.engine(lect).spec) for s in self._segments(p) if s[0].isalpha()
        }
        for realisations in self._variants(lect).values():
            phones |= {v for v in realisations if v}
        return frozenset(phones)

    def candidates(self, text: str, lect: str) -> list[WordPhones]:
        engine = self.engine(lect)
        variants = self._variants(lect)
        out = []
        for word in engine.transcribe_detailed(text).words:
            readings = [self._segments(word.ipa)]
            isolated = self._segments(engine.transcribe_word(word.word))
            if isolated and isolated not in readings:
                readings.append(isolated)
            if readings[0]:
                out.append(WordPhones(word.word, tuple(readings), variants))
        return out


class Orthography2ipaProvider(_LatticeProvider):
    """The ``orthography2ipa`` lect specs as they are."""

    name = "orthography2ipa"

    def engine(self, lect: str):
        return _o2i_engine(lect)


class TugaphoneProvider(_LatticeProvider):
    """``tugaphone``: the ``orthography2ipa`` lattice with number verbalisation,
    homograph marking and the ``tugalex`` lexicon, for 41 Portuguese-family lects."""

    name = "tugaphone"

    def engine(self, lect: str):
        return _tugaphone_engine(lect)


#: Short vowel marks, the dagger alif and the tatweel; the text gets its marks from arbtok.
_MARKS = re.compile("[\u064B-\u065F\u0670\u0640]")
_LATIN_OR_DIGIT = re.compile("[A-Za-z0-9\u0660-\u0669\u06F0-\u06F9]")
_ARABIC_LETTER = re.compile("[\u0621-\u063A\u0641-\u064A\u0671-\u06D3\u0763]")
#: The Arabic presentation forms A and B, without the ornate parentheses U+FD3E and
#: U+FD3F, which are punctuation, and without the byte order mark U+FEFF.
_PRESENTATION_FORM = re.compile("[\uFB50-\uFD3D\uFD40-\uFDFF\uFE70-\uFEFC]")
#: Persian kaf and yeh, written for the Arabic letters.
_PERSIAN = str.maketrans({"\u06A9": "\u0643", "\u06CC": "\u064A"})


def _presentation_form(c: str) -> str:
    # NFKC writes an isolated mark form as a space and the mark: the space must not split a word
    form = unicodedata.normalize("NFKC", c)
    return form.lstrip(" ") if "\uFE70" <= c <= "\uFE7F" else form


def _arabic_words(text: str) -> list[str]:
    """The words of ``text``: runs of letters and marks, with the marks of
    :data:`_MARKS` removed. The text is composed (NFC), invisible format characters
    are deleted (the zero width space separates words), presentation forms become
    letters, and Persian kaf and yeh become the Arabic letters. Raises ``ValueError``
    for a letter or mark that is not Arabic, and for a presentation form with no
    letters."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text.replace("\u200B", " ") if unicodedata.category(c) != "Cf")
    text = "".join(_presentation_form(c) if _PRESENTATION_FORM.match(c) else c for c in text).translate(_PERSIAN)
    if _LATIN_OR_DIGIT.search(text):
        raise ValueError(f"arbtok reads Arabic script only; write numbers as words: {text!r}")
    runs = "".join(c if unicodedata.category(c)[0] in "LM" else " " for c in text)
    words = []
    for word in _MARKS.sub("", runs).split():
        unknown = _ARABIC_LETTER.sub("", word)
        if unknown:
            raise ValueError(f"arbtok reads Arabic letters only: {unknown[0]!r} in {text!r}")
        words.append(word)
    if left := _PRESENTATION_FORM.search(text):
        raise ValueError(f"arbtok reads Arabic letters only: {left.group()!r} in {text!r}")
    return words


class ArbtokProvider(_LatticeProvider):
    """``arbtok``: Standard Arabic and the regional lects of Arabic.

    The text gets its vowel marks once, as Standard Arabic, and then each lect reads
    that one marked sentence. Thus all lects read the same words, and they differ only
    where their rules differ. The text must be in Arabic script, with numbers written as
    words. A word is a run of letters and marks, so punctuation separates words; marks
    already in the text are removed first, and presentation forms become letters."""

    name = "arbtok"

    def engine(self, lect: str):
        return _o2i_engine(_require("arbtok").spec_for_lang(lect))

    def marked(self, text: str) -> tuple[str, ...]:
        """The words of ``text`` with the vowel marks of Standard Arabic."""
        words = _arabic_words(text)
        return _vocalize(" ".join(words)) if words else ()

    def readings(self, text: str, lects: Sequence[str]) -> tuple[tuple[str, ...], dict[str, list[str]]]:
        """The marked words of ``text`` and the IPA reading of each word in each lect.
        Each lect reads the marked sentence; when its reading has a different word
        count, it reads each marked word alone."""
        words = self.marked(text)
        if not words:
            return words, {lect: [] for lect in lects}
        out = {}
        for lect in lects:
            plugin = _arbtok_plugin(lect)
            reading = plugin.transcribe(" ".join(words)).split()
            if len(reading) != len(words):
                reading = ["".join(plugin.transcribe(w).split()) for w in words]
            out[lect] = reading
        return words, out

    def candidates(self, text: str, lect: str) -> list[WordPhones]:
        words, readings = self.readings(text, [lect])
        variants = self._variants(lect)
        return [WordPhones(w, (self._segments(r),), variants) for w, r in zip(words, readings[lect])]


@lru_cache(maxsize=256)
def _vocalize(text: str) -> tuple[str, ...]:
    return tuple(_require("arbtok").vocalize(text, lect="ar").text.split())


@lru_cache(maxsize=None)
def _arbtok_plugin(lect: str):
    _require("arbtok")
    from arbtok.plugin import ArbtokG2PPlugin

    return ArbtokG2PPlugin(lang=lect, diacritize=False)


@lru_cache(maxsize=None)
def _o2i_engine(lect: str):
    return _require("orthography2ipa").G2P(lect)


@lru_cache(maxsize=None)
def _tugaphone_engine(lect: str):
    _require("tugaphone")
    from tugaphone.lattice_core import engine
    from tugaphone.registry import resolve_lect

    return engine(resolve_lect(lect))


PROVIDERS: dict[str, type[PhoneProvider]] = {
    "orthography2ipa": Orthography2ipaProvider,
    "tugaphone": TugaphoneProvider,
    "arbtok": ArbtokProvider,
}
DEFAULT_PROVIDER = "orthography2ipa"


def get_provider(provider: str | PhoneProvider) -> PhoneProvider:
    """A provider instance from its name, or ``provider`` itself."""
    if isinstance(provider, PhoneProvider):
        return provider
    if provider not in PROVIDERS:
        raise KeyError(f"unknown provider {provider!r}. Available: {', '.join(sorted(PROVIDERS))}")
    return PROVIDERS[provider]()
