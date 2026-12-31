"""The site classes of Arabic lects.

A site is a word whose readings differ between the lects. Its class names the sound
that makes the difference, from the letters of the word and the consonants where the
readings differ. Vowels and the stress mark are removed before the consonants are
compared, so a word whose readings differ only in vowels is of class ``vowel``.
"""
from __future__ import annotations

import difflib
from collections.abc import Sequence
from itertools import combinations

SITE_CLASSES = ("qaf", "kaf", "jim", "interdental", "dad_za", "vowel", "other_consonant")

_VOWELS = frozenset({"a", "aː", "eː", "i", "iː", "oː", "u", "uː", "ɑ", "ɑː", "ɪ", "ɪː", "ʊ", "ʊː", "ə", "ˈ"})
#: class, letters of the word (one must be there), consonants that differ (one must differ)
_RULES = (
    ("qaf", "ق", {"q"}),
    ("kaf", "ك", {"k"}),
    ("jim", "ج", {"ʒ", "ɡ", "j", "d"}),
    ("interdental", "ثذ", {"θ", "ð", "t", "d", "s", "z"}),
    ("dad_za", "ضظ", {"dˤ", "ðˤ", "d", "z", "ð"}),
)


def site_class(word: str, readings: Sequence[Sequence[str]]) -> str:
    """The class of a site: ``word`` in Arabic script, ``readings`` its distinct
    readings, each a sequence of phone symbols."""
    consonants = [[p for p in r if p not in _VOWELS] for r in readings]
    if all(c == consonants[0] for c in consonants):
        return "vowel"
    differ: set[str] = set()
    for a, b in combinations(consonants, 2):
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op != "equal":
                differ.update(a[i1:i2], b[j1:j2])
    for name, letters, sounds in _RULES:
        if any(ch in word for ch in letters) and differ & sounds:
            return name
    return "other_consonant"
