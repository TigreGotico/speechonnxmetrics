"""Lect-group identification for Arabic: tokeniser, site classes, release rule and verdicts."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics.lect_fidelity import identification
from speechonnxmetrics.lect_fidelity.arabic import SITE_CLASSES, site_class
from speechonnxmetrics.lect_fidelity.backends import ArabicAlignerBackend
from speechonnxmetrics.lect_fidelity.ctc import SiteEvidence
from speechonnxmetrics.lect_fidelity.identification import (
    NOT_SEPARABLE,
    IdentificationTable,
    LectIdentifier,
    shipped_table,
)

BACKEND = ArabicAlignerBackend()
TABLE = shipped_table("arbtok", "arabic_aligner")
# The rows that the tests read, from the dataset TigreGotico/arabic-stem-lexicon (CC BY 4.0)
# at the commit that arbtok pins: key, stem, count, count of the second stem.
STEM_LEXICON = "قال\tقَال\t190185\t3\nكلام\tكَلَام\t14915\t88\nجميل\tجَمِيل\t392\t0\n"
EGYPTIAN = set(TABLE.groups["Egyptian"])


def test_tokeniser_maps_only_where_no_symbol_matches():
    unit = BACKEND.symbols.index
    assert BACKEND.tokenise("kaˈlɛːm") == (unit("k"), unit("a"), unit("ˈ"), unit("l"), unit("eː"), unit("m"))
    assert BACKEND.tokenise("eːe") == (unit("eː"), unit("ɪ"))
    assert BACKEND.tokenise("ɛdˤ") == (unit("a"), unit("dˤ"))
    with pytest.raises(ValueError, match="'ç' at position 1"):
        BACKEND.tokenise("açl")


@pytest.mark.parametrize(
    "word,readings,expected",
    [
        ("قال", ["ˈ q aː l", "ˈ ʔ aː l"], "qaf"),
        ("كلب", ["k a l b", "tʃ a l b"], "kaf"),
        ("جميل", ["d ʒ a m iː l", "ɡ a m iː l"], "jim"),
        ("ثلاثة", ["θ a l aː θ a", "t a l aː t a"], "interdental"),
        ("ضرب", ["dˤ a r a b", "ðˤ a r a b"], "dad_za"),
        ("كلام", ["k a l aː m", "k a l eː m"], "vowel"),
        ("بيت", ["b a j t", "b eː t"], "other_consonant"),
        # q differs, but the word has no qaf
        ("ولد", ["w a l a d", "w a l a q"], "other_consonant"),
    ],
)
def test_site_class(word, readings, expected):
    assert site_class(word, [r.split() for r in readings]) == expected


def test_shipped_table_holds_the_measured_pairs():
    assert {pair: round(auc[0], 2) for pair, auc in TABLE.pair_auc.items()} == {
        ("Egyptian", "Levantine"): 0.96,
        ("Egyptian", "Gulf"): 0.92,
        ("Egyptian", "Maghrebi"): 0.9,
        ("Levantine", "Gulf"): 0.51,
        ("Levantine", "Maghrebi"): 0.54,
        ("Gulf", "Maghrebi"): 0.63,
    }
    assert TABLE.min_auc_lower_bound == 0.6
    provenance = TABLE.provenance
    assert provenance["corpus"]["revision"] and provenance["exposure"]
    assert provenance["counts"]["test"]["Egyptian"] == {"clips": 100, "speakers": 35, "scored": 100, "refused": 0}


def test_docs_table_equals_the_shipped_table():
    page = (Path(__file__).resolve().parents[1] / "docs" / "lect-fidelity.md").read_text(encoding="utf-8")
    for (a, b), (auc, low, high) in TABLE.pair_auc.items():
        verdict = "yes" if TABLE.separable(a, b) else "no: not separable"
        assert f"| {a} | {b} | {auc:.2f} ({low:.2f} to {high:.2f}) | {verdict} |" in page
    data = Path(__file__).resolve().parents[1] / "speechonnxmetrics" / "data" / "lect_identification.json"
    test = json.loads(data.read_text(encoding="utf-8"))["tables"][0]["verdicts"]["Egyptian"]["test"]
    assert f"AUC {test['auc']:.2f} ({test['auc_95ci'][0]:.2f} to {test['auc_95ci'][1]:.2f})" in page
    assert f"sensitivity is {test['sensitivity']:.2f}" in page and f"specificity is {test['specificity']:.2f}" in page


def _log_probs(phones: list[str], frames_each: int = 3) -> np.ndarray:
    """Emissions that read ``phones``: each phone for ``frames_each - 1`` frames with
    probability 0.9, then a blank frame."""
    rows = []
    for p in phones:
        for target in [BACKEND.symbols.index(p)] * (frames_each - 1) + [0]:
            row = np.full(len(BACKEND.symbols), 0.1 / (len(BACKEND.symbols) - 1))
            row[target] = 0.9
            rows.append(np.log(row))
    return np.array(rows)


def _readings(egyptian: list[str], others: list[str]) -> dict[str, list[str]]:
    return {lect: egyptian if lect in EGYPTIAN else others for lect in TABLE.lects}


WORDS = ["جَمِيل", "جِدًّا"]
EGYPTIAN_READING = ["ɡaˈmiːl", "ɡiddan"]
OTHER_READING = ["ʒaˈmiːl", "ʒiddan"]


@pytest.mark.parametrize(
    "spoken,verdict",
    [(["ɡ", "a", "ˈ", "m", "iː", "l", "ɡ", "i", "d", "d", "a", "n"], "Egyptian"),
     (["ʒ", "a", "ˈ", "m", "iː", "l", "ʒ", "i", "d", "d", "a", "n"], "not Egyptian")],
)
def test_verdict_follows_the_sound(spoken, verdict):
    result = LectIdentifier(table=TABLE).score_readings(
        _log_probs(spoken), WORDS, _readings(EGYPTIAN_READING, OTHER_READING)
    )
    assert result.verdict == verdict and result.reason is None
    assert [s.site_class for s in result.sites] == ["jim", "jim"]
    assert result.sites[0].readings["ar-EG"] in {"ɡ a ˈ m iː l", "ɡ i d d a n"}
    # lects with the same reading get the same evidence
    assert len({s.lect_evidence[lect] for s in result.sites[:1] for lect in TABLE.groups["Levantine"]}) == 1
    for pair in [("Levantine", "Gulf"), ("Levantine", "Maghrebi"), ("Gulf", "Maghrebi")]:
        assert result.pairs[pair] == NOT_SEPARABLE
    favoured = "Egyptian" if verdict == "Egyptian" else "Levantine"
    assert result.pairs["Egyptian", "Levantine"] == favoured
    assert result.log_odds["Egyptian", "Gulf"] == pytest.approx(result.scores["Egyptian"] - result.scores["Gulf"])


def test_the_release_rule_comes_from_the_auc_table():
    assert LectIdentifier(table=TABLE).deciding == ("Egyptian",)
    # the same model with Gulf separable from all and Egyptian from none
    pair_auc = {pair: (auc[0], 0.5, 0.9) for pair, auc in TABLE.pair_auc.items()}
    for pair in [("Egyptian", "Gulf"), ("Levantine", "Gulf"), ("Gulf", "Maghrebi")]:
        pair_auc[pair] = (0.9, 0.8, 0.95)
    table = dataclasses.replace(TABLE, pair_auc=pair_auc, thresholds={"Gulf": 0.0})
    identifier = LectIdentifier(table=table)
    assert identifier.deciding == ("Gulf",)
    spoken = ["ʒ", "a", "ˈ", "m", "iː", "l", "ʒ", "i", "d", "d", "a", "n"]
    result = identifier.score_readings(_log_probs(spoken), WORDS, _readings(EGYPTIAN_READING, OTHER_READING))
    assert result.verdict in {"Gulf", "not Gulf"}
    assert result.pairs["Egyptian", "Levantine"] == NOT_SEPARABLE

    none_separable = dataclasses.replace(TABLE, pair_auc={})
    result = LectIdentifier(table=none_separable).score_readings(
        _log_probs(spoken), WORDS, _readings(EGYPTIAN_READING, OTHER_READING)
    )
    assert result.verdict is None and "no group" in result.reason
    assert result.scores and set(result.pairs.values()) == {NOT_SEPARABLE}


def test_a_clip_with_no_site_gives_none_with_the_reason():
    same = {lect: ["ˈqaːl"] for lect in TABLE.lects}
    result = LectIdentifier(table=TABLE).score_readings(_log_probs(["q", "aː", "l"]), ["قَال"], same)
    assert (result.verdict, result.scores, result.sites) == (None, {}, ())
    assert result.reason.startswith("no site")


def test_a_clip_too_short_for_a_lect_reading_gives_none_with_the_reason():
    # ar-EG: 6 phones + 7 phones with one pair "d d" = 14 frames; the other lects need 13
    readings = _readings(EGYPTIAN_READING, OTHER_READING)
    readings["ar-EG"] = ["ɡaˈmiːl", "ɡiddanu"]
    result = LectIdentifier(table=TABLE).score_readings(np.zeros((13, 51)), WORDS, readings)
    assert result.verdict is None and result.scores == {}
    assert result.reason == "the clip is too short for its text: the reading of ar-EG needs 14 frames, and the clip has 13"
    scored = LectIdentifier(table=TABLE).score_readings(np.zeros((14, 51)), WORDS, readings)
    assert scored.scores and all(np.isfinite(list(scored.scores.values())))


# A table worked out by hand. Group A has two lects, so its evidence is their mean.
#   site w0, class qaf (weight 2):              a1 1.0, a2 0.0 -> A 0.5;  B -0.5;  C 0.25
#   site w1, class other_consonant (weight -3): a1 a2 0.25     -> A 0.25; B 0.0;   C -0.5
#   A = 2 * 0.5 - 3 * 0.25 + 0.5 = 0.75;  B = 2 * -0.5 - 3 * 0 - 0.25 = -1.25;  C = 2 * 0.25 - 3 * -0.5 + 0 = 2.0
#   C minus the best other score: 2.0 - 0.75 = 1.25; A: 0.75 - 2.0 = -1.25; B: -1.25 - 2.0 = -3.25
#   spread of a site, |weight| * (max - min): w0 2 * 1.0 = 2.0; w1 3 * 0.75 = 2.25
HAND_EVIDENCE = [
    {"a1": 1.0, "a2": 0.0, "b1": -0.5, "c1": 0.25},
    {"a1": 0.25, "a2": 0.25, "b1": 0.0, "c1": -0.5},
]
HAND_READINGS = {"a1": ["qaːl", "bajt"], "a2": ["ʔaːl", "bajt"], "b1": ["ɡaːl", "beːt"], "c1": ["kaːl", "biːt"]}


def _hand_table(thresholds: dict[str, float]) -> IdentificationTable:
    weights = dict.fromkeys(SITE_CLASSES, 0.0) | {"qaf": 2.0, "other_consonant": -3.0}
    return IdentificationTable(
        provider="arbtok",
        backend="arabic_aligner",
        lects=("a1", "a2", "b1", "c1"),
        groups={"A": ("a1", "a2"), "B": ("b1",), "C": ("c1",)},
        weights=weights,
        biases={"A": 0.5, "B": -0.25, "C": 0.0},
        pair_auc={pair: (0.9, 0.8, 0.95) for pair in [("A", "B"), ("A", "C"), ("B", "C")]},
        min_auc_lower_bound=0.6,
        thresholds=thresholds,
    )


@pytest.fixture
def hand_evidence(monkeypatch):
    def site_evidence(log_probs, ids):
        out = []
        for word, evidence in enumerate(HAND_EVIDENCE):
            readings = sorted({tuple(r[word]) for r in ids.values()})
            reading_of = {lect: readings.index(tuple(r[word])) for lect, r in ids.items()}
            out.append(SiteEvidence(word, readings, reading_of, {}, evidence))
        return out

    monkeypatch.setattr(identification, "site_evidence", site_evidence)
    monkeypatch.setattr(identification, "site_class", lambda word, names: {"w0": "qaf", "w1": "other_consonant"}[word])


@pytest.mark.parametrize(
    "thresholds,verdict,reason",
    [
        # C is exactly at its threshold: not above it
        ({"A": 1.0, "B": 1.0, "C": 1.25}, "none of A, B, C", None),
        ({"A": -2.0, "B": 1.0, "C": 2.0}, "A", None),
        ({"A": -2.0, "B": 1.0, "C": 1.0}, None, "more than one group is above its threshold: A, C"),
    ],
)
def test_scores_and_verdict_of_a_table_worked_out_by_hand(hand_evidence, thresholds, verdict, reason):
    result = LectIdentifier(table=_hand_table(thresholds)).score_readings(
        np.zeros((40, 51)), ["w0", "w1"], HAND_READINGS
    )
    assert result.scores == {"A": 0.75, "B": -1.25, "C": 2.0}
    assert result.log_odds == {("A", "B"): 2.0, ("A", "C"): -1.25, ("B", "C"): -3.25}
    assert result.pairs == {("A", "B"): "A", ("A", "C"): "C", ("B", "C"): "C"}
    assert [s.word for s in result.sites] == ["w1", "w0"]
    assert result.sites[1].evidence == {"A": 0.5, "B": -0.5, "C": 0.25}
    assert (result.verdict, result.reason) == (verdict, reason)


@pytest.mark.parametrize("lower_bound,separable", [(0.6, False), (0.6000001, True)])
def test_a_pair_is_separable_only_above_the_limit(lower_bound, separable):
    table = dataclasses.replace(_hand_table(dict.fromkeys("ABC", 0.0)), pair_auc={("A", "B"): (0.9, lower_bound, 0.95)})
    assert table.min_auc_lower_bound == 0.6
    assert table.separable("A", "B") is separable and table.separable("B", "A") is separable


def test_a_group_that_all_pairs_separate_needs_a_threshold():
    with pytest.raises(ValueError, match="no threshold for C, which all its pairs separate"):
        _hand_table({"A": 1.0, "B": 1.0})


def test_a_text_with_no_word_gives_its_own_reason():
    result = LectIdentifier(table=TABLE).score_readings(
        np.zeros((10, 51)), (), {lect: [] for lect in TABLE.lects}
    )
    assert (result.verdict, result.scores) == (None, {})
    assert result.reason == "no word: the text has no word in the script of the provider"


def test_an_unknown_symbol_raises():
    readings = _readings(["ɡaˈmiːl", "ɡiddan"], ["ʒaˈmiːç", "ʒiddan"])
    with pytest.raises(ValueError, match="'ç'"):
        LectIdentifier(table=TABLE).score_readings(_log_probs(["ɡ"] * 12), WORDS, readings)


@pytest.fixture
def local_stem_lexicon(monkeypatch, tmp_path):
    """arbtok reads ``STEM_LEXICON`` and does not download the dataset."""
    pytest.importorskip("arbtok")
    from arbtok import diacritize, lexicon

    from speechonnxmetrics.lect_fidelity import providers

    def resolve_source(source, revision=None):
        assert source == lexicon.DEFAULT_LEXICON, f"a test must run without the network, and arbtok opens {source}"
        return path

    path = tmp_path / "ar-stems.tsv"
    path.write_text(STEM_LEXICON, encoding="utf-8")
    monkeypatch.setattr(lexicon, "resolve_source", resolve_source)
    monkeypatch.setattr(diacritize, "_BY_LECT", {})  # the diacritizers that hold a loaded lexicon
    providers._vocalize.cache_clear()
    yield
    providers._vocalize.cache_clear()


@pytest.mark.usefixtures("local_stem_lexicon")
def test_arbtok_marks_the_sentence_once_and_each_lect_reads_it():
    from speechonnxmetrics.lect_fidelity.providers import ArbtokProvider

    words, readings = ArbtokProvider().readings("قال الرجل كلام جميل", ["ar", "ar-EG", "aeb-TN"])
    assert words == ("قَال", "الرَّجُل", "كَلَام", "جَمِيل")
    assert readings["ar"] == ["ˈqaːl", "ˈarradʒul", "kaˈlaːm", "dʒaˈmiːl"]
    assert readings["ar-EG"] == ["ˈʔaːl", "ˈirraɡul", "kaˈlaːm", "ɡaˈmiːl"]
    assert readings["aeb-TN"][2] == "kaˈlɛːm"
    with pytest.raises(ValueError, match="numbers as words"):
        ArbtokProvider().readings("قال 3", ["ar"])


@pytest.mark.parametrize(
    "text,words",
    [
        # invisible format characters inside a word are deleted
        ("ق\u200dال", ["قال"]),  # zero width joiner
        ("ق\u200cال", ["قال"]),  # zero width non-joiner
        ("ق\u200eال", ["قال"]),  # left-to-right mark
        ("ق\u200fال", ["قال"]),  # right-to-left mark
        ("ق\u061cال", ["قال"]),  # Arabic letter mark
        ("ق\ufeffال", ["قال"]),  # byte order mark
        ("ق\u00adال", ["قال"]),  # soft hyphen
        ("ق\u2060ال", ["قال"]),  # word joiner
        ("\u202bقال\u202c", ["قال"]),  # right-to-left embedding and pop
        ("\u2067قال\u2069", ["قال"]),  # right-to-left isolate and pop
        ("قال\u200bالرجل", ["قال", "الرجل"]),  # zero width space separates
        # isolated and medial mark forms do not split the word
        ("قﹶال", ["قال"]),
        ("قﹷال", ["قال"]),
        # decomposed text keeps madda and hamza
        ("\u0642\u0631\u0627\u0653\u0646", ["قرآن"]),
        ("\u0633\u0627\u0654\u0644", ["سأل"]),
        # ornate parentheses separate words
        ("﴿قال﴾الرجل", ["قال", "الرجل"]),
        # Persian kaf and yeh
        ("کتاب یوم", ["كتاب", "يوم"]),
        ("ﻻ ﷲ", ["لا", "الله"]),
    ],
)
def test_arabic_words(text, words):
    from speechonnxmetrics.lect_fidelity.providers import _arabic_words

    assert _arabic_words(text) == words


@pytest.mark.usefixtures("local_stem_lexicon")
def test_arbtok_splits_words_at_punctuation_and_reads_presentation_forms():
    from speechonnxmetrics.lect_fidelity.providers import ArbtokProvider

    provider = ArbtokProvider()
    spaced = provider.marked("قال الرجل")
    assert spaced == ("قَال", "الرَّجُل")
    for text in ["قال،الرجل", "قال-الرجل", "«قال» الرجل.", "ﻗﺎﻝ ﺍﻟﺮﺟﻞ"]:
        assert provider.marked(text) == spaced, text
    assert provider.readings("؟!", ["ar"]) == ((), {"ar": []})
    for text, unknown in [("قال ж", "'ж'"), ("قال ﷽", "'﷽'"), ("قال \u066f", "'\u066f'")]:
        with pytest.raises(ValueError, match=unknown):
            provider.marked(text)


@pytest.fixture(scope="module")
def pinned_vocab() -> Path:
    """``phone/vocab.json`` of the pinned revision. The test skips while the model
    repository is private and the machine has no token for it."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import RepositoryNotFoundError

    model = BACKEND.model
    try:
        return Path(hf_hub_download(model.hf_repo, "phone/vocab.json", revision=model.revision))
    except RepositoryNotFoundError:
        pytest.skip(f"{model.hf_repo} is private and this machine has no token for it")


@pytest.mark.models
def test_the_vocabulary_of_the_pinned_model_is_the_backend_inventory(pinned_vocab):
    vocab = json.loads(pinned_vocab.read_text(encoding="utf-8"))
    assert sorted(vocab, key=vocab.get) == ["<blank>", *BACKEND.symbols[1:]]


@pytest.mark.models
def test_the_pinned_model_gives_log_probabilities(pinned_vocab):
    lp = BACKEND.log_probs(np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32), 16000)
    assert lp.shape == (49, 51)
    np.testing.assert_allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-6)
