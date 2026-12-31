"""Which group of lects a clip of known text sounds like.

Each lect reads the text. At each site, a word whose readings differ, the CTC forward
sum of :mod:`~speechonnxmetrics.lect_fidelity.ctc` gives every lect its evidence: the
mass of its reading against the mean of the distinct readings there. The evidence of a
group is the mean over its lects. The score of a group is the sum over sites of the
weight of the site class times that evidence, plus a bias of the group. The table in
``speechonnxmetrics/data/lect_identification.json`` holds the weights, the biases, the
held-out AUC of each pair of groups and the provenance of the measurement.

A clip gets no score when the full reading of a lect does not fit in its frames.

A pair of groups gets a verdict only when the lower bound of its held-out AUC is above
the limit of the table. A group gets a clip verdict, the group or not the group, only
when all its pairs get one.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from itertools import combinations
from typing import Any

import numpy as np

from speechonnxmetrics.base import AudioLike
from speechonnxmetrics.lect_fidelity.arabic import SITE_CLASSES, site_class
from speechonnxmetrics.lect_fidelity.backends import ArabicAlignerBackend
from speechonnxmetrics.lect_fidelity.ctc import min_frames, site_evidence
from speechonnxmetrics.lect_fidelity.providers import ArbtokProvider

_TABLE = "lect_identification.json"
NOT_SEPARABLE = "not separable"


class Refusal(ValueError):
    """The clip gets no scores: it has no site, or it is too short for its text."""


@dataclass(frozen=True)
class IdentificationTable:
    """The measured model of one provider and one backend.

    ``lects`` are all the lects that read the text: the lects of the groups and the
    reference lects, which are in no group but add their readings to every site.
    ``pair_auc[a, b]`` is the held-out AUC of the pair with its 95% interval.
    ``thresholds[g]`` is the clip threshold of each group that all its pairs separate.
    """

    provider: str
    backend: str
    lects: tuple[str, ...]
    groups: dict[str, tuple[str, ...]]
    weights: dict[str, float]
    biases: dict[str, float]
    pair_auc: dict[tuple[str, str], tuple[float, float, float]]
    min_auc_lower_bound: float
    thresholds: dict[str, float] = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [g for g in self.deciding if g not in self.thresholds]
        if missing:
            raise ValueError(f"the table has no threshold for {', '.join(missing)}, which all its pairs separate")

    @property
    def deciding(self) -> tuple[str, ...]:
        """The groups that all their pairs separate: only these get a clip verdict."""
        return tuple(g for g in self.groups if all(self.separable(g, h) for h in self.groups if h != g))

    def separable(self, a: str, b: str) -> bool:
        """Whether the lower bound of the held-out AUC of ``a`` and ``b`` is above the
        limit. A pair with no measurement is not separable."""
        auc = self.pair_auc.get((a, b)) or self.pair_auc.get((b, a))
        return auc is not None and auc[1] > self.min_auc_lower_bound

    @classmethod
    def from_dict(cls, entry: dict) -> IdentificationTable:
        return cls(
            provider=entry["provider"],
            backend=entry["backend"],
            lects=tuple(entry["lects"]),
            groups={g: tuple(lects) for g, lects in entry["groups"].items()},
            weights=entry["weights"],
            biases=entry["biases"],
            pair_auc={(p["groups"][0], p["groups"][1]): (p["auc"], *p["auc_95ci"]) for p in entry["pairs"]},
            min_auc_lower_bound=entry["release_rule"]["min_auc_lower_bound"],
            thresholds={g: v["threshold"] for g, v in entry["verdicts"].items()},
            provenance=entry["provenance"],
        )


def shipped_table(provider: str, backend: str) -> IdentificationTable:
    """The shipped table of ``provider`` and ``backend``."""
    tables = json.loads(resources.files("speechonnxmetrics.data").joinpath(_TABLE).read_text(encoding="utf-8"))
    for entry in tables["tables"]:
        if (entry["provider"], entry["backend"]) == (provider, backend):
            return IdentificationTable.from_dict(entry)
    raise KeyError(f"no shipped identification table for provider {provider!r} with backend {backend!r}")


@dataclass(frozen=True)
class IdentifiedSite:
    """A word whose readings differ: its class, the reading of each lect (phones
    separated by spaces), the evidence of each lect, and the evidence of each group,
    the mean over its lects."""

    word: str
    site_class: str
    readings: dict[str, str]
    lect_evidence: dict[str, float]
    evidence: dict[str, float]


@dataclass(frozen=True)
class Identification:
    """The result for one clip.

    ``scores`` holds a score for each group and ``log_odds[a, b]`` the score of ``a``
    minus that of ``b``. ``pairs[a, b]`` names the group that the log-odds favour, or
    ``"not separable"``. ``sites`` come first where the weighted evidence of the groups
    differs most, whatever the sign of the weight. ``verdict`` is a group,
    ``"not <group>"``, ``"none of <group>, <group>"`` or ``None``; ``reason`` says why it
    is ``None``.
    """

    scores: dict[str, float]
    log_odds: dict[tuple[str, str], float]
    pairs: dict[tuple[str, str], str]
    sites: tuple[IdentifiedSite, ...]
    verdict: str | None
    reason: str | None = None


class LectIdentifier:
    """Scores a clip of known text against the groups of a table.

    ``backend`` and ``provider`` default to :class:`ArabicAlignerBackend`, built with
    ``backend_kwargs``, and :class:`ArbtokProvider`. ``table`` defaults to the shipped
    table of the two. Construction loads no model.
    """

    def __init__(
        self,
        backend: ArabicAlignerBackend | None = None,
        *,
        provider: ArbtokProvider | None = None,
        table: IdentificationTable | None = None,
        **backend_kwargs: Any,
    ) -> None:
        self.backend = backend or ArabicAlignerBackend(**backend_kwargs)
        self.provider = provider or ArbtokProvider()
        self.table = table or shipped_table(self.provider.name, self.backend.name)
        self.groups = tuple(self.table.groups)
        if len(self.groups) < 2:
            raise ValueError("an identification table needs two or more groups")
        self.deciding = self.table.deciding

    def score(self, audio: AudioLike, text: str, sr: int | None = None) -> Identification:
        """Score one clip of ``text``."""
        words, readings = self.provider.readings(text, self.table.lects)
        return self.score_readings(self.backend.log_probs(audio, sr), words, readings)

    def score_readings(
        self, log_probs: np.ndarray, words: Sequence[str], readings: Mapping[str, Sequence[str]]
    ) -> Identification:
        """Score one clip from the log-probabilities of the backend and the IPA reading
        of each word in each lect of the table."""
        try:
            sites = self.sites(log_probs, words, readings)
        except Refusal as refusal:
            return Identification({}, {}, {}, (), None, str(refusal))
        totals = {g: dict.fromkeys(SITE_CLASSES, 0.0) for g in self.groups}
        for site in sites:
            for g in self.groups:
                totals[g][site.site_class] += site.evidence[g]
        w = self.table.weights
        scores = {g: sum(w[c] * x for c, x in totals[g].items()) + self.table.biases[g] for g in self.groups}
        log_odds = {(a, b): scores[a] - scores[b] for a, b in combinations(self.groups, 2)}
        pairs = {
            (a, b): (a if d > 0 else b) if self.table.separable(a, b) else NOT_SEPARABLE
            for (a, b), d in log_odds.items()
        }

        def spread(site: IdentifiedSite) -> float:
            return abs(w[site.site_class]) * (max(site.evidence.values()) - min(site.evidence.values()))

        verdict, reason = self._verdict(scores)
        return Identification(scores, log_odds, pairs, tuple(sorted(sites, key=spread, reverse=True)), verdict, reason)

    def sites(
        self, log_probs: np.ndarray, words: Sequence[str], readings: Mapping[str, Sequence[str]]
    ) -> tuple[IdentifiedSite, ...]:
        """The sites of a clip in word order, with the evidence of each group. Raises
        :class:`Refusal` for a clip with no site, and for a clip too short for the full
        reading of a lect, whose evidence would be minus infinity."""
        if not words:
            raise Refusal("no word: the text has no word in the script of the provider")
        ids = {lect: [self.backend.tokenise(w) for w in readings[lect]] for lect in self.table.lects}
        if all(r == ids[self.table.lects[0]] for r in ids.values()):
            raise Refusal("no site: all the lects read every word the same")
        frames = len(log_probs)
        needed, lect = max((min_frames([[w] for w in r]), lect) for lect, r in ids.items())
        if frames < needed:
            raise Refusal(
                f"the clip is too short for its text: the reading of {lect} needs {needed} frames, "
                f"and the clip has {frames}"
            )
        evidence = site_evidence(log_probs, ids)
        symbols = self.backend.symbols
        out = []
        for site in evidence:
            # a reading holds no blank, so every id names a phone
            names = [[str(symbols[i]) for i in r] for r in site.readings]
            out.append(
                IdentifiedSite(
                    word=words[site.word],
                    site_class=site_class(words[site.word], names),
                    readings={lect: " ".join(names[r]) for lect, r in site.reading_of.items()},
                    lect_evidence=site.evidence,
                    evidence={
                        g: float(np.mean([site.evidence[lect] for lect in lects]))
                        for g, lects in self.table.groups.items()
                    },
                )
            )
        return tuple(out)

    def _verdict(self, scores: dict[str, float]) -> tuple[str | None, str | None]:
        if not self.deciding:
            return None, "no group of the table is separable from all the others"
        above = [
            g
            for g in self.deciding
            if scores[g] - max(scores[h] for h in self.groups if h != g) > self.table.thresholds[g]
        ]
        if len(above) > 1:
            return None, f"more than one group is above its threshold: {', '.join(above)}"
        if above:
            return above[0], None
        if len(self.deciding) == 1:
            return f"not {self.deciding[0]}", None
        return f"none of {', '.join(self.deciding)}", None
