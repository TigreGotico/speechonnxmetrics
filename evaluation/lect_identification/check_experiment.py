#!/usr/bin/env python
"""Check that the library gives the results of the laboratory measurement.

Usage, from this directory::

    python check_experiment.py clips.jsonl readings.jsonl emissions/ lab-scored.jsonl lab-results.json

The first three arguments are those of ``evidence.py``. ``lab-scored.jsonl`` holds the
laboratory evidence of each clip: ``clip``, ``status`` and, for a scored clip, ``ev``,
the evidence of each lect at each site in word order. ``lab-results.json`` holds the
laboratory AUC of each pair (``E1.V3.pairs``) and its fitted weights
(``E1.V3.fitted``), standardised on the fit part.

The check uses the clips that the laboratory scored. It builds a table from the
laboratory weights, with the standardisation folded in, scores the clips with
``LectIdentifier`` and that table, and prints the differences. The shipped table is a
refit on more clips and is not part of this check.

The input files are not published: they hold the transcripts of the corpus and the
outputs of the laboratory code, so the check runs only where those files exist.
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from common import (
    GROUP_CODES,
    NAMES,
    PAIRS,
    emissions,
    features,
    provisional_table,
    read_jsonl,
    standardiser,
    weighted_auc,
)

from speechonnxmetrics.lect_fidelity.arabic import SITE_CLASSES
from speechonnxmetrics.lect_fidelity.identification import LectIdentifier


def laboratory_table(fit_rows, fitted):
    """The provisional table with the laboratory weights, folded with the standardisation
    of the fit part."""
    mu, sd = standardiser(np.stack([features(r) for r in fit_rows]))
    w, b = np.array(fitted["w"]), np.array(fitted["b"])
    return dataclasses.replace(
        provisional_table(),
        weights=dict(zip(SITE_CLASSES, (w / sd).tolist())),
        biases=dict(zip(NAMES, (b - w @ (mu / sd)).tolist())),
    )


def main(clips_path, readings_path, emission_dir, lab_scored_path, lab_results_path):
    clips = read_jsonl(clips_path)
    readings = {r["clip"]: r for r in read_jsonl(readings_path)}
    lab = {r["clip"]: r for r in read_jsonl(lab_scored_path)}
    results = json.loads(Path(lab_results_path).read_text(encoding="utf-8"))["E1"]["V3"]
    reader = LectIdentifier(table=provisional_table())

    rows, largest, compared = [], 0.0, 0
    for clip in clips:
        if lab[clip["clip"]]["status"] != "scored":
            continue
        rd, ev = readings[clip["clip"]], lab[clip["clip"]]["ev"]
        log_probs = emissions(emission_dir, clip["clip"])
        sites = reader.sites(log_probs, rd["words"], rd["readings"])
        for k, site in enumerate(sites):
            for lect, e in site.lect_evidence.items():
                largest = max(largest, abs(e - ev[lect][k]))
                compared += 1
        group = GROUP_CODES.get(clip["group"], clip["group"])
        rows.append({"group": group, "part": clip["part"], "log_probs": log_probs, "rd": rd,
                     "sites": [{"class": s.site_class, "evidence": s.evidence} for s in sites]})

    identifier = LectIdentifier(table=laboratory_table([r for r in rows if r["part"] == "fit"], results["fitted"]))
    test = [(r["group"], identifier.score_readings(r["log_probs"], r["rd"]["words"], r["rd"]["readings"]).log_odds)
            for r in rows if r["part"] == "test"]
    print(f"clips in {len(clips)}; the laboratory scored {len(rows)}; the library scores all of them")
    print(f"site evidence of those clips: {compared} values, largest absolute difference {largest:.3e}")
    print(f"{'pair':<20} library  laboratory")
    for a, b in PAIRS:
        d = np.array([lo[a, b] for g, lo in test if g in (a, b)])
        pos = np.array([g == a for g, lo in test if g in (a, b)])
        auc = weighted_auc(d[pos], d[~pos], np.ones(pos.sum()), np.ones((~pos).sum()))
        ref = results["pairs"][f"{_code(a)}-{_code(b)}"][0]
        print(f"{a + '-' + b:<20} {auc:.3f}    {ref:.3f}       {'equal' if round(auc, 3) == round(ref, 3) else 'DIFFERS'}")


def _code(name):
    return {v: k for k, v in GROUP_CODES.items()}[name]


if __name__ == "__main__":
    main(*sys.argv[1:6])
