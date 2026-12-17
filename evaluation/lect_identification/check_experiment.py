#!/usr/bin/env python
"""Check that the library gives the results of the laboratory measurement.

Usage, from this directory::

    python check_experiment.py clips.jsonl readings.jsonl emissions/ lab-scored.jsonl lab-results.json

The first three arguments are those of ``evidence.py``. ``lab-scored.jsonl`` holds the
laboratory evidence of each clip: ``clip``, ``status`` and, for a scored clip, ``ev``,
the evidence of each lect at each site in word order. ``lab-results.json`` holds the
laboratory AUC of each pair (``E1.V3.pairs``) and the fitted weights
(``E1.V3.fitted``). The script scores every clip with ``LectIdentifier`` and the shipped
table, and prints the differences.
"""
import json
import sys
from pathlib import Path

import numpy as np
from common import GROUP_CODES, PAIRS, emissions, read_jsonl, weighted_auc

from speechonnxmetrics.lect_fidelity.identification import LectIdentifier


def main(clips_path, readings_path, emission_dir, lab_scored_path, lab_results_path):
    identifier = LectIdentifier()
    clips = read_jsonl(clips_path)
    readings = {r["clip"]: r for r in read_jsonl(readings_path)}
    lab = {r["clip"]: r for r in read_jsonl(lab_scored_path)}
    results = json.loads(Path(lab_results_path).read_text(encoding="utf-8"))["E1"]["V3"]

    same_status, largest, compared, test = 0, 0.0, 0, []
    for clip in clips:
        rd, lab_row = readings[clip["clip"]], lab[clip["clip"]]
        log_probs = emissions(emission_dir, clip["clip"])
        result = identifier.score_readings(log_probs, rd["words"], rd["readings"])
        status = "scored" if result.scores else "refused"
        same_status += status == lab_row["status"]
        if status != "scored":
            continue
        sites = identifier.sites(log_probs, rd["words"], rd["readings"])
        for k, site in enumerate(sites):
            for lect, e in site.lect_evidence.items():
                largest = max(largest, abs(e - lab_row["ev"][lect][k]))
                compared += 1
        if clip["part"] == "test":
            test.append((GROUP_CODES.get(clip["group"], clip["group"]), result.log_odds))

    print(f"clips in {len(clips)}; scored {sum(r['status'] == 'scored' for r in lab.values())} and refused "
          f"{sum(r['status'] == 'refused' for r in lab.values())} in the laboratory; same status for {same_status}")
    print(f"site evidence: {compared} values, largest absolute difference {largest:.3e}")
    print(f"{'pair':<20} library  laboratory")
    for a, b in PAIRS:
        d = np.array([lo[a, b] for g, lo in test if g in (a, b)])
        pos = np.array([g == a for g, lo in test if g in (a, b)])
        auc = weighted_auc(d[pos], d[~pos], np.ones(pos.sum()), np.ones((~pos).sum()))
        ref = results["pairs"][f"{_code(a)}-{_code(b)}"][0]
        print(f"{a + '-' + b:<20} {auc:.3f}    {ref:.3f}       {'equal' if round(auc, 3) == round(ref, 3) else 'DIFFERS'}")
    table = json.loads((Path(__file__).resolve().parents[2] / "speechonnxmetrics/data/lect_identification.json")
                       .read_text(encoding="utf-8"))["tables"][0]
    shipped = {tuple(p["groups"]): p["auc_95ci"] for p in table["pairs"]}
    gap = max(abs(x - y) for (a, b), ci in shipped.items() for x, y in zip(ci, results["pairs"][f"{_code(a)}-{_code(b)}"][1:]))
    print(f"95% intervals of the pairs in the table, largest difference from the laboratory: {gap:.3e}")
    fitted = table["provenance"]["fit"]["standardised_weights"]
    print(f"standardised weights, largest difference from the laboratory fit: "
          f"{np.max(np.abs(np.array(fitted) - np.array(results['fitted']['w']))):.3e}")


def _code(name):
    return {v: k for k, v in GROUP_CODES.items()}[name]


if __name__ == "__main__":
    main(*sys.argv[1:6])
