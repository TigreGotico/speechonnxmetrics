"""WER, MER, WIL, WIP and CER against jiwer values for pairs with many equal-cost alignments."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from speechonnxmetrics import asr

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "jiwer_alignment_fixture.json").read_text())


def _mismatches(cases):
    bad = []
    for case in cases:
        ref, hyp = case["reference"], case["hypothesis"]
        for name in ("wer", "mer", "wil", "wip", "cer"):
            got = getattr(asr, name)(ref, hyp)
            if got != pytest.approx(case[name], abs=1e-9):
                bad.append((ref[:40], hyp[:40], name, got, case[name]))
    return bad


def test_mer_wil_wip_match_jiwer_fixture():
    assert len(FIXTURE["cases"]) == 200
    assert _mismatches(FIXTURE["cases"]) == []


@pytest.mark.parametrize("case", FIXTURE["cases"] + [FIXTURE["long"]], ids=[*map(str, range(200)), "long"])
def test_align_matches_jiwer_alignment(case):
    ref, hyp = case["reference"], case["hypothesis"]
    ops = asr.align(ref, hyp)
    assert "".join(op.tag[0] for op in ops) == case["align"]
    counts = asr.compute(ref, hyp)
    assert [case["align"].count(t) for t in "esdi"] == [
        counts.hits, counts.substitutions, counts.deletions, counts.insertions
    ]


def test_long_pair_matches_jiwer():
    assert _mismatches([FIXTURE["long"]]) == []
