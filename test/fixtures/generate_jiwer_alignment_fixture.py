"""One-off generator for test/fixtures/jiwer_alignment_fixture.json, not part of the test suite.

``cases`` are 200 short pairs over a five-word vocabulary, where many equal-cost
alignments exist. ``long`` is one pair that is long enough for rapidfuzz to split it
before the backtrace, which changes the choice among equal-cost alignments.

Run with jiwer installed (a test oracle only, never a declared dependency):

    uv venv ~/tmp/jiwer-oracle && uv pip install --python ~/tmp/jiwer-oracle/bin/python jiwer==4.0.0
    ~/tmp/jiwer-oracle/bin/python test/fixtures/generate_jiwer_alignment_fixture.py
"""
from __future__ import annotations

import json
import random
from importlib.metadata import version
from pathlib import Path

import jiwer

SEED = 0
LONG_SEED = 5
OUT = Path(__file__).parent / "jiwer_alignment_fixture.json"


def _case(rng: random.Random, vocabulary: str, min_words: int, max_words: int) -> dict:
    ref, hyp = (
        " ".join(rng.choice(vocabulary) for _ in range(rng.randint(min_words, max_words)))
        for _ in range(2)
    )
    words = jiwer.process_words(ref, hyp)
    return {
        "reference": ref,
        "hypothesis": hyp,
        "wer": words.wer,
        "mer": words.mer,
        "wil": words.wil,
        "wip": words.wip,
        "cer": jiwer.cer(ref, hyp),
        # One letter per aligned word: (e)qual, (s)ubstitute, (d)elete, (i)nsert.
        "align": "".join(
            chunk.type[0] * max(chunk.ref_end_idx - chunk.ref_start_idx, chunk.hyp_end_idx - chunk.hyp_start_idx)
            for chunk in words.alignments[0]
        ),
    }


def main() -> None:
    rng = random.Random(SEED)
    fixture = {
        "seed": SEED,
        "long_seed": LONG_SEED,
        "jiwer_version": version("jiwer"),
        "rapidfuzz_version": version("rapidfuzz"),
        "cases": [_case(rng, "abcde", 1, 8) for _ in range(200)],
        # With this seed, the split changes the number of hits.
        "long": _case(random.Random(LONG_SEED), "abc", 2500, 2500),
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"wrote {len(fixture['cases'])} cases and 1 long case to {OUT}")


if __name__ == "__main__":
    main()
