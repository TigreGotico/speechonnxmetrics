#!/usr/bin/env python
"""The reading of every transcript in every lect of the groups, with the arbtok provider.

Usage, from this directory::

    python readings.py transcripts.jsonl readings.jsonl

``transcripts.jsonl`` has one row per clip with ``clip`` and ``text``. Each output row
has ``clip``, ``words`` (the words with the vowel marks of Standard Arabic) and
``readings``, the IPA reading of each word in each lect.
"""
import json
import sys

from common import LECTS, read_jsonl

from speechonnxmetrics.lect_fidelity.providers import ArbtokProvider


def main(transcripts_path, out_path):
    provider = ArbtokProvider()
    rows = read_jsonl(transcripts_path)
    with open(out_path, "w", encoding="utf-8") as out:
        for row in rows:
            words, readings = provider.readings(row["text"], LECTS)
            out.write(json.dumps({"clip": row["clip"], "words": list(words), "readings": readings}, ensure_ascii=False) + "\n")
    print(f"transcripts in {len(rows)}, rows out {len(rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
