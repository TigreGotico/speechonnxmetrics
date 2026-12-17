#!/usr/bin/env python
"""The site evidence of every clip, from saved log-probabilities and lect readings.

Usage, from this directory::

    python evidence.py clips.jsonl readings.jsonl emissions/ evidence.jsonl

``clips.jsonl`` has one row per clip: ``clip`` (its id), ``group``, ``part`` (``fit`` or
``test``) and ``speaker``. ``readings.jsonl`` is the output of ``readings.py``.
``emissions/`` holds the log-probabilities of the backend for each clip, ``(frames,
51)``, as ``<clip id>.npy`` (see ``common.emissions``). Each output row is the clip row
with ``status`` (``scored`` or ``refused``), the ``reason`` of a refusal, and the
``sites`` with their class and the evidence of each lect and each group.
"""
import collections
import json
import sys

from common import GROUP_CODES, emissions, provisional_table, read_jsonl

from speechonnxmetrics.lect_fidelity.identification import LectIdentifier, Refusal


def main(clips_path, readings_path, emission_dir, out_path):
    identifier = LectIdentifier(table=provisional_table())
    readings = {r["clip"]: r for r in read_jsonl(readings_path)}
    clips = read_jsonl(clips_path)
    with open(out_path, "w", encoding="utf-8") as out:
        for clip in clips:
            row = {k: clip[k] for k in ("clip", "group", "part", "speaker")}
            row["group"] = GROUP_CODES.get(row["group"], row["group"])
            rd = readings[clip["clip"]]
            try:
                sites = identifier.sites(emissions(emission_dir, clip["clip"]), rd["words"], rd["readings"])
                row["status"] = "scored"
                row["sites"] = [
                    {"word": s.word, "class": s.site_class, "lect_evidence": s.lect_evidence, "evidence": s.evidence}
                    for s in sites
                ]
            except Refusal as refusal:
                row["status"], row["reason"] = "refused", str(refusal)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    status = collections.Counter(row["status"] for row in read_jsonl(out_path))
    print(f"clips in {len(clips)}, rows out {sum(status.values())}, {dict(status)}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
