#!/usr/bin/env python
"""Compare ``LectIdentifier.score()`` on audio with the result from saved log-probabilities.

Usage, from this directory (needs ``soundfile`` and ``soxr``)::

    python audio_parity.py clips.json readings.jsonl emissions/ parity.json

``clips.json`` is a list of ``{"clip", "path", "text"}``: the audio file and the
transcript of each clip. ``readings.jsonl`` and ``emissions/`` are those of
``evidence.py``; the saved log-probabilities come from audio resampled to 16 kHz with
soxr. For each clip the script gives the largest difference of the group scores and the
verdicts of three paths: the saved log-probabilities, ``score()`` (the package
resampler), and the ONNX model on audio resampled with soxr.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from common import emissions, read_jsonl

from speechonnxmetrics.lect_fidelity import LectIdentifier


def main(clips_path, readings_path, emission_dir, out_path):
    clips = json.loads(Path(clips_path).read_text(encoding="utf-8"))
    readings = {r["clip"]: r for r in read_jsonl(readings_path)}
    identifier = LectIdentifier()
    rows = []
    for c in clips:
        rd = readings[c["clip"]]
        saved = identifier.score_readings(emissions(emission_dir, c["clip"]), rd["words"], rd["readings"])
        package = identifier.score(c["path"], c["text"])
        wav, sr = sf.read(c["path"], dtype="float32", always_2d=True)
        lp = identifier.backend.log_probs(soxr.resample(wav.mean(axis=1), sr, 16000), 16000)
        with_soxr = identifier.score_readings(lp, rd["words"], rd["readings"])
        rows.append({
            "clip": c["clip"],
            "score_diff_package": max(abs(package.scores[g] - saved.scores[g]) for g in saved.scores),
            "score_diff_soxr": max(abs(with_soxr.scores[g] - saved.scores[g]) for g in saved.scores),
            "verdicts": [saved.verdict, package.verdict, with_soxr.verdict],
        })
    with open(out_path, "w", encoding="utf-8") as out:
        json.dump(rows, out, indent=1, ensure_ascii=False)
    print(f"clips in {len(clips)}, rows out {len(rows)}")
    for key in ("score_diff_soxr", "score_diff_package"):
        v = [r[key] for r in rows]
        print(f"{key}: largest {max(v):.4f}, median {np.median(v):.4f}")
    print("same verdict as the saved path: package", sum(r["verdicts"][0] == r["verdicts"][1] for r in rows),
          "soxr", sum(r["verdicts"][0] == r["verdicts"][2] for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:5])
