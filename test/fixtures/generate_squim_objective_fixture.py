#!/usr/bin/env python
"""Write ``squim_objective_fixture.json`` with torchaudio's SQUIM objective.

The oracle is ``torchaudio.pipelines.SQUIM_OBJECTIVE`` with ``torchaudio.functional.resample``,
as torchaudio's example does. The JSON names the versions. Run from the repository root in an
environment with torch and torchaudio 2.11::

    python test/fixtures/generate_squim_objective_fixture.py
"""
from __future__ import annotations

import json
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torchaudio

FIXTURES = Path(__file__).parent
AUDIO = FIXTURES / "audio"
SR = 16000
#: numbers of encoder frames around the chunks of the model (71 frames, hop 35)
FRAMES = [1, 2, 34, 35, 36, 37, 70, 71, 72, 105, 106, 107, 141, 142, 143, 177, 178, 213, 214, 500]
#: each clip is (file, samples): the file from sample 16000 on, repeated or cut to
#: ``samples``, or ``None`` for the whole file
CLIPS = [
    ("demo/source.wav", None),
    ("demo/reference_aria.wav", None),
    ("demo/reference_sonia.wav", None),
    ("demo/bicodec__aria.wav", None),
    ("lect/pt-PT_2.wav", None),
    # the first and the last length in samples that give each number of frames
    *[("demo/source.wav", 64 + 32 * (t - 1) + extra) for t in FRAMES for extra in (0, 31)],
    ("demo/source.wav", 160000),
    ("demo/chatterbox__aria.wav", None),
    ("bicodec_aria.wav", None),
]
#: the rates at which the whole of ``demo/source.wav`` is also given to the model
RATES = [8000, 22050, 24000, 48000]


def read(name: str) -> tuple[np.ndarray, int]:
    with wave.open(str(AUDIO / name), "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768.0, f.getframerate()


def main() -> None:
    torch.set_num_threads(2)
    model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval()

    def score(samples: np.ndarray, rate: int) -> dict[str, float]:
        x = torch.from_numpy(np.array(samples))[None]
        if rate != SR:
            x = torchaudio.functional.resample(x, rate, SR)
        with torch.no_grad():
            return dict(zip(("stoi", "pesq", "si_sdr"), (t.item() for t in model(x))))

    clips = []
    for name, samples in CLIPS:
        x, rate = read(name)
        if samples:
            x = np.resize(x[SR:], samples)
        clips.append({"file": name, "samples": samples, "rate": rate, "scores": score(x, rate)})
    x, native = read("demo/source.wav")
    for rate in RATES:
        at_rate = torchaudio.functional.resample(torch.from_numpy(np.array(x)), native, rate).numpy()
        clips.append({"file": "demo/source.wav", "samples": None, "rate": rate, "resampled": True, "scores": score(at_rate, rate)})
    out = {"versions": {name: version(name) for name in ("torch", "torchaudio")}, "clips": clips}
    (FIXTURES / "squim_objective_fixture.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
