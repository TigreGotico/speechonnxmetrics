#!/usr/bin/env python
"""Write ``distillmos_fixture.json`` with Microsoft's DistillMOS.

The oracle is ``ConvTransformerSQAModel`` of PyPI ``distillmos`` 0.9.1, with the resampling
of its command line (``torchaudio.transforms.Resample``). The publisher does not pin torch;
the JSON names the versions. Run from the repository root in an environment with
``distillmos==0.9.1``, torch and torchaudio::

    python test/fixtures/generate_distillmos_fixture.py
"""
from __future__ import annotations

import json
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torchaudio
from distillmos import ConvTransformerSQAModel

FIXTURES = Path(__file__).parent
AUDIO = FIXTURES / "audio"
SR = 16000
#: each clip is (file, samples): the file from sample 16000 on, repeated or cut to ``samples``
#: at its own rate, ``None`` for the whole file
CLIPS = [
    ("demo/source.wav", None),
    ("demo/reference_aria.wav", None),
    ("demo/reference_sonia.wav", None),
    ("demo/bicodec__aria.wav", None),
    ("lect/pt-PT_2.wav", None),
    ("demo/source.wav", 400),
    ("demo/source.wav", 122879),
    ("demo/source.wav", 122880),
    ("demo/source.wav", 122881),
    ("demo/source.wav", 138881),
    ("demo/source.wav", 480000),
    ("demo/chatterbox__aria.wav", None),
    ("demo/chatterbox__sonia.wav", None),
    ("bicodec_aria.wav", None),
]
#: the rates at which the whole of ``demo/source.wav`` is also given to the model
RATES = [8000, 22050, 24000, 48000]


def read(name: str) -> tuple[np.ndarray, int]:
    with wave.open(str(AUDIO / name), "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768.0, f.getframerate()


def main() -> None:
    torch.set_num_threads(4)
    model = ConvTransformerSQAModel().eval()

    def score(samples: np.ndarray, rate: int) -> float:
        x = torch.from_numpy(np.array(samples))[None]
        if rate != SR:
            x = torchaudio.transforms.Resample(rate, SR)(x)
        with torch.no_grad():
            return model(x).item()

    clips = []
    for name, samples in CLIPS:
        x, rate = read(name)
        if samples:
            x = np.resize(x[SR:], samples)
        clips.append({"file": name, "samples": samples, "rate": rate, "mos": score(x, rate)})
    x, native = read("demo/source.wav")
    for rate in RATES:
        at_rate = torchaudio.functional.resample(torch.from_numpy(np.array(x)), native, rate).numpy()
        clips.append({"file": "demo/source.wav", "samples": None, "rate": rate, "resampled": True, "mos": score(at_rate, rate)})
    out = {
        "versions": {name: version(name) for name in ("distillmos", "xls-r-sqa", "torch", "torchaudio")},
        "clips": clips,
    }
    (FIXTURES / "distillmos_fixture.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
