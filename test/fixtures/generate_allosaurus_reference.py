"""Write ``allosaurus_features_reference.npz`` and ``allosaurus_reference.json`` with the
unmodified ``allosaurus`` package: its audio reader, its resample, its MFCC frontend and its
``uni2005`` model, on the lect clips. The dither setting of the model has no effect: its
framing code leaves the call out.

``allosaurus`` 1.0.2 requires ``resampy`` with no version, so an install resolves to the
current release, 0.4.3 here. Run in an environment of its own::

    uv venv /tmp/allo && uv pip install -p /tmp/allo/bin/python allosaurus==1.0.2 \\
        resampy==0.4.3 'setuptools<70' torch
    /tmp/allo/bin/python test/fixtures/generate_allosaurus_reference.py

``allosaurus`` downloads ``uni2005`` on the first run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import resampy
from allosaurus.app import read_recognizer
from allosaurus.audio import read_audio
from allosaurus.pm.utils import resample_audio

FIXTURES = Path(__file__).parent
CLIPS = FIXTURES / "audio" / "lect"


def main() -> None:
    recognizer = read_recognizer("uni2005")
    phones = {p.name: recognizer.recognize(str(p)).split() for p in sorted(CLIPS.glob("*.wav"))}
    (FIXTURES / "allosaurus_reference.json").write_text(json.dumps(phones, ensure_ascii=False, indent=1) + "\n")

    audio = read_audio(str(CLIPS / "pt-PT_0.wav"))
    resampled = resample_audio(audio, 8000)
    feats = recognizer.pm.compute(audio)
    np.savez_compressed(
        FIXTURES / "allosaurus_features_reference.npz",
        pcm=audio.samples, rate=audio.sample_rate,
        resampled=resampled.samples.astype(np.float32), feats=feats.astype(np.float32),
    )
    print(f"{len(phones)} clips, resampy {resampy.__version__}, features {feats.shape}")


if __name__ == "__main__":
    main()
