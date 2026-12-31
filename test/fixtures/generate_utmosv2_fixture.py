#!/usr/bin/env python
"""Write ``utmosv2_reference.npz``: what upstream UTMOSv2 computes, for ``test/test_utmosv2.py``.

For two clips, upstream's ``predict`` runs after ``np.random.seed(42)``. The file holds its
scores for fold 0, and a subsample of the tensors that its dataset gave the model: each 100th
sample of the waveform crop (before the normalisation of the encoder, which is applied here
with the processor of upstream) and each 16th row and column of the eight spectrograms.

Usage, with the packages that ``conversion/export_utmosv2.py`` names, a checkout of
https://github.com/sarulab-speech/UTMOSv2 at cc2700d on ``PYTHONPATH`` and the fold 0
checkpoint::

    PYTHONPATH=UTMOSv2-checkout:. python test/fixtures/generate_utmosv2_fixture.py \
        --checkpoint fold0_s42_best_model.pth
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "conversion"))
from export_utmosv2 import build_model  # noqa: E402


def clips():
    """A 2 s clip, and 4 s at 10 kHz, which is longer than both crops."""
    a, sr = sf.read(HERE / "audio" / "source.wav", dtype="float32")
    b, _ = sf.read(HERE / "audio" / "bicodec_aria.wav", dtype="float32")
    return {"short": (a, sr), "long": (np.concatenate([a, b]), sr)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    model = build_model(args.checkpoint)
    seen = []
    forward = model._model.forward

    def spy(wave, specs, domain):
        seen.append((wave.clone(), specs.clone()))
        return forward(wave, specs, domain)

    model._model.forward = spy
    out = {}
    for name, (audio, sr) in clips().items():
        seen.clear()
        np.random.seed(42)
        score = model.predict(data=audio.copy(), sr=sr, device="cpu", verbose=False)
        wave, specs = seen[0]
        processor = model._model.ssl.encoder.processor
        wave = processor([wave[0].numpy()], sampling_rate=16000, return_tensors="np")["input_values"]
        out[f"{name}_score"] = np.float64(np.asarray(score).reshape(-1)[0])
        out[f"{name}_wave"] = wave[0, ::100].astype(np.float32)
        out[f"{name}_specs"] = specs[0, :, 0, ::16, ::16].numpy().astype(np.float32)
        print(name, out[f"{name}_score"])
    np.savez_compressed(HERE / "utmosv2_reference.npz", **out)


if __name__ == "__main__":
    main()
