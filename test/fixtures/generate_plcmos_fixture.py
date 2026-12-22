#!/usr/bin/env python
"""Write ``plcmos_reference.npz`` and ``plcmos_fixture.json`` with Microsoft's PLCMOS.

The oracle is the unmodified ``PLCMOS/plc_mos.py`` of ``microsoft/PLC-Challenge`` (MIT)
and its model, at commit ``5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d``.

``plcmos_reference.npz`` holds the features of :func:`signal` and :func:`held_signal` from
the reference, and the rater embeddings that the reference feeds to the model. ``plcmos_fixture.json`` holds the
reference score of each clip.

Usage, in an environment with ``onnxruntime`` and ``soundfile``::

    python generate_plcmos_fixture.py --upstream DIR

``DIR`` holds ``plc_mos.py`` and ``models/plcmos_v2.onnx``.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SCRIPT_SHA256 = "0e7468b8565b14b25419afcfe2a168cd1a8a7bb079c10fefc6114541ad2d0332"
MODEL_SHA256 = "c0ad3fc64ef9682b4749c0e96636b41c73b4b30bd123b9348feea06a96895286"
CLIPS = [
    "demo/source.wav",
    "demo/reference_aria.wav",
    "demo/reference_sonia.wav",
    "demo/bicodec__aria.wav",
    "utmost_librispeech.wav",
]


def signal() -> np.ndarray:
    """4000 samples of noise with a gap of zeros, the case that reaches the power floor."""
    x = np.random.RandomState(0).uniform(-0.5, 0.5, 4000).astype(np.float32)
    x[1000:2500] = 0.0
    return x


def held_signal() -> np.ndarray:
    """4000 samples of noise with a held level. In a frame of one level, most bins hold
    only rounding noise, so the features show each bit of the analysis window."""
    x = np.random.RandomState(0).uniform(-0.5, 0.5, 4000).astype(np.float32)
    x[1000:2500] = 0.25
    return x


class Recorder:
    """Passes each run to the real session and keeps the rater embedding."""

    def __init__(self, session) -> None:
        self.session = session
        self.embeds = []

    def run(self, names, feed):
        self.embeds.append(feed["rater_embed"].copy())
        return self.session.run(names, feed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True, type=Path)
    args = ap.parse_args()

    import soundfile as sf

    for name, want in (("plc_mos.py", SCRIPT_SHA256), ("models/plcmos_v2.onnx", MODEL_SHA256)):
        found = hashlib.sha256((args.upstream / name).read_bytes()).hexdigest()
        if found != want:
            raise SystemExit(f"{name} has SHA-256 {found}, expected {want}")

    spec = importlib.util.spec_from_file_location("plc_mos", args.upstream / "plc_mos.py")
    plc_mos = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plc_mos)
    estimator = plc_mos.PLCMOSEstimator()

    scores = {}
    for clip in CLIPS:
        audio, sr = sf.read(HERE / "audio" / clip)
        scores[f"test/fixtures/audio/{clip}"] = estimator.run(audio, sr)
    (HERE / "plcmos_fixture.json").write_text(json.dumps(scores, indent=2) + "\n")

    features = np.float32(estimator.stft_transform(signal()))
    held_features = np.float32(estimator.stft_transform(held_signal()))
    estimator.sessions[1] = recorder = Recorder(estimator.sessions[1])
    estimator.run(signal(), 16000)
    np.savez_compressed(
        HERE / "plcmos_reference.npz",
        features=features,
        held_features=held_features,
        embeds=np.concatenate(recorder.embeds),
    )
    for clip, score in scores.items():
        print(clip, score)


if __name__ == "__main__":
    main()
