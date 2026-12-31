#!/usr/bin/env python
"""Write ``plcmos_reference.npz`` and ``plcmos_fixture.json`` with Microsoft's PLCMOS.

The oracle is the unmodified ``PLCMOS/plc_mos.py`` of ``microsoft/PLC-Challenge`` (MIT)
and its models, at commit ``5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d``.

``plcmos_reference.npz`` holds the features of :func:`signal` and :func:`held_signal` from
the reference, and the rater embeddings that the reference feeds to the model. ``plcmos_fixture.json`` holds the
reference score of each clip for each version, and the package versions of the run. A score
with a reference is that of the model alone, ``combined=False``: by default the script also adds
the v1 non-intrusive score to the v1 intrusive one and halves the sum, and halves the v0 score.

Usage, in an environment with ``onnxruntime`` and ``soundfile``::

    python generate_plcmos_fixture.py --upstream DIR

``DIR`` holds ``plc_mos.py`` and the folder ``models``.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SCRIPT_SHA256 = "0e7468b8565b14b25419afcfe2a168cd1a8a7bb079c10fefc6114541ad2d0332"
MODEL_SHA256 = {
    "plcmos_v0.onnx": "34ca776550b1ef611eca849463ad9de52e4f27b2a26632969ae44b7530d8f934",
    "plcmos_v1_nonintrusive.onnx": "9aca9f5ddd998f0a304cc063b6620832c37cf65627c242accffb8dc38acb8c79",
    "plcmos_v1_intrusive.onnx": "748d2c08694d46aff31668c00c5182b0338d5441edafb1092cb8ecdfd71d286e",
    "plcmos_v2_val.onnx": "f8c39410fac44789dc0a197cf807b19ec87eb16e45aa2abeaaad4138a26564f1",
    "plcmos_v2.onnx": "c0ad3fc64ef9682b4749c0e96636b41c73b4b30bd123b9348feea06a96895286",
}
#: our version name -> ``model_version`` of the script, and whether it takes a reference
VERSIONS = {
    "v0": ("0alpha", True),
    "v1": ("0", False),
    "v1_intrusive": ("0", True),
    "v2_val": ("2-val", False),
    "v2": ("2", False),
}
#: (degraded clip, reference clip); the last pair has two lengths that differ
PAIRS = [
    ("demo/bicodec__aria.wav", "demo/reference_aria.wav"),
    ("demo/reference_sonia.wav", "demo/reference_sonia.wav"),
    ("demo/source.wav", "demo/reference_aria.wav"),
    ("utmost_librispeech.wav", "demo/source.wav"),
]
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

    pins = {"plc_mos.py": SCRIPT_SHA256, **{f"models/{n}": h for n, h in MODEL_SHA256.items()}}
    for name, want in pins.items():
        found = hashlib.sha256((args.upstream / name).read_bytes()).hexdigest()
        if found != want:
            raise SystemExit(f"{name} has SHA-256 {found}, expected {want}")

    spec = importlib.util.spec_from_file_location("plc_mos", args.upstream / "plc_mos.py")
    plc_mos = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plc_mos)

    def read(clip):
        audio, sr = sf.read(HERE / "audio" / clip)
        assert sr == 16000, clip
        return audio

    scores = {}
    for name, (upstream_version, intrusive) in VERSIONS.items():
        estimator = plc_mos.PLCMOSEstimator(model_version=upstream_version)
        if intrusive:
            scores[name] = {
                f"test/fixtures/audio/{deg}|test/fixtures/audio/{ref}": estimator.run(
                    read(deg), 16000, read(ref), combined=False
                )
                for deg, ref in PAIRS
            }
        else:
            scores[name] = {f"test/fixtures/audio/{c}": estimator.run(read(c), 16000) for c in CLIPS}
    fixture = {
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("numpy", "onnxruntime", "soundfile")},
        },
        "scores": scores,
    }
    (HERE / "plcmos_fixture.json").write_text(json.dumps(fixture, indent=2) + "\n")
    estimator = plc_mos.PLCMOSEstimator()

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
    print(json.dumps(fixture, indent=2))


if __name__ == "__main__":
    main()
