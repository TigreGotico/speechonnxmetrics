"""Write world_f0_fixture.npz: WORLD F0 from pyworld and from TTSDS2's own PitchMeasure.

``pyworld`` gives the DIO and StoneMask arrays. ``PitchMeasure`` of
ttsds/ttsds ``8ce85ad9e1072a542dc2a6735932a991ebf6e442``,
``src/ttsds/util/measures.py``, gives the feature. No value comes from
speechonnxmetrics. Run in an environment with pyworld 0.3.5, setuptools < 81, numpy
and soundfile:

    curl -O https://raw.githubusercontent.com/ttsds/ttsds/8ce85ad9e1072a542dc2a6735932a991ebf6e442/src/ttsds/util/measures.py
    python test/fixtures/generate_world_f0_fixture.py measures.py
"""
import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

FIXTURES = Path(__file__).resolve().parent
MEASURES_SHA256 = "455a62457e7f908b3970a40c5299479b7914ee3a33275b0a712a3e3d44c988e9"


def clip(name: str, rate: int | None = None) -> tuple[np.ndarray, int]:
    """A fixture clip; ``rate`` changes its rate by linear interpolation."""
    x, fs = sf.read(FIXTURES / "audio" / name, dtype="float64")
    if rate:
        x = np.interp(np.arange(int(x.size * rate / fs)) / rate, np.arange(x.size) / fs, x)
        fs = rate
    return x, fs


def signals() -> dict[str, tuple[np.ndarray, int]]:
    """Each case as ``(float32 samples, rate)``."""
    t = np.arange(3 * 22050) / 22050
    phase = 2 * np.pi * np.cumsum(60.0 * (900.0 / 60.0) ** (t / 3)) / 22050
    sweep = sum(np.sin(k * phase) / k for k in range(1, 6)) / 3
    speech = clip("demo/reference_aria.wav", 22050)[0]
    other = clip("demo/reference_sonia.wav", 22050)[0]
    gap = np.concatenate([speech[:30000], np.zeros(20000), speech[30000:60000]])
    # Each of these two moves if a quirk of WORLD is not reproduced: the mean over one
    # sample more than the signal, and the mirrored half one bin low.
    impulses = np.zeros(16000)
    impulses[::20] = 0.9
    t8 = np.arange(8000) / 8000
    offset = 0.5 + 0.1 * sum(np.sin(2 * np.pi * 150 * k * t8) / k for k in range(1, 6))
    cases = {
        "source_10k": clip("source.wav"),
        "pt_br_16k": clip("lect/pt-BR_0.wav"),
        "pt_pt_16k": clip("lect/pt-PT_0.wav"),
        "libri_16k": clip("utmost_librispeech.wav"),
        "chatterbox_24k": clip("demo/chatterbox__aria.wav"),
        "aria_8k": clip("demo/reference_aria.wav", 8000),
        "aria_48k": clip("demo/reference_aria.wav", 48000),
        "aria_22k": (speech, 22050),
        "sonia_22k": (other, 22050),
        "long_22k": (np.concatenate([speech, other]), 22050),
        "gap_22k": (gap, 22050),
        "sweep_22k": (sweep, 22050),
        "noise_22k": (np.random.default_rng(0).standard_normal(22050) * 0.1, 22050),
        "silence_22k": (np.zeros(22050), 22050),
        "empty_22k": (np.zeros(0), 22050),
        "impulses_8k": (impulses, 8000),
        "offset_8k": (offset, 8000),
        "short_100_22k": (speech[20000:20100], 22050),
        "short_600_22k": (speech[20000:20600], 22050),
        "short_1200_22k": (speech[20000:21200], 22050),
    }
    return {name: (x.astype(np.float32), fs) for name, (x, fs) in cases.items()}


def main(measures_path: str) -> None:
    import pyworld as pw

    assert pw.__version__ == "0.3.5", pw.__version__
    assert hashlib.sha256(Path(measures_path).read_bytes()).hexdigest() == MEASURES_SHA256
    sys.modules["librosa"] = types.ModuleType("librosa")  # only EnergyMeasure uses it
    spec = importlib.util.spec_from_file_location("measures", measures_path)
    measures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measures)
    pitch = measures.PitchMeasure()

    out = {}
    cases = signals()
    for name, (samples, fs) in cases.items():
        x = np.ascontiguousarray(samples.astype(np.float64))
        f0, t = pw.dio(x, fs, frame_period=256 / 22050 * 1000)
        out[f"{name}.dio"] = f0
        out[f"{name}.stonemask"] = pw.stonemask(x, f0, t, fs)
        if fs == 22050:
            out[f"{name}.ttsds"] = pitch(samples, np.array([1000]))["measure"]
    np.savez_compressed(FIXTURES / "world_f0_fixture.npz", **out)
    print(f"{len(cases)} signals in, {len(out)} arrays out, numpy {np.__version__}")


if __name__ == "__main__":
    main(sys.argv[1])
