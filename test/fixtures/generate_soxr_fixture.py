"""Write ``soxr_hq_reference.npz`` with ``librosa.resample(res_type="soxr_hq")``.

Run in a separate environment::

    uv venv -p 3.12 venv
    uv pip install --python venv/bin/python librosa==1.0.1 soxr==1.2.0 numpy==2.3.5
    venv/bin/python test/fixtures/generate_soxr_fixture.py
"""
import wave
from pathlib import Path

import librosa
import numpy as np
import soxr

HERE = Path(__file__).parent

# input rate, output rate
PAIRS = [
    (8000, 16000), (11025, 16000), (22050, 16000), (24000, 16000), (32000, 16000),
    (44100, 16000), (48000, 16000), (8000, 22050), (11025, 22050), (16000, 22050),
    (24000, 22050), (44100, 22050), (48000, 22050),
]


def main():
    with wave.open(str(HERE / "audio" / "utmost_librispeech.wav")) as clip:
        samples = np.frombuffer(clip.readframes(clip.getnframes()), np.int16)
    signals = {
        "speech": samples[8000:9600].astype(np.float32) / 32768,
        # noise at full scale from the first sample on, so that both ends count
        "noise": np.random.default_rng(0).uniform(-0.99, 0.99, 1200).astype(np.float32),
    }
    stored = dict(signals)
    for name, x in signals.items():
        for orig, new in PAIRS:
            stored[f"{name}/{orig}/{new}"] = librosa.resample(
                x, orig_sr=orig, target_sr=new, res_type="soxr_hq"
            )
    stored["versions"] = np.array(
        [f"librosa {librosa.__version__}", f"soxr {soxr.__version__}",
         f"libsoxr {soxr.__libsoxr_version__}", f"numpy {np.__version__}"]
    )
    np.savez_compressed(HERE / "soxr_hq_reference.npz", **stored)
    print(f"{len(signals)} signals, {len(PAIRS)} rate pairs, {len(stored) - 3} outputs")


if __name__ == "__main__":
    main()
