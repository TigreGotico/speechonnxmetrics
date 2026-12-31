"""Write ``stoi_resample_reference.npz`` with ``pystoi`` on clips at several rates: the clean
and the noisy clip, ``pystoi``'s resample of the clean one to 10 kHz, and its STOI and ESTOI.

Run from the repository root in an environment of its own::

    uv venv /tmp/stoi && uv pip install -p /tmp/stoi/bin/python pystoi==0.4.1 numpy==2.5.5 \\
        scipy==1.18.1 soundfile
    /tmp/stoi/bin/python test/fixtures/generate_stoi_resample_fixture.py
"""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
from pystoi import stoi
from pystoi.utils import resample_oct
from scipy.signal import resample_poly

FIXTURES = Path(__file__).parent
RATES = [8000, 16000, 22050, 44100, 48000]


def main() -> None:
    speech, sr = sf.read(FIXTURES / "audio" / "utmost_librispeech.wav")
    speech = speech[sr : sr + 2 * sr]
    rng = np.random.RandomState(0)
    arrays = {}
    for rate in RATES:
        x = resample_poly(speech, rate, sr)
        y = x + 0.1 * x.std() * rng.randn(x.size)
        x, y = (np.round(np.clip(a, -1, 1) * 32767).astype(np.int16) for a in (x, y))
        arrays[f"clean_{rate}"], arrays[f"noisy_{rate}"] = x, y
        x, y = x / 32768.0, y / 32768.0
        arrays[f"clean10_{rate}"] = resample_oct(x, 10000, rate).astype(np.float32)
        arrays[f"scores_{rate}"] = np.array([stoi(x, y, rate), stoi(x, y, rate, extended=True)])
    np.savez_compressed(FIXTURES / "stoi_resample_reference.npz", **arrays)
    print(f"{len(RATES)} rates, pystoi {version('pystoi')}")


if __name__ == "__main__":
    main()
