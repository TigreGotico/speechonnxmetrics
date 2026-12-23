"""A clip of 36 s whose quality changes over time, made from the demo clips with integer
arithmetic only, so that the generator and the tests make the same samples."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

DEMO = Path(__file__).parent / "audio" / "demo"


def long_clip() -> np.ndarray:
    """int16 samples at 16 kHz: a demo clip as it is, one hard clipped, one cut to 7 bits,
    then the first one again, hard clipped."""
    source, sonia, aria = (
        sf.read(DEMO / f"{name}.wav", dtype="int16")[0] for name in ("source", "reference_sonia", "reference_aria")
    )
    return np.concatenate([source, np.clip(aria, -1500, 1500), (sonia >> 9) << 9, np.clip(source, -500, 500)])
