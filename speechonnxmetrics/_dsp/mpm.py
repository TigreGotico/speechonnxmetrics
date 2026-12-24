"""The input of the masked prosody model, as TTSDS2 makes it, in numpy.

``benchmarks/prosody/mpm.py`` and ``util/measures.py`` of ttsds/ttsds ``8ce85ad``: pitch,
energy and voicing of 22,050 Hz audio with a hop of 256 samples, each cut into buckets.
"""
from __future__ import annotations

import numpy as np

from speechonnxmetrics._dsp.world import TTSDS_HOP, fill_unvoiced, ttsds_contour

_FRAME = 1024


def _linspace_01(steps: int) -> np.ndarray:
    """``torch.linspace(0, 1, steps)``: float32, each half counted from its own end."""
    step = 1.0 / (steps - 1)
    i = np.arange(steps)
    return np.where(i < steps // 2, step * i, 1.0 - step * (steps - 1 - i)).astype(np.float32)


_BINS = _linspace_01(128)


def rms_energy(audio: np.ndarray) -> np.ndarray:
    """``librosa.feature.rms`` of librosa 0.11 with frames of 1024 samples, hop 256 and
    zero padding, cut to 1000 frames."""
    padded = np.pad(np.asarray(audio, dtype=np.float32), _FRAME // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, _FRAME)[::TTSDS_HOP].T
    return np.sqrt(np.mean(np.square(frames), axis=0))[:1000]


def bucket(values: np.ndarray, low: float, high: float, bins: np.ndarray = _BINS) -> np.ndarray:
    """Clip, divide by the width of the range and ``torch.bucketize``.

    Upstream does not subtract ``low`` first, so pitch goes from 0.2 to 1.2 and its top
    bucket is ``len(bins)``."""
    scaled = np.clip(np.asarray(values, dtype=np.float32), low, high) / np.float32(high - low)
    return np.searchsorted(bins, scaled, side="left")


def mpm_input(audio: np.ndarray) -> np.ndarray:
    """``(1, 3, frames)`` int64: the pitch, energy and voicing buckets of one clip.

    ``audio`` is mono float32 at 22,050 Hz, as the TTSDS2 loader gives it. A clip with no
    voiced frame has the pitch 1e-6, which clips to the floor of 50 Hz.
    """
    contour = ttsds_contour(audio)
    features = (
        bucket(fill_unvoiced(contour), 50, 300),
        bucket(rms_energy(audio), 0, 0.2),
        bucket(contour >= 1e-6, 0, 1, _linspace_01(2)),
    )
    frames = min(map(len, features))
    return np.stack([f[:frames] for f in features])[None].astype(np.int64)
