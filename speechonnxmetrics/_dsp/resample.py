"""Windowed-sinc resampling, a pure-numpy port of torchaudio's ``resample``.

Each metric must see the audio that its reference implementation sees, so the window is a
parameter of one kernel. :func:`kaiser_resample` is torchaudio's ``sinc_interp_kaiser``
with ``lowpass_filter_width=16``, ``rolloff=0.945`` and ``beta≈14.77``, and the default of
the package. :func:`hann_resample` is ``torchaudio.transforms.Resample`` with its default
arguments.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

#: ``(x, orig_sr, new_sr) -> y``, the shape of a preset
Resampler = Callable[[np.ndarray, int, int], np.ndarray]


def _sinc_resample_kernel(
    orig_freq: int, new_freq: int, gcd: int,
    lowpass_filter_width: int, rolloff: float, beta: float | None,
):
    orig_freq = int(orig_freq) // gcd
    new_freq = int(new_freq) // gcd
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)

    idx = np.arange(-width, width + orig_freq, dtype=np.float64)[None, None] / orig_freq
    # torchaudio computes the phase offsets in float32. The Hann preset does the same, to
    # match it; the Kaiser preset stays in float64, so that its output does not move.
    dtype = np.float32 if beta is None else np.float64
    phase = np.arange(0, -new_freq, -1, dtype=dtype) / dtype(new_freq)
    t = phase[:, None, None] + idx
    t = t * base_freq
    t = np.clip(t, -lowpass_filter_width, lowpass_filter_width)

    if beta is None:
        window = np.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    else:
        window = np.i0(beta * np.sqrt(1 - (t / lowpass_filter_width) ** 2)) / np.i0(beta)

    t = t * math.pi
    scale = base_freq / orig_freq
    kernels = np.where(t == 0, 1.0, np.sin(t) / np.where(t == 0, 1.0, t))
    kernels = kernels * window * scale
    return kernels.astype(np.float32), width, orig_freq, new_freq


def sinc_resample(
    x: np.ndarray, orig_sr: int, new_sr: int, *,
    lowpass_filter_width: int, rolloff: float, beta: float | None,
) -> np.ndarray:
    """Resample mono float32 ``x`` from ``orig_sr`` to ``new_sr`` (torchaudio-faithful).

    ``beta`` shapes a Kaiser window, and ``None`` selects a Hann window."""
    if orig_sr == new_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(new_sr))
    kernel, width, orig_freq, new_freq = _sinc_resample_kernel(
        orig_sr, new_sr, g, lowpass_filter_width, rolloff, beta
    )
    length = x.shape[0]
    padded = np.pad(x.astype(np.float32), (width, width + orig_freq))
    K = kernel.shape[-1]
    # strided windows: [num_frames, K] with step = orig_freq
    n_frames = (padded.shape[0] - K) // orig_freq + 1
    windows = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, K),
        strides=(padded.strides[0] * orig_freq, padded.strides[0]),
    )
    # [num_frames, new_freq] = windows @ kernel[c].T, then interleave phases row-major
    out = windows @ kernel[:, 0, :].T  # (n_frames, new_freq)
    resampled = out.reshape(-1)
    target_len = int(math.ceil(new_freq * length / orig_freq))
    return np.ascontiguousarray(resampled[:target_len], dtype=np.float32)


def kaiser_resample(
    x: np.ndarray, orig_sr: int, new_sr: int, *,
    lowpass_filter_width: int = 16, rolloff: float = 0.945,
    beta: float = 14.769656459379492,
) -> np.ndarray:
    """The default preset of the package."""
    return sinc_resample(
        x, orig_sr, new_sr, lowpass_filter_width=lowpass_filter_width, rolloff=rolloff, beta=beta
    )


def hann_resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """``torchaudio.transforms.Resample`` with its default arguments.

    ``torchaudio.functional.resample`` builds the whole kernel in float32, and its output
    differs from this one by less than 3e-5."""
    return sinc_resample(x, orig_sr, new_sr, lowpass_filter_width=6, rolloff=0.99, beta=None)
