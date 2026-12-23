"""Resampling in pure numpy, as the reference implementations of the metrics do it.

Each metric must see the audio that its reference implementation sees. :func:`sinc_resample`
is torchaudio's ``resample``, :func:`kaiser_best_resample` is librosa 0.8's default and
:func:`fft_resample` is librosa's ``res_type="fft"``. :func:`kaiser_resample` is
torchaudio's ``sinc_interp_kaiser`` with ``lowpass_filter_width=16``, ``rolloff=0.945`` and
``beta≈14.77``, and the default of the package. :func:`hann_resample` is ``torchaudio.transforms.Resample`` with its default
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
    return _polyphase(x, kernel[:, 0, :], width, orig_freq, new_freq)


def _polyphase(x: np.ndarray, kernel: np.ndarray, width: int, orig_freq: int, new_freq: int) -> np.ndarray:
    """Convolve ``x`` with one row of ``kernel`` per output phase, ``ceil(n * new / orig)`` samples.

    The columns of ``kernel`` are the input offsets ``-width`` to ``width + orig_freq - 1`` of a
    block of ``orig_freq`` samples. The sums run in the dtype of ``kernel``."""
    length = x.shape[0]
    padded = np.pad(x.astype(kernel.dtype), (width, width + orig_freq))
    K = kernel.shape[-1]
    # strided windows: [num_frames, K] with step = orig_freq
    n_frames = (padded.shape[0] - K) // orig_freq + 1
    windows = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, K),
        strides=(padded.strides[0] * orig_freq, padded.strides[0]),
    )
    # [num_frames, new_freq] = windows @ kernel[c].T, then interleave phases row-major
    out = windows @ kernel.T  # (n_frames, new_freq)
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


def kaiser_best_resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """``librosa.resample`` of librosa 0.8.1 with its default, ``kaiser_best`` of resampy 0.4.3
    (50 zero crossings, precision 13, beta 12.98458524704001, rolloff 0.9173473712608761).
    librosa 0.8.1 asks for ``resampy>=0.2.2``, and an install takes 0.4.3."""
    return _librosa_kaiser_best(x, orig_sr, new_sr, 50, 2 ** 13, 0.9173473712608761, 12.98458524704001)


def kaiser_best_022_resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """:func:`kaiser_best_resample` with the filter of resampy 0.2.2 (64 zero crossings,
    precision 9, beta 14.769656459379492, rolloff 0.9475937167399596). resampy 0.2.2 adds up
    its output times in floating point and the kernel uses the exact times, so a few samples
    can differ: by up to 8.5e-4 on white noise, and the drift grows with the clip length."""
    return _librosa_kaiser_best(x, orig_sr, new_sr, 64, 2 ** 9, 0.9475937167399596, 14.769656459379492)


def resampy_resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """``resampy.resample`` of resampy 0.4.3 with its default filter, ``kaiser_best``, the one
    of :func:`kaiser_best_resample`. It gives ``int(n * new_sr / orig_sr)`` samples."""
    if orig_sr == new_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    out = _librosa_kaiser_best(x, orig_sr, new_sr, 50, 2 ** 13, 0.9173473712608761, 12.98458524704001)
    return out[: int(x.size * float(new_sr) / orig_sr)]


def _librosa_kaiser_best(
    x: np.ndarray, orig_sr: int, new_sr: int, zeros: int, per_zero: int, rolloff: float, beta: float
) -> np.ndarray:
    """A Kaiser-windowed sinc read from a table of ``per_zero`` entries per zero crossing, as
    resampy reads it: resampling down, it cuts the table step to an integer. librosa pads
    resampy's ``int(n * ratio)`` samples with zeros to the ceiling."""
    if orig_sr == new_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    ratio = float(new_sr) / orig_sr
    g = math.gcd(int(orig_sr), int(new_sr))
    orig, new = int(orig_sr) // g, int(new_sr) // g

    n = per_zero * zeros
    table = rolloff * np.sinc(rolloff * np.linspace(0, zeros, n + 1)) * np.kaiser(2 * n + 1, beta)[n:]
    scale = min(1.0, ratio)
    table *= scale
    delta = np.append(np.diff(table), 0.0)
    step = int(scale * per_zero)

    width = table.size // step
    kernel = np.zeros((new, 2 * width + orig))
    for phase in range(new):
        sample, rest = divmod(phase * orig, new)
        frac = scale * rest / new
        # the taps at and before the output time, then the taps after it
        for part, first, direction in ((frac, sample, -1), (scale - frac, sample + 1, 1)):
            position = part * per_zero
            offset = int(position)
            index = offset + step * np.arange((table.size - offset) // step)
            columns = width + first + direction * np.arange(index.size)
            kernel[phase, columns] = table[index] + (position - offset) * delta[index]

    out = _polyphase(x, kernel, width, orig, new)
    # resampy gives int(n * ratio) samples, and librosa pads with zeros to the ceiling
    out[int(x.size * ratio) :] = 0.0
    return out


def fft_resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """``librosa.resample(res_type="fft")``: ``scipy.signal.resample`` to
    ``ceil(n * new_sr / orig_sr)`` samples. The method treats the clip as periodic."""
    if orig_sr == new_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    n = x.size
    num = int(np.ceil(n * (float(new_sr) / orig_sr)))
    spectrum = np.fft.rfft(x.astype(np.float64))
    shorter = min(n, num)
    out = np.zeros(num // 2 + 1, dtype=spectrum.dtype)
    out[: shorter // 2 + 1] = spectrum[: shorter // 2 + 1]
    # the Nyquist bin of the shorter length stands for two bins of the longer one
    if shorter % 2 == 0 and num != n:
        out[shorter // 2] *= 2.0 if num < n else 0.5
    return (np.fft.irfft(out, num) * (num / n)).astype(np.float32)


def oct_resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    """``pystoi.utils.resample_oct``, the resampler of Octave: ``scipy.signal.resample_poly``
    with a Kaiser-windowed sinc for 60 dB of rejection."""
    if orig_sr == new_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(new_sr))
    orig, new = int(orig_sr) // g, int(new_sr) // g

    cutoff = 1.0 / (2 * max(orig, new))
    half = int(np.ceil((60.0 - 8.0) / (28.714 * cutoff / 10)))
    taps = 2 * new * cutoff * np.sinc(2 * cutoff * np.arange(-half, half + 1))
    taps *= np.kaiser(2 * half + 1, 0.1102 * (60.0 - 8.7))
    taps *= new / taps.sum()

    width = half // new + 1
    offsets = np.arange(-width, width + orig)
    index = half + np.arange(new)[:, None] * orig - offsets[None, :] * new
    kernel = np.where((index >= 0) & (index <= 2 * half), taps[np.clip(index, 0, 2 * half)], 0.0)
    return _polyphase(x, kernel, width, orig, new)
