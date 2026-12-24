"""F0 by WORLD's DIO and StoneMask, and the pitch feature of TTSDS2, in numpy.

Ported from mmorise/World (``src/dio.cpp``, ``src/stonemask.cpp``,
``src/matlabfunctions.cpp``, ``src/common.cpp``), Copyright (c) 2010 M. Morise,
modified BSD licence: ``speechonnxmetrics/data/world_LICENSE.txt``.

The port covers ``speed=1``, the value that TTSDS2 uses, so DIO does not decimate.
"""
from __future__ import annotations

import numpy as np

# src/world/constantnumbers.h
_CUTOFF = 50.0
_SAFE_GUARD = 1e-12
_MAXIMUM_VALUE = 100000.0
_FLOOR_F0_STONEMASK = 40.0
_LOG2 = 0.69314718055994529

#: rate and hop of ttsds.util.measures.PitchMeasure
TTSDS_RATE = 22050
TTSDS_HOP = 256


def _round(x):
    """matlab_round: half away from zero."""
    return np.trunc(x + np.where(x > 0, 0.5, -0.5)).astype(np.int64)


def _nuttall(n: int) -> np.ndarray:
    """common.cpp NuttallWindow."""
    t = np.arange(n) / (n - 1.0)
    return (0.355768 - 0.487396 * np.cos(2.0 * np.pi * t)
            + 0.144232 * np.cos(4.0 * np.pi * t) - 0.012604 * np.cos(6.0 * np.pi * t))


def _spectrum_for_estimation(x: np.ndarray, fs: int, fft_size: int) -> np.ndarray:
    """dio.cpp GetSpectrumForEstimation and DesignLowCutFilter."""
    # One sample longer than x, and the mean is over that length.
    y = np.append(x, 0.0)
    y -= np.cumsum(y)[-1] / y.size

    half = int(_round(fs / _CUTOFF))
    n = 2 * half + 1
    h = 0.5 - 0.5 * np.cos(np.arange(1, n + 1) * 2.0 * np.pi / (n + 1))
    h = -h / h.sum()
    low_cut = np.zeros(fft_size)
    low_cut[:half + 1] = h[half:]
    low_cut[-half:] = h[:half]
    low_cut[0] += 1.0

    return np.fft.rfft(y, fft_size) * np.fft.rfft(low_cut)


def _zero_crossings(s: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """dio.cpp ZeroCrossingEngine: (time, frequency) of each positive-to-negative pair."""
    edges = np.flatnonzero((s[:-1] > 0.0) & (s[1:] <= 0.0)) + 1
    fine = edges - s[edges - 1] / (s[edges] - s[edges - 1])
    return (fine[:-1] + fine[1:]) / 2.0 / fs, fs / np.diff(fine)


def _interp1(x: np.ndarray, y: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """matlabfunctions.cpp interp1: linear, and it extrapolates at both ends."""
    k = np.clip(np.searchsorted(x, xi, side="right"), 1, x.size - 1)
    s = (xi - x[k - 1]) / (x[k] - x[k - 1])
    return y[k - 1] + s * (y[k] - y[k - 1])


def _band_candidates(
    spectrum: np.ndarray, fs: int, y_length: int, boundary: float,
    f0_floor: float, f0_ceil: float, times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """dio.cpp GetF0CandidateFromRawEvent: (candidate, score) of one band for each frame."""
    fft_size = 2 * (spectrum.size - 1)
    half = int(_round(fs / boundary / 2.0))
    product = spectrum * np.fft.rfft(_nuttall(4 * half), fft_size)
    # GetFilteredSignal writes its mirrored half one bin low, over the top two bins.
    product[-2:] = spectrum[-1] * product[-2]
    filtered = np.fft.irfft(product, fft_size)[2 * half:2 * half + y_length]

    slope = filtered[1:] - filtered[:-1]
    events = [_zero_crossings(s, fs) for s in (filtered, -filtered, slope, -slope)]
    if any(f.size <= 2 for _, f in events):
        return np.zeros(times.size), np.full(times.size, _MAXIMUM_VALUE)

    a, b, c, d = (_interp1(t, f, times) for t, f in events)
    candidate = (a + b + c + d) / 4.0
    score = np.sqrt(((a - candidate) ** 2 + (b - candidate) ** 2
                     + (c - candidate) ** 2 + (d - candidate) ** 2) / 3.0)
    rejected = ((candidate > boundary) | (candidate < boundary / 2.0)
                | (candidate > f0_ceil) | (candidate < f0_floor))
    candidate[rejected] = 0.0
    score[rejected] = _MAXIMUM_VALUE
    return candidate, score


def _select(current: float, past: float, candidates: np.ndarray, allowed: float) -> float:
    """dio.cpp SelectBestF0."""
    reference = (current * 3.0 - past) / 2.0
    if reference == 0:
        return 0.0
    best = candidates[np.argmin(np.abs(reference - candidates))]
    return 0.0 if abs(1.0 - best / reference) > allowed else best


def _fix_contour(
    best: np.ndarray, candidates: np.ndarray, voice_min: int, allowed: float,
) -> np.ndarray:
    """dio.cpp FixF0Contour, steps 1 to 4. ``candidates`` is bands by frames."""
    n = best.size
    if n <= voice_min:
        return np.zeros(n)

    base = best.copy()
    base[:voice_min] = 0.0
    base[n - voice_min:] = 0.0
    jump = np.abs((base[voice_min:] - base[voice_min - 1:-1]) / (_SAFE_GUARD + base[voice_min:]))
    step1 = np.zeros(n)
    step1[voice_min:] = np.where(jump < allowed, base[voice_min:], 0.0)

    center = (voice_min - 1) // 2
    f0 = step1.copy()
    windows = np.lib.stride_tricks.sliding_window_view(step1, 2 * center + 1)
    f0[center:n - center][(windows == 0).any(axis=1)] = 0.0

    starts = np.flatnonzero((f0[1:] != 0) & (f0[:-1] == 0)) + 1
    ends = np.flatnonzero((f0[1:] == 0) & (f0[:-1] != 0))

    # Extend each voiced section forward, up to the next section end.
    for i, end in enumerate(ends):
        limit = n - 1 if i == ends.size - 1 else ends[i + 1]
        for j in range(end, limit):
            f0[j + 1] = _select(f0[j], f0[j - 1], candidates[:, j + 1], allowed)
            if f0[j + 1] == 0:
                break
    # Then backward, down to the previous section start.
    for i in range(starts.size - 1, -1, -1):
        limit = 1 if i == 0 else starts[i - 1]
        for j in range(starts[i], limit, -1):
            f0[j - 1] = _select(f0[j], f0[j + 1], candidates[:, j - 1], allowed)
            if f0[j - 1] == 0:
                break
    return f0


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected a mono 1-D signal, got shape {x.shape}")
    return x


def dio(
    x: np.ndarray, fs: int, *, frame_period: float = 5.0, f0_floor: float = 71.0,
    f0_ceil: float = 800.0, channels_in_octave: float = 2.0, allowed_range: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """dio.cpp Dio: ``(f0, times)`` of a mono signal; 0 Hz marks an unvoiced frame."""
    x = _mono(x)
    bands = 1 + int(np.log(f0_ceil / f0_floor) / _LOG2 * channels_in_octave)
    boundaries = [f0_floor * 2.0 ** ((i + 1) / channels_in_octave) for i in range(bands)]
    y_length = x.size + 1
    needed = (y_length + int(_round(fs / _CUTOFF)) * 2 + 1
              + 4 * int(1.0 + fs / boundaries[0] / 2.0))
    fft_size = 2 ** (int(np.log(needed) / _LOG2) + 1)
    n_frames = int(1000.0 * x.size / fs / frame_period) + 1
    times = np.arange(n_frames) * frame_period / 1000.0

    spectrum = _spectrum_for_estimation(x, fs, fft_size)
    candidates = np.empty((bands, n_frames))
    scores = np.empty((bands, n_frames))
    for i, boundary in enumerate(boundaries):
        candidates[i], score = _band_candidates(
            spectrum, fs, y_length, boundary, f0_floor, f0_ceil, times)
        scores[i] = score / (candidates[i] + _SAFE_GUARD)
    best = candidates[np.argmin(scores, axis=0), np.arange(n_frames)]

    voice_min = int(0.5 + 1000.0 / frame_period / f0_floor) * 2 + 1
    return _fix_contour(best, candidates, voice_min, allowed_range), times


def _instantaneous_f0(
    power: np.ndarray, numerator: np.ndarray, fft_size: int, fs: int, f0: float,
    harmonics: int,
) -> float:
    """stonemask.cpp FixF0."""
    number = np.arange(1, harmonics + 1)
    index = np.minimum(_round(f0 * fft_size / fs * number), fft_size // 2)
    p = power[index]
    frequency = np.zeros(harmonics)
    voiced = p != 0.0
    frequency[voiced] = (index[voiced] * fs / fft_size
                         + numerator[index[voiced]] / p[voiced] * fs / 2.0 / np.pi)
    amplitude = np.sqrt(p)
    return (amplitude * frequency).sum() / ((amplitude * number).sum() + _SAFE_GUARD)


def _refine(x: np.ndarray, fs: int, position: float, f0: float) -> float:
    """stonemask.cpp GetRefinedF0 and GetMeanF0."""
    if f0 <= _FLOOR_F0_STONEMASK or f0 > fs / 12.0:
        return 0.0
    half = int(1.5 * fs / f0 + 1.0)
    length = 2 * half + 1
    duration = length / fs
    fft_size = 2 ** (2 + int(np.log(length) / _LOG2))

    index = _round((position + np.arange(-half, half + 1) / fs) * fs)
    t = (index - 1.0) / fs - position
    window = (0.42 + 0.5 * np.cos(2.0 * np.pi * t / duration)
              + 0.08 * np.cos(4.0 * np.pi * t / duration))
    diff_window = np.empty(length)
    diff_window[0] = -window[1] / 2.0
    diff_window[1:-1] = -(window[2:] - window[:-2]) / 2.0
    diff_window[-1] = window[-2] / 2.0

    frame = x[np.clip(index - 1, 0, x.size - 1)]
    main, diff = np.fft.rfft(np.stack([frame * window, frame * diff_window]), fft_size)
    numerator = main.real * diff.imag - main.imag * diff.real
    power = main.real ** 2 + main.imag ** 2

    refined = 0.0
    tentative = _instantaneous_f0(power, numerator, fft_size, fs, f0, 2)
    if 0.0 < tentative <= f0 * 2:
        refined = _instantaneous_f0(power, numerator, fft_size, fs, tentative, 6)
    # A correction of more than 20 % is discarded.
    return f0 if abs(refined - f0) > f0 * 0.2 else refined


def stonemask(x: np.ndarray, fs: int, f0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """stonemask.cpp StoneMask: refine each voiced F0 by instantaneous frequency."""
    x = _mono(x)
    return np.array([_refine(x, fs, t, f) for t, f in zip(times, f0)])


def ttsds_contour(audio: np.ndarray) -> np.ndarray:
    """DIO and StoneMask as ``PitchMeasure`` calls them: float32, the first 1000 frames,
    0 Hz on unvoiced frames. ``audio`` is mono at 22,050 Hz."""
    period = TTSDS_HOP / TTSDS_RATE * 1000
    f0, times = dio(audio, TTSDS_RATE, frame_period=period)
    return stonemask(audio, TTSDS_RATE, f0[:1000], times[:1000]).astype(np.float32)


def ttsds_f0(audio: np.ndarray) -> np.ndarray:
    """F0 contour of the TTSDS2 pitch feature; the feature of a clip is its mean.

    ``audio`` is mono at 22,050 Hz. The chain is ``PitchMeasure`` of
    ttsds/ttsds ``8ce85ad``: :func:`ttsds_contour` and linear interpolation over unvoiced
    frames. A clip with no voiced frame gives 1e-6.
    """
    return fill_unvoiced(ttsds_contour(audio))


def fill_unvoiced(contour: np.ndarray) -> np.ndarray:
    """``Measure.interpolate`` of upstream over the unvoiced frames of a contour."""
    f0 = contour.copy()
    voiced = np.flatnonzero(f0 >= 1e-6)
    if voiced.size == 0:
        return np.full(f0.size, 1e-6, dtype=np.float32)
    unvoiced = np.flatnonzero(f0 < 1e-6)
    f0[unvoiced] = np.interp(unvoiced, voiced, f0[voiced])
    return f0
