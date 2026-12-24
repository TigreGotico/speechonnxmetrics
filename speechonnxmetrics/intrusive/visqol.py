"""ViSQOL, the Virtual Speech Quality Objective Listener, in speech and audio mode.

Hines, A., Skoglund, J., Kokaram, A. C., & Harte, N. (2015). "ViSQOL: an objective
speech quality model." EURASIP JASMP. Chinen, M., Lim, F. S. C., Skoglund, J., Gureev,
N., O'Gorman, F., & Hines, A. (2020). "ViSQOL v3: An Open Source Production Ready
Objective Speech and Audio Metric." QoMEX.

A numpy port of google/visqol v3.3.3 at commit a1598b143e73441b19d7ca054f55cd8f920565bf,
Copyright 2019 Google LLC, Andrew Hines, Apache License 2.0. It follows the C++ code, in
double precision, and keeps its deviations from the papers: the comments name them.

The steps: align the degraded signal to the reference and give it the same level, make
gammatone spectrograms in dB, cut the reference into patches, find the best degraded
patch for each one, align each pair again in the time domain, measure the neurogram
similarity (NSIM) per frequency band, and map the band similarities to a MOS.
"""
from __future__ import annotations

import gzip
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from speechonnxmetrics._dsp.gammatone import frame_sizes, gammatone_spectrogram
from speechonnxmetrics.intrusive._common import AudioLike, IntrusiveMetricError, check_finite_nonzero, load_pair

_DATA = Path(__file__).parent.parent / "data"

_FLOOR_DB = -45.0
_FRAME_RANGE_DB = 45.0
_SEARCH_PATCHES = 60  # how far, in patches, the best degraded patch can be from the reference patch
_DISSIMILAR_NSIM = 0.15  # below this mean NSIM the signals are unrelated, and the MOS is 1
_VAD_RMS = 5000.0  # int16 scale, after peak normalization
_VAD_SILENT_FRAMES = 3
_DURATION_WARNING_S = 1.0

_NSIM_CENTER, _NSIM_EDGE, _NSIM_CORNER = 0.619485845753726, 0.0838251475442633, 0.0113033910173052
_NSIM_C1 = 0.01 ** 2
_NSIM_C3 = 0.03 ** 2 / 2.0


@dataclass(frozen=True)
class _Mode:
    sample_rate: int
    num_bands: int
    max_freq: float
    patch_frames: int
    voiced_patches_only: bool


_SPEECH = _Mode(16000, num_bands=21, max_freq=8000.0, patch_frames=20, voiced_patches_only=True)
_AUDIO = _Mode(48000, num_bands=32, max_freq=24000.0, patch_frames=30, voiced_patches_only=False)


@dataclass(frozen=True)
class _PatchMatch:
    """The similarity of one reference patch and its degraded patch, per frequency band."""

    band_mean: np.ndarray
    band_std: np.ndarray
    degraded_level: np.ndarray
    duration: float  # seconds of reference compared

    @property
    def similarity(self) -> float:
        return float(np.mean(self.band_mean))


@dataclass(frozen=True)
class _Similarity:
    """The per-band features that the quality mappings read."""

    mean: np.ndarray
    lowest: np.ndarray  # mean over the 10 % of patches with the lowest similarity
    std: np.ndarray
    degraded_level: np.ndarray


# ------------------------------------------------------------------------- alignment


def _envelope(x: np.ndarray) -> np.ndarray:
    # The reference code inverts the one-sided analytic spectrum with a real FFT, so this
    # is about |2 x| and not the magnitude of a Hilbert transform.
    mean = np.mean(x)
    size = max(32, 1 << (x.size - 1).bit_length())
    spectrum = np.fft.rfft(x - mean, size)
    spectrum[1:-1] *= 2.0
    if x.size != size:
        spectrum[-1] = 0.0
    return np.abs(np.fft.irfft(spectrum, size)[:x.size]) + mean


def _best_lag(ref: np.ndarray, deg: np.ndarray) -> int:
    """Samples to delay ``deg`` by, from the cross-correlation of the envelopes. A lag
    above half of the reference counts as no lag."""
    max_lag = max(ref.size, deg.size) - 1
    size = 1 << (2 * max_lag + 1).bit_length()
    cross = np.fft.rfft(_envelope(ref), size) * np.conj(np.fft.rfft(_envelope(deg), size))
    correlation = np.fft.irfft(cross, size)
    lag = int(np.argmax(np.concatenate([correlation[size - max_lag:], correlation[:max_lag + 1]]))) - max_lag
    return lag if abs(lag) <= ref.size / 2.0 else 0


def _delay(x: np.ndarray, lag: int) -> np.ndarray:
    return np.concatenate([np.zeros(lag), x]) if lag > 0 else x[-lag:]


def _match_level(ref: np.ndarray, deg: np.ndarray) -> np.ndarray:
    ref_rms, deg_rms = np.sqrt(np.mean(ref ** 2)), np.sqrt(np.mean(deg ** 2))
    return deg * (ref_rms / deg_rms) if deg_rms > 0.0 else deg


# --------------------------------------------------------------- spectrograms and NSIM


def _spectrograms_db(ref: np.ndarray, deg: np.ndarray, sr: int, mode: _Mode) -> tuple[np.ndarray, np.ndarray]:
    """Gammatone spectrograms in dB above a common floor. Each frame that both signals
    have keeps the 45 dB below its louder peak."""
    levels = []
    for x in (ref, deg):
        rms = gammatone_spectrogram(x, sr, mode.num_bands, mode.max_freq)
        # 10 log10 of an amplitude, as in the reference code
        levels.append(np.maximum(10.0 * np.log10(np.where(rms == 0.0, np.finfo(float).eps, rms)), _FLOOR_DB))
    ref_db, deg_db = levels
    n = min(ref_db.shape[1], deg_db.shape[1])
    frame_floor = np.maximum(ref_db[:, :n].max(axis=0), deg_db[:, :n].max(axis=0)) - _FRAME_RANGE_DB
    ref_db[:, :n] = np.maximum(ref_db[:, :n], frame_floor)
    deg_db[:, :n] = np.maximum(deg_db[:, :n], frame_floor)
    floor = min(ref_db.min(), deg_db.min())
    return ref_db - floor, deg_db - floor


def _smooth(x: np.ndarray) -> np.ndarray:
    """3x3 Gaussian-weighted mean over the last two axes, with repeated borders."""
    padded = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
    middle = padded[..., 1:-1, :]
    sides = padded[..., :-2, :] + padded[..., 2:, :]
    return (
        _NSIM_CENTER * middle[..., 1:-1]
        + _NSIM_EDGE * (sides[..., 1:-1] + middle[..., :-2] + middle[..., 2:])
        + _NSIM_CORNER * (sides[..., :-2] + sides[..., 2:])
    )


class _Moments(NamedTuple):
    """Spectrogram patches with their local mean and variance."""

    values: np.ndarray
    mean: np.ndarray
    variance: np.ndarray


def _moments(x: np.ndarray) -> _Moments:
    mean = _smooth(x)
    return _Moments(x, mean, _smooth(x * x) - mean * mean)


def _nsim_map(ref: _Moments, deg: _Moments) -> np.ndarray:
    """Neurogram similarity of each ``[..., band, frame]`` cell, from :func:`_moments`."""
    x, mean_x, var_x = ref
    y, mean_y, var_y = deg
    mean_product = mean_x * mean_y
    covariance = _smooth(x * y) - mean_product
    intensity = (2.0 * mean_product + _NSIM_C1) / (mean_x * mean_x + mean_y * mean_y + _NSIM_C1)
    # Rounding can make the variance of a flat patch negative.
    structure = (covariance + _NSIM_C3) / (np.sqrt(np.maximum(var_x * var_y, 0.0)) + _NSIM_C3)
    return intensity * structure


def _measure(ref_patch: np.ndarray, deg_patch: np.ndarray, duration: float) -> _PatchMatch:
    nsim = _nsim_map(_moments(ref_patch), _moments(deg_patch))
    return _PatchMatch(nsim.mean(axis=1), nsim.std(axis=1, ddof=1), deg_patch.mean(axis=1), duration)


# --------------------------------------------------------------------------- patches


def _voiced(ref: np.ndarray, hop: int, num_frames: int, first_sample: int) -> np.ndarray:
    """RMS voice activity of ``num_frames`` hops. The first two hops always count as
    voiced, and later ones are unvoiced after three quiet hops in a row."""
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = ref / ref.max() * 32768.0  # the signed maximum, as in the reference code
    pcm = np.trunc(np.fmax(-32768.0, np.fmin(32767.0, scaled)))
    hops = pcm[first_sample:first_sample + num_frames * hop].reshape(num_frames, hop)
    loud = np.sqrt(np.mean(hops ** 2, axis=1)) >= _VAD_RMS
    voiced = np.ones(num_frames, dtype=bool)
    recent = np.lib.stride_tricks.sliding_window_view(loud, _VAD_SILENT_FRAMES)
    voiced[_VAD_SILENT_FRAMES - 1:] = recent.any(axis=1)
    return voiced


def _patch_starts(ref: np.ndarray, num_frames: int, hop: int, mode: _Mode) -> np.ndarray:
    """First frame of each reference patch. The patches do not overlap."""
    size = mode.patch_frames
    first = size // 2 - 1
    if not mode.voiced_patches_only:
        return np.arange(first, max(num_frames - size - 1, first + 1), size)
    count = (num_frames - first) // size
    # The reference code starts the voice activity detector at *sample* `first`.
    voiced = _voiced(ref, hop, count * size, first_sample=first).reshape(count, size)
    return first + size * np.flatnonzero(voiced.any(axis=1))


def _match_patches(
    ref_patches: np.ndarray, starts: np.ndarray, deg_patches: np.ndarray,
) -> list[tuple[int, bool]]:
    """``(degraded patch, lost)`` for each reference patch.

    Dynamic programming finds the path with the highest total similarity. The degraded
    patches on it are in strictly increasing order. A reference patch is lost when the
    path without it has a higher total.
    """
    num_deg = len(deg_patches)
    positions = np.arange(num_deg)
    radius = _SEARCH_PATCHES * ref_patches.shape[2]
    ref_moments = _moments(ref_patches)
    deg_moments = _moments(deg_patches)
    windows = [slice(max(start - radius, 0), min(start + radius + 1, num_deg)) for start in starts]

    totals = np.zeros((len(starts), num_deg))
    previous = np.zeros((len(starts), num_deg), dtype=int)
    for i, window in enumerate(windows):
        nsim = _nsim_map(_Moments(*(m[i] for m in ref_moments)), _Moments(*(m[window] for m in deg_moments)))
        similarity = nsim.mean(axis=(1, 2))
        if i == 0:
            totals[i, window] = similarity
            previous[i, window] = -1
            continue
        # The best total before each position, and the last position that has it.
        before = np.full(num_deg, -np.inf)
        before_at = np.full(num_deg, -1)
        lower = windows[i - 1].start
        best = np.maximum.accumulate(totals[i - 1, lower:])
        best_at = np.maximum.accumulate(np.where(totals[i - 1, lower:] == best, positions[lower:], -1))
        before[lower + 1:] = best[:-1]
        before_at[lower + 1:] = best_at[:-1]

        matched = similarity + before[window]
        skipped = totals[i - 1, window]
        totals[i, window] = np.maximum(matched, skipped)
        previous[i, window] = np.where(skipped > matched, positions[window], before_at[window])

    offset = windows[-1].start + int(np.argmax(totals[-1, windows[-1]]))
    path = []
    for origin in previous[::-1]:
        path.append((offset, bool(origin[offset] == offset)))
        offset = int(origin[offset])
    return path[::-1]


def _cut(x: np.ndarray, start_s: float, end_s: float, sr: int) -> np.ndarray:
    # The reference code puts the silence for a patch that runs past the end of the signal
    # before the audio, and leaves out the last sample of such a patch.
    audio = x[int(start_s * sr):min(x.size - 1, int(end_s * sr))]
    missing = int(max(end_s * sr - x.size, 0.0))
    return np.concatenate([np.zeros(missing), audio])


def _realigned_match(ref: np.ndarray, deg: np.ndarray, start_s: float, sr: int, mode: _Mode) -> _PatchMatch:
    """Compare two short signals again, after an alignment to the sample. ``start_s`` is
    the time of ``ref`` in the full signal."""
    lag = _best_lag(ref, deg)
    lag_s = lag / sr
    deg = _delay(deg, lag)
    # lag / sr * sr can be just below lag, and the reference code truncates it.
    first = max(int(lag_s * sr), 0) if ref.size < deg.size else 0
    last = min(ref.size, deg.size)
    ref, deg = ref[first:last], deg[first:last]
    start_s = start_s + max(lag_s, 0.0)
    duration = (start_s + ref.size / sr) - start_s
    return _measure(*_spectrograms_db(ref, deg, sr, mode), duration)


# -------------------------------------------------------------------------- pipeline


def _band_similarity(ref: np.ndarray, deg: np.ndarray, sr: int, mode: _Mode) -> _Similarity:
    window, hop = frame_sizes(sr)
    size = mode.patch_frames
    first = size // 2 - 1
    min_frames = size + first + (0 if mode.voiced_patches_only else 1)
    min_samples = window + (min_frames - 1) * hop
    if ref.size < min_samples:
        raise IntrusiveMetricError(
            f"reference is {ref.size / sr:.3f} s long, ViSQOL needs at least {min_samples / sr:.2f} s"
        )
    deg = _delay(deg, _best_lag(ref, deg))
    if deg.size < window:
        raise IntrusiveMetricError("degraded audio is shorter than one ViSQOL analysis window after alignment")
    deg = _match_level(ref, deg)

    ref_db, deg_db = _spectrograms_db(ref, deg, sr, mode)
    starts = _patch_starts(ref, ref_db.shape[1], hop, mode)
    starts = starts[starts - size // 2 <= deg_db.shape[1]]
    if starts.size == 0:
        raise IntrusiveMetricError("degraded audio is too short to compare with any reference patch")
    ref_patches = np.stack([ref_db[:, start:start + size] for start in starts])
    padded = np.pad(deg_db, [(0, 0), (0, size - 1)])
    deg_patches = np.moveaxis(np.lib.stride_tricks.sliding_window_view(padded, size, axis=1), 1, 0)

    # The order of these float operations decides truncated sample and frame counts.
    hop_s = hop / sr
    patch_s = hop_s * size
    matches = []
    for start, ref_patch, (offset, lost) in zip(starts, ref_patches, _match_patches(ref_patches, starts, deg_patches)):
        ref_start, deg_start = start * hop_s, offset * hop_s
        ref_end, deg_end = ref_start + patch_s, deg_start + patch_s
        match = _measure(ref_patch, deg_patches[offset], ref_end - ref_start)
        if lost:
            # The spread and the level still count, as in the reference code.
            match = replace(match, band_mean=np.zeros(mode.num_bands))
        else:
            realigned = _realigned_match(
                _cut(ref, ref_start, ref_end, sr), _cut(deg, deg_start, deg_end, sr), ref_start, sr, mode,
            )
            if realigned.similarity >= match.similarity:
                match = realigned
        matches.append(match)
    return _pool(matches, hop_s)


def _pool(matches: list[_PatchMatch], hop_s: float) -> _Similarity:
    means = np.stack([m.band_mean for m in matches])
    stds = np.stack([m.band_std for m in matches])
    frames = np.ceil(np.array([m.duration for m in matches]) / hop_s)[:, None]
    mean = means.mean(axis=0)
    total = frames.sum()
    variance = (np.sum((frames - 1) * stds ** 2 + frames * means ** 2, axis=0) - total * mean ** 2) / (total - 1)
    return _Similarity(
        mean=mean,
        lowest=np.sort(means, axis=0)[:max(1, int(len(matches) * 0.1))].mean(axis=0),
        std=np.sqrt(np.maximum(variance, 0.0)),
        degraded_level=np.mean([m.degraded_level for m in matches], axis=0),
    )


# ------------------------------------------------------------------- quality mappings


@lru_cache(maxsize=1)
def _lattice_model() -> dict[str, np.ndarray]:
    with np.load(_DATA / "visqol_speech_lattice.npz") as archive:
        return dict(archive)


def _piecewise_linear(x: np.ndarray, keypoints: np.ndarray, inverse_lengths: np.ndarray) -> np.ndarray:
    """``[..., 1 + keypoints]`` basis of a calibrator: a constant and one ramp per keypoint."""
    ramps = np.clip((x[..., None] - keypoints) * inverse_lengths, 0.0, 1.0)
    return np.concatenate([np.ones_like(ramps[..., :1]), ramps], axis=-1)


def _lattice_mos(similarity: _Similarity) -> float:
    """The TensorFlow Lattice ensemble of ViSQOL v3.3: 60 lattices of 12 features each."""
    m = _lattice_model()
    quantile = 0.5  # the model input that selects the median of the listener scores
    features = np.concatenate([
        similarity.mean, similarity.lowest, similarity.std, similarity.degraded_level, [quantile],
    ]).astype(np.float32)
    basis = _piecewise_linear(features, m["in_keypoints"], m["in_inv_lengths"])
    index = m["lattice_feature_indices"]
    corner = np.sum(basis[index] * m["lattice_calibrator_weights"], axis=-1)
    missing = m["in_has_missing"] & (features == m["in_missing_value"])
    corner = np.where(missing[index], m["lattice_calibrator_missing_output"], corner)

    # Multilinear interpolation between the 2^12 vertices, one feature at a time.
    low = 1.0 - np.minimum(np.abs(corner), 1.0)
    high = 1.0 - np.minimum(np.abs(corner - 1.0), 1.0)
    values = m["lattice_weights"]
    for feature in range(index.shape[1]):
        lower, upper = np.split(values, 2, axis=1)
        values = lower * low[:, feature, None] + upper * high[:, feature, None]

    ensemble = np.sum(values[:, 0] * m["ensemble_weights"])
    return float(_piecewise_linear(ensemble, m["out_keypoints"], m["out_inv_lengths"]) @ m["out_weights"])


def _exponential_mos(similarity: _Similarity) -> float:
    """The exponential fit to TCD-VoIP, scaled so that identical signals get 5."""
    mos = -262.847869 + np.exp(0.0154302525 * (np.mean(similarity.mean) + 361.063949))
    return float(np.clip(mos * np.float32(1.245063), 1.0, 5.0))


@lru_cache(maxsize=1)
def _svr_model() -> tuple[float, float, np.ndarray, np.ndarray]:
    """``(gamma, rho, coefficients, support vectors)`` from the libsvm text file."""
    text = gzip.decompress((_DATA / "visqol_audio_svr.txt.gz").read_bytes()).decode()
    header, vectors = text.split("SV\n", 1)
    fields = dict(line.split(" ", 1) for line in header.splitlines())
    rows = np.array([[float(cell.split(":")[-1]) for cell in line.split()] for line in vectors.splitlines()])
    return float(fields["gamma"]), float(fields["rho"]), rows[:, 0], rows[:, 1:]


def _svr_mos(similarity: _Similarity) -> float:
    """Support vector regression on the mean similarity per band."""
    gamma, rho, coefficients, vectors = _svr_model()
    kernel = np.exp(-gamma * np.sum((vectors - similarity.mean) ** 2, axis=1))
    return float(np.clip(coefficients @ kernel - rho, 1.0, 5.0))


_SPEECH_MAPPINGS = {"lattice": _lattice_mos, "exponential": _exponential_mos}


def _score(
    deg: AudioLike, sr: int, ref: AudioLike, ref_sr: int | None, mode: _Mode,
    mapping: Callable[[_Similarity], float],
) -> float:
    deg_a, ref_a, rate = load_pair(deg, sr, ref, ref_sr, target_sr=mode.sample_rate, truncate=False)
    check_finite_nonzero(ref_a, deg_a)
    if abs(deg_a.size - ref_a.size) > _DURATION_WARNING_S * rate:
        warnings.warn(
            f"reference ({ref_a.size / rate:.2f} s) and degraded ({deg_a.size / rate:.2f} s) audio differ by "
            "more than 1 s: reference patches with no degraded counterpart lower the score or are dropped",
            stacklevel=3,
        )
    similarity = _band_similarity(ref_a, deg_a, rate, mode)
    return 1.0 if np.mean(similarity.mean) < _DISSIMILAR_NSIM else mapping(similarity)


def visqol_speech(
    deg: AudioLike, sr: int, *, ref: AudioLike, ref_sr: int | None = None, mapping: str = "lattice",
) -> float:
    """ViSQOL speech-mode MOS-LQO, 1 to 5 (higher is better), at 16 kHz.

    ``mapping`` selects the step from similarity to MOS: ``"lattice"``, the default of
    ViSQOL v3.3.3, or ``"exponential"``, the fit of the same version to the mean similarity.
    ViSQOL v3.1 has other exponential coefficients, so its scores are not comparable.
    """
    if mapping not in _SPEECH_MAPPINGS:
        raise ValueError(f"mapping must be one of {sorted(_SPEECH_MAPPINGS)}, got {mapping!r}")
    return _score(deg, sr, ref, ref_sr, _SPEECH, _SPEECH_MAPPINGS[mapping])


def visqol_audio(deg: AudioLike, sr: int, *, ref: AudioLike, ref_sr: int | None = None) -> float:
    """ViSQOL audio-mode MOS-LQO, 1 to 5 (higher is better), at 48 kHz."""
    return _score(deg, sr, ref, ref_sr, _AUDIO, _svr_mos)
