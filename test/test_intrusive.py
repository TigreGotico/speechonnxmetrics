"""Tests for the intrusive (reference-based) metrics.

STOI/ESTOI parity is checked against a fixture of pystoi outputs committed at
``test/fixtures/stoi_fixture.json`` (regenerate with
``test/fixtures/generate_stoi_fixture.py``) — pystoi is a test-only oracle, never a
declared runtime dependency (see ``pyproject.toml``'s ``test`` extra).
"""
from __future__ import annotations

import json
import warnings
import wave
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp import kaiser_resample
from speechonnxmetrics.intrusive import (
    IntrusiveMetricError,
    estoi,
    lsd,
    log_f0_rmse,
    mcd,
    mel_l1,
    msd,
    sdr,
    si_sdr,
    snr,
    stoi,
    vuv_error,
)

SR = 16000
FIXTURE_DIR = Path(__file__).parent / "fixtures"
FIXTURE = json.loads((FIXTURE_DIR / "stoi_fixture.json").read_text())
FIXTURE_SR = FIXTURE["sr"]  # 10 kHz — the STOI standard rate; fixture audio is pre-resampled to it

# Parity tolerance for cases scored at the fixture's native 10 kHz (no resampling on
# either side): the VAD, band-decomposition and correlation math match pystoi to
# floating-point precision — verified directly against pystoi.utils intermediates
# (removed-silent-frames output and per-band envelope matrices agree to ~1e-6, and the
# final scores to ~1e-9) once both implementations operate on identical input samples.
_STOI_ATOL = 1e-4
# pystoi's row_col_normalize adds EPS * np.random.standard_normal jitter purely to
# avoid dividing by a zero-variance row/column; we add a deterministic epsilon
# instead (see stoi.py's estoi() docstring), so ESTOI values differ by up to a few
# 1e-4 rather than agreeing to float precision like STOI does.
_ESTOI_ATOL = 3e-4


def _read_fixture_wav(name: str) -> np.ndarray:
    with wave.open(str(FIXTURE_DIR / "audio" / name), "rb") as wf:
        assert wf.getframerate() == FIXTURE_SR
        raw = wf.readframes(wf.getnframes())
    return (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0)


def _synthetic_speechlike(duration: float, sr: int, seed: int) -> np.ndarray:
    """A stationary harmonic stack — kept only as a pure-arithmetic regression
    anchor; not representative of real speech (see the fixture generator's
    docstring). Real degradation curves are covered by the fixture's ``real*`` cases,
    built from genuine codec/voice-conversion output on real speech."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sr)) / sr
    f0 = 110 + 30 * np.sin(2 * np.pi * (0.4 + 0.1 * rng.random()) * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    harmonics = sum(np.sin(k * phase) / k for k in range(1, 8))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * (2.5 + rng.random()) * t)
    return (0.2 * harmonics * env).astype(np.float32)


def _speechlike(duration: float, sr: int, seed: int) -> np.ndarray:
    return _synthetic_speechlike(duration, sr, seed)


def _noisy(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(x.size).astype(np.float32)
    noise *= np.sqrt(np.mean(x ** 2) / (10 ** (snr_db / 10))) / (np.std(noise) + 1e-9)
    return x + noise


def _sine(freq: float, duration: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(sr * duration)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _fixture_pair(case: dict) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct the (deg, ref) pair a fixture case was scored on, at FIXTURE_SR."""
    kind = case["kind"]
    if kind == "real":
        return _read_fixture_wav(case["deg_file"]), _read_fixture_wav(case["ref_file"])
    if kind == "real_noisy":
        ref = _read_fixture_wav(case["ref_file"])
        return _noisy(ref, case["snr_db"], seed=case["snr_db"] + 1000), ref
    if kind == "real_identical":
        ref = _read_fixture_wav(case["ref_file"])
        return ref, ref
    if kind == "synthetic":
        ref = _synthetic_speechlike(2.0, FIXTURE_SR, case["seed"])
        return _noisy(ref, case["snr_db"], seed=case["seed"] + 100), ref
    raise ValueError(f"unknown fixture case kind: {kind!r}")


# ---------------------------------------------------------------------------- STOI

class TestSTOI:
    @pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['kind']}-{c.get('deg_file', c.get('snr_db'))}")
    def test_matches_pystoi_fixture(self, case):
        deg, ref = _fixture_pair(case)
        assert stoi(deg, FIXTURE_SR, ref=ref) == pytest.approx(case["stoi"], abs=_STOI_ATOL)
        assert estoi(deg, FIXTURE_SR, ref=ref) == pytest.approx(case["estoi"], abs=_ESTOI_ATOL)

    @pytest.mark.parametrize("metric", [stoi, estoi], ids=["stoi", "estoi"])
    @pytest.mark.parametrize("input_sr", [16000, 22050, 44100])
    def test_score_is_stable_across_input_sample_rates(self, metric, input_sr):
        """Callers pass whatever rate their audio happens to be at, so the resample
        path into STOI's 10 kHz analysis rate must not move the score.

        The pystoi fixture deliberately uses audio pre-resampled to 10 kHz, to test
        the STOI math without conflating it with resampler differences — which leaves
        the resample path itself uncovered. This is that coverage: the score at the
        fixture's native rate is the reference, and upsampling the same content to a
        higher rate and letting the metric resample back must reproduce it.
        """
        ref = _read_fixture_wav("source.wav")
        deg = _read_fixture_wav("facodec_aria.wav")
        native = metric(deg, FIXTURE_SR, ref=ref)
        up = metric(
            kaiser_resample(deg, FIXTURE_SR, input_sr), input_sr,
            ref=kaiser_resample(ref, FIXTURE_SR, input_sr),
        )
        assert up == pytest.approx(native, abs=2e-3)

    def test_identical_signals_give_one(self):
        x = _speechlike(2.0, SR, 0)
        assert stoi(x, SR, ref=x) == pytest.approx(1.0, abs=1e-6)

    def test_stereo_input_is_downmixed(self):
        x = _speechlike(2.0, SR, 0)
        y = _noisy(x, 10, 1)
        stereo_x = np.stack([x, x], axis=1)
        stereo_y = np.stack([y, y], axis=1)
        assert stoi(stereo_y, SR, ref=stereo_x) == pytest.approx(stoi(y, SR, ref=x), abs=1e-6)

    def test_all_zero_reference_raises(self):
        y = _speechlike(2.0, SR, 0)
        with pytest.raises(IntrusiveMetricError):
            stoi(y, SR, ref=np.zeros_like(y))

    def test_nan_in_reference_raises(self):
        x = _speechlike(2.0, SR, 0).copy()
        x[10] = np.nan
        y = _speechlike(2.0, SR, 0)
        with pytest.raises(IntrusiveMetricError):
            stoi(y, SR, ref=x)

    def test_signal_shorter_than_one_analysis_frame_raises(self):
        x = _sine(220, 0.005)  # far below one 256-sample @10kHz STOI frame
        with pytest.raises(IntrusiveMetricError):
            stoi(x, SR, ref=x)

    def test_sample_rate_mismatch_is_resampled_not_errored(self):
        x = _speechlike(2.0, SR, 0)
        y = _noisy(x, 10, 1)
        x_8k = x[::2].copy()
        assert stoi(y, SR, ref=x_8k, ref_sr=SR // 2) == pytest.approx(stoi(y, SR, ref=x), abs=0.05)

    def test_length_mismatch_within_tolerance_truncates_with_warning(self):
        x = _speechlike(2.0, SR, 0)
        y = np.concatenate([x, x[: int(0.2 * x.size)]])  # 1.2x -> above warn ratio, below raise ratio
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stoi(y, SR, ref=x)
        assert any("truncat" in str(w.message) for w in caught)

    def test_length_mismatch_beyond_2x_raises(self):
        x = _speechlike(0.5, SR, 0)
        y = _speechlike(2.0, SR, 0)
        with pytest.raises(IntrusiveMetricError):
            stoi(y, SR, ref=x)


# ------------------------------------------------------------------------------ SI-SDR

class TestSISDR:
    def test_scale_invariance(self):
        rng = np.random.default_rng(0)
        ref = rng.standard_normal(SR).astype(np.float32)
        deg = ref + 0.1 * rng.standard_normal(SR).astype(np.float32)
        base = si_sdr(deg, SR, ref=ref)
        for c in (0.01, 0.5, 2.0, 100.0, -3.0):
            assert si_sdr((c * deg).astype(np.float32), SR, ref=ref) == pytest.approx(base, abs=1e-6)

    def test_hand_computed_orthogonal_case(self):
        # ref and error are orthogonal unit-ish vectors -> target energy == deg energy
        # projected onto ref, exactly computable by hand.
        ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        deg = np.array([2.0, 1.0, 0.0, 0.0], dtype=np.float32)  # alpha=2, residual=[0,1,0,0]
        # target energy = alpha^2 * ||ref||^2 = 4, residual energy = 1 -> 10*log10(4) dB
        assert si_sdr(deg, SR, ref=ref) == pytest.approx(10 * np.log10(4.0), abs=1e-6)

    def test_perfect_estimate_is_capped_not_infinite(self):
        ref = np.random.default_rng(1).standard_normal(1000).astype(np.float32)
        value = si_sdr((5.0 * ref).astype(np.float32), SR, ref=ref)
        assert np.isfinite(value)
        assert value == pytest.approx(100.0)

    def test_identical_inputs(self):
        ref = np.random.default_rng(2).standard_normal(1000).astype(np.float32)
        assert np.isfinite(si_sdr(ref, SR, ref=ref))

    def test_all_zero_reference_raises(self):
        deg = np.ones(1000, dtype=np.float32)
        with pytest.raises(IntrusiveMetricError):
            si_sdr(deg, SR, ref=np.zeros(1000, dtype=np.float32))

    def test_all_zero_degraded_is_finite(self):
        ref = np.random.default_rng(3).standard_normal(1000).astype(np.float32)
        value = si_sdr(np.zeros(1000, dtype=np.float32), SR, ref=ref)
        assert np.isfinite(value)

    def test_nan_in_degraded_raises(self):
        ref = np.ones(1000, dtype=np.float32)
        deg = ref.copy()
        deg[5] = np.inf
        with pytest.raises(IntrusiveMetricError):
            si_sdr(deg, SR, ref=ref)

    def test_single_sample_inputs(self):
        assert np.isfinite(si_sdr(np.array([2.0], dtype=np.float32), SR, ref=np.array([1.0], dtype=np.float32)))

    def test_stereo_input(self):
        rng = np.random.default_rng(4)
        ref = rng.standard_normal(1000).astype(np.float32)
        deg = ref + 0.1 * rng.standard_normal(1000).astype(np.float32)
        stereo_ref = np.stack([ref, ref], axis=1)
        stereo_deg = np.stack([deg, deg], axis=1)
        assert si_sdr(stereo_deg, SR, ref=stereo_ref) == pytest.approx(si_sdr(deg, SR, ref=ref), abs=1e-5)

    def test_length_mismatch_beyond_2x_raises(self):
        ref = np.ones(1000, dtype=np.float32)
        deg = np.ones(100, dtype=np.float32)
        with pytest.raises(IntrusiveMetricError):
            si_sdr(deg, SR, ref=ref)


class TestSDRAndSNR:
    def test_sdr_hand_computed(self):
        ref = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        deg = np.array([1.0, 2.0, 4.0], dtype=np.float32)  # error energy = 1, signal energy = 14
        assert sdr(deg, SR, ref=ref) == pytest.approx(10 * np.log10(14.0), abs=1e-6)

    def test_snr_matches_sdr_single_reference(self):
        rng = np.random.default_rng(5)
        ref = rng.standard_normal(1000).astype(np.float32)
        deg = ref + 0.2 * rng.standard_normal(1000).astype(np.float32)
        assert snr(deg, SR, ref=ref) == pytest.approx(sdr(deg, SR, ref=ref), abs=1e-9)

    def test_identical_inputs_capped(self):
        ref = np.random.default_rng(6).standard_normal(1000).astype(np.float32)
        assert sdr(ref, SR, ref=ref) == pytest.approx(100.0)

    def test_all_zero_reference_raises(self):
        with pytest.raises(IntrusiveMetricError):
            sdr(np.ones(100, dtype=np.float32), SR, ref=np.zeros(100, dtype=np.float32))


# -------------------------------------------------------------------------------- MCD

class TestMCD:
    def test_identical_signals_give_zero(self):
        x = _speechlike(1.0, SR, 0)
        assert mcd(x, SR, ref=x) == pytest.approx(0.0, abs=1e-6)
        assert mcd(x, SR, ref=x, align="frame") == pytest.approx(0.0, abs=1e-6)

    def test_dtw_and_frame_aligned_agree_when_already_aligned(self):
        x = _speechlike(1.0, SR, 0)
        y = _noisy(x, 15, 1)
        assert mcd(y, SR, ref=x, align="dtw") == pytest.approx(mcd(y, SR, ref=x, align="frame"), rel=0.4)

    def test_known_reference_pair_value(self):
        # A one-semitone pitch shift is a small, stable spectral-envelope perturbation
        # relative to the gross spectral mismatch of additive white noise at 0 dB SNR —
        # a hand-verifiable ordering.
        x = _sine(220, 1.0)
        pitch_shifted = mcd(_sine(233.08, 1.0), SR, ref=x)
        noisy = mcd(_noisy(x, 0, 1), SR, ref=x)
        assert 0.0 < pitch_shifted < noisy

    def test_fixture_pair_matches_reference_scale(self):
        # Oracle: a real source clip vs its FAcodec resynthesis must land in the
        # single-digit-to-low-teens dB band that trusted MCD implementations report on
        # the same two wavs — pymcd (WORLD/SPTK mel-generalised cepstra, dtw) gives
        # 6.50 dB and mel_cepstral_distance (a pure DCT-of-log-mel recipe like ours,
        # M=20) gives 7.92 dB. Our 80-mel DCT frontend differs from both, so we match
        # order of magnitude, not bit-parity. The tight bound below is a regression pin
        # against the pre-fix orthonormal-DCT bug, which returned ~66 dB here.
        deg = _read_fixture_wav("facodec_aria.wav")
        ref = _read_fixture_wav("source.wav")
        value = mcd(deg, FIXTURE_SR, ref=ref)
        assert 4.0 < value < 14.0
        assert value == pytest.approx(10.46, rel=0.02)

    def test_amplitude_scale_invariance_and_c0_sensitivity(self):
        # Real (full-scale) speech so the mel floor does not distort the comparison the
        # way it would for near-silent synthetic tones. With c0 (log energy) excluded,
        # MCD compares spectral shape and is ~invariant to a global amplitude scale
        # applied to BOTH signals.
        deg = _read_fixture_wav("facodec_aria.wav")
        ref = _read_fixture_wav("source.wav")
        base = mcd(deg, FIXTURE_SR, ref=ref)
        assert mcd(1.5 * deg, FIXTURE_SR, ref=1.5 * ref) == pytest.approx(base, rel=0.05)
        # With c0 included, scaling only ONE signal changes its energy coefficient and
        # must move the result well beyond the two-sided-scale residual.
        base_c0 = mcd(deg, FIXTURE_SR, ref=ref, include_c0=True)
        both_c0 = mcd(1.5 * deg, FIXTURE_SR, ref=1.5 * ref, include_c0=True)
        one_c0 = mcd(3.0 * deg, FIXTURE_SR, ref=ref, include_c0=True)
        assert both_c0 == pytest.approx(base_c0, rel=0.05)
        assert abs(one_c0 - base_c0) > 2.0

    def test_monotonic_in_added_noise(self):
        x = _speechlike(1.0, SR, 0)
        rng = np.random.default_rng(3)
        vals = [
            mcd((x + lvl * rng.standard_normal(x.size).astype(np.float32)), SR, ref=x)
            for lvl in (0.005, 0.02, 0.08, 0.3)
        ]
        assert vals == sorted(vals)
        assert vals[0] < vals[-1]

    def test_noisier_signal_gives_larger_mcd(self):
        x = _speechlike(1.0, SR, 0)
        mild = mcd(_noisy(x, 30, 1), SR, ref=x)
        harsh = mcd(_noisy(x, 0, 1), SR, ref=x)
        assert harsh > mild

    def test_invalid_align_raises(self):
        x = _speechlike(1.0, SR, 0)
        with pytest.raises(ValueError):
            mcd(x, SR, ref=x, align="bogus")

    def test_all_zero_reference_raises(self):
        x = _speechlike(1.0, SR, 0)
        with pytest.raises(IntrusiveMetricError):
            mcd(x, SR, ref=np.zeros_like(x))

    def test_signal_shorter_than_one_frame_raises(self):
        x = np.zeros(100, dtype=np.float32) + 1.0
        with pytest.raises(IntrusiveMetricError):
            mcd(x, SR, ref=x)

    def test_include_c0_changes_result(self):
        x = _speechlike(1.0, SR, 0)
        y = _noisy(x, 10, 1)
        assert mcd(y, SR, ref=x, include_c0=True) != pytest.approx(mcd(y, SR, ref=x, include_c0=False))


# ------------------------------------------------------------------- log_f0_rmse / vuv

class TestF0Metrics:
    def test_identical_tone_zero_rmse_zero_vuv_error(self):
        x = _sine(220, 1.0)
        assert log_f0_rmse(x, SR, ref=x) == pytest.approx(0.0, abs=1e-3)
        assert vuv_error(x, SR, ref=x) == pytest.approx(0.0, abs=1e-6)

    def test_known_octave_shift(self):
        x = _sine(220, 1.0)
        y = _sine(440, 1.0)
        assert log_f0_rmse(y, SR, ref=x) == pytest.approx(np.log(2.0), abs=0.05)

    def test_silence_vs_tone_gives_full_vuv_error(self):
        x = _sine(220, 1.0)
        y = np.zeros_like(x) + 1e-6  # near-silent but non-zero, avoids the ref-silence guard
        assert vuv_error(y, SR, ref=x) == pytest.approx(1.0, abs=0.05)

    def test_all_zero_reference_raises(self):
        x = _sine(220, 1.0)
        with pytest.raises(IntrusiveMetricError):
            log_f0_rmse(x, SR, ref=np.zeros_like(x))
        with pytest.raises(IntrusiveMetricError):
            vuv_error(x, SR, ref=np.zeros_like(x))

    def test_no_common_voiced_frame_raises(self):
        tone = _sine(220, 1.0)
        silence = np.zeros_like(tone) + 1e-6
        with pytest.raises(IntrusiveMetricError):
            log_f0_rmse(silence, SR, ref=tone)

    def test_signal_shorter_than_one_frame_raises(self):
        x = np.ones(50, dtype=np.float32) * 0.1
        with pytest.raises(IntrusiveMetricError):
            log_f0_rmse(x, SR, ref=x)
        with pytest.raises(IntrusiveMetricError):
            vuv_error(x, SR, ref=x)


# ---------------------------------------------------------------------- spectral (LSD/MSD/mel_l1)

class TestSpectralDistances:
    @pytest.mark.parametrize("metric", [lsd, msd, mel_l1])
    def test_identical_signals_give_zero(self, metric):
        x = _speechlike(1.0, SR, 0)
        assert metric(x, SR, ref=x) == pytest.approx(0.0, abs=1e-4)

    @pytest.mark.parametrize("metric", [lsd, msd, mel_l1])
    def test_monotonic_increase_with_noise(self, metric):
        x = _speechlike(1.0, SR, 0)
        none = metric(x, SR, ref=x)
        mild = metric(_noisy(x, 30, 1), SR, ref=x)
        harsh = metric(_noisy(x, 0, 1), SR, ref=x)
        assert none < mild < harsh

    @pytest.mark.parametrize("metric", [lsd, msd, mel_l1])
    def test_all_zero_reference_raises(self, metric):
        x = _speechlike(1.0, SR, 0)
        with pytest.raises(IntrusiveMetricError):
            metric(x, SR, ref=np.zeros_like(x))

    @pytest.mark.parametrize("metric", [lsd, msd, mel_l1])
    def test_nan_in_degraded_raises(self, metric):
        x = _speechlike(1.0, SR, 0)
        y = x.copy()
        y[0] = np.nan
        with pytest.raises(IntrusiveMetricError):
            metric(y, SR, ref=x)

    @pytest.mark.parametrize("metric", [lsd, msd, mel_l1])
    def test_signal_shorter_than_one_frame_raises(self, metric):
        x = np.ones(50, dtype=np.float32) * 0.1
        with pytest.raises(IntrusiveMetricError):
            metric(x, SR, ref=x)

    @pytest.mark.parametrize("metric", [lsd, msd, mel_l1])
    def test_single_sample_inputs_raise(self, metric):
        x = np.array([0.5], dtype=np.float32)
        with pytest.raises(IntrusiveMetricError):
            metric(x, SR, ref=x)

    @pytest.mark.parametrize("metric", [lsd, msd, mel_l1])
    def test_stereo_input(self, metric):
        x = _speechlike(1.0, SR, 0)
        y = _noisy(x, 15, 1)
        stereo_x, stereo_y = np.stack([x, x], axis=1), np.stack([y, y], axis=1)
        assert metric(stereo_y, SR, ref=stereo_x) == pytest.approx(metric(y, SR, ref=x), abs=1e-4)


# -------------------------------------------------------------------- shared adversarial matrix

ALL_METRICS = [stoi, estoi, si_sdr, sdr, snr, mcd, log_f0_rmse, vuv_error, lsd, msd, mel_l1]
# log_f0_rmse is undefined (by design, see TestF0Metrics.test_no_common_voiced_frame_raises)
# when the degraded signal has no voiced frame at all, as an all-zero signal never does.
_SUPPORTS_ALL_ZERO_DEGRADED = [m for m in ALL_METRICS if m is not log_f0_rmse]


class TestSharedAdversarialCases:
    @pytest.mark.parametrize("metric", _SUPPORTS_ALL_ZERO_DEGRADED)
    def test_all_zero_degraded_does_not_raise_or_nan(self, metric):
        x = _speechlike(1.0, SR, 0)
        value = metric(np.zeros_like(x), SR, ref=x)
        assert np.isfinite(value)

    def test_all_zero_degraded_log_f0_rmse_raises(self):
        x = _speechlike(1.0, SR, 0)
        with pytest.raises(IntrusiveMetricError):
            log_f0_rmse(np.zeros_like(x), SR, ref=x)

    @pytest.mark.parametrize("metric", ALL_METRICS)
    def test_sample_rate_mismatch_resamples_instead_of_raising(self, metric):
        x = _speechlike(1.0, SR, 0)
        y = _noisy(x, 15, 1)
        x_8k = x[::2].copy()
        assert np.isfinite(metric(y, SR, ref=x_8k, ref_sr=SR // 2))

    @pytest.mark.parametrize("metric", ALL_METRICS)
    def test_length_mismatch_beyond_2x_raises(self, metric):
        x = _speechlike(0.5, SR, 0)
        y = _speechlike(2.0, SR, 0)
        with pytest.raises(IntrusiveMetricError):
            metric(y, SR, ref=x)


def test_si_sdr_channels_first_pair_raises():
    rng = np.random.RandomState(0)
    ref = (rng.randn(16000) * 0.1).astype(np.float32)
    deg = ref + (rng.randn(16000) * 0.01).astype(np.float32)
    assert round(si_sdr(deg, 16000, ref=ref), 2) == 19.92
    with pytest.raises(ValueError, match="channels-first"):
        si_sdr(np.stack([deg, deg]), 16000, ref=np.stack([ref, ref]))


class TestSiSdrSilentEstimate:
    def test_all_zero_estimate_gives_the_floor(self):
        x = _speechlike(1.0, SR, 0)
        assert si_sdr(np.zeros_like(x), SR, ref=x) == -100.0

    def test_estimate_orthogonal_to_the_reference_gives_the_floor(self):
        ref = np.array([1.0, 0.0, 1.0, 0.0] * 250, dtype=np.float32)
        deg = np.array([0.0, 1.0, 0.0, -1.0] * 250, dtype=np.float32)
        assert si_sdr(deg, SR, ref=ref) == -100.0

    def test_identical_signals_keep_the_cap(self):
        x = _speechlike(1.0, SR, 0)
        assert si_sdr(x, SR, ref=x) == 100.0

    def test_all_zero_estimate_is_0_db_for_sdr_and_snr(self):
        x = _speechlike(1.0, SR, 0)
        silent = np.zeros_like(x)
        assert sdr(silent, SR, ref=x) == pytest.approx(0.0, abs=1e-6)
        assert snr(silent, SR, ref=x) == pytest.approx(0.0, abs=1e-6)


class TestQuietReferenceEpsilon:
    @pytest.mark.xfail(
        strict=True, reason="TigreGotico/speechonnxmetrics#20", raises=AssertionError
    )
    def test_si_sdr_is_scale_invariant_for_independent_noise(self):
        rng = np.random.default_rng(0)
        ref = rng.standard_normal(SR).astype(np.float32)
        noise = rng.standard_normal(SR).astype(np.float32)
        base = si_sdr((1e-14 * noise).astype(np.float32), SR, ref=ref)
        for amplitude in (1e-15, 1e-16, 1e-20):
            value = si_sdr((amplitude * noise).astype(np.float32), SR, ref=ref)
            assert value == pytest.approx(base, abs=1e-6)

    @pytest.mark.xfail(
        strict=True, reason="TigreGotico/speechonnxmetrics#20", raises=AssertionError
    )
    def test_all_zero_estimate_is_0_db_for_a_quiet_reference(self):
        rng = np.random.default_rng(0)
        ref = (1e-20 * rng.standard_normal(SR)).astype(np.float32)
        silent = np.zeros_like(ref)
        assert sdr(silent, SR, ref=ref) == pytest.approx(0.0, abs=1e-6)
        assert snr(silent, SR, ref=ref) == pytest.approx(0.0, abs=1e-6)

    def test_sdr_lower_clip_is_minus_100_db(self):
        ref = np.full(SR, 1e-8, dtype=np.float32)
        deg = np.ones(SR, dtype=np.float32)
        assert sdr(deg, SR, ref=ref) == -100.0
