"""The signal pairs of ``test/fixtures/visqol_fixture.json``: the generator scores them
with the reference code, and ``test_visqol.py`` with this package."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

AUDIO_DIR = Path(__file__).parent / "fixtures" / "audio"


def _read(name: str) -> np.ndarray:
    with wave.open(str(AUDIO_DIR / name), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16) / 32768.0


def _noisy(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(x.size)
    return x + noise * np.sqrt(np.mean(x ** 2) / np.mean(noise ** 2) / 10.0 ** (snr_db / 10.0))


def _notes(duration: float, sr: int) -> np.ndarray:
    """Decaying harmonic notes, four a second, that reach 20 kHz."""
    t = np.arange(int(duration * sr)) / sr
    f0 = 220.0 * 2.0 ** (np.array([0, 4, 7, 12, 9, 5, 2, 11])[(t * 4).astype(int) % 8] / 12.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    tone = sum(np.sin(k * phase) / k * (k * f0 < 20000.0) for k in range(1, 60))
    return 0.2 * tone * np.exp(-6.0 * (t * 4 % 1))


def _lowpass(x: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    spectrum = np.fft.rfft(x)
    spectrum[np.fft.rfftfreq(x.size, 1.0 / sr) > cutoff] = 0.0
    return np.fft.irfft(spectrum, x.size)


def _pairs(x: np.ndarray, sr: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The degradations that both modes share, as ``(reference, degraded)``."""
    n = x.size
    gap = x.copy()
    gap[n // 2:n // 2 + sr // 2] = 0.0
    return {
        "identical": (x, x),
        "noise_20db": (x, _noisy(x, 20, 1)),
        "noise_0db": (x, _noisy(x, 0, 2)),
        "late_quiet": (x, 0.3 * np.concatenate([np.zeros(1601), _noisy(x, 25, 3)])),
        "early": (x, _noisy(x, 25, 4)[2345:]),
        "lag_above_half": (x, np.concatenate([np.zeros(n // 2 + sr // 4), x])),
        "degraded_shorter": (x, _noisy(x, 25, 5)[:int(0.6 * n)]),
        "degraded_longer": (x[:int(0.6 * n)], _noisy(x, 25, 5)),
        "gap": (x, gap),
        "segment_removed": (x, np.concatenate([x[:n // 2], x[n // 2 + sr // 2:]])),
        "lowpass": (x, _lowpass(x, sr / 12.0, sr)),
        "silent_degraded": (x, np.zeros(n)),
        "unrelated": (x, np.random.default_rng(6).standard_normal(n) * 0.1),
    }


def cases() -> dict[str, tuple[str, int, np.ndarray, np.ndarray]]:
    """``{name: (mode, sample rate, reference, degraded)}``, at the rate of the mode."""
    speech, conversion = _read("demo/source.wav"), _read("demo/bicodec__aria.wav")
    clip = _read("utmost_librispeech.wav")
    paused = np.concatenate([clip, np.zeros(24000), clip])
    notes = _notes(3.0, 48000)
    out = {f"speech_{k}": ("speech", 16000, *pair) for k, pair in _pairs(speech[:80000], 16000).items()}
    out["speech_voice_conversion"] = ("speech", 16000, speech, conversion)
    out["speech_pause"] = ("speech", 16000, paused, _noisy(paused, 15, 7))
    out["speech_all_negative"] = ("speech", 16000, clip - 1.0, _noisy(clip, 15, 8) - 1.0)
    # A burst of 9 samples is loud enough for the voice activity detector. It is at the border of
    # two patches, so the first sample of the detector decides which patches count.
    burst = 0.02 * np.random.default_rng(12).standard_normal(48000)
    burst[19200:19209] = 0.99
    out["speech_burst_at_patch_border"] = ("speech", 16000, burst, _noisy(burst, 10, 13))
    # The 45 dB range of a frame acts only above full scale: the -45 dB floor hides it below.
    tone = 30000.0 * np.sin(2.0 * np.pi * 5000.0 * np.arange(32000) / 16000)
    out["speech_loud_tone"] = ("speech", 16000, tone, _noisy(tone, 80, 14))
    # The degraded signal ends one hop before the last reference patch, at sample 28480. The sample
    # that the reference code leaves out then costs one frame.
    steady = 0.1 * np.random.default_rng(15).standard_normal(32000)
    out["speech_ends_inside_patch"] = ("speech", 16000, steady, _noisy(steady, 20, 16)[:28160])
    # The patch at frame 69 starts after the last degraded frame, 64, and still counts.
    out["speech_ends_before_patch"] = ("speech", 16000, steady, _noisy(steady, 20, 17)[:21760])
    # The mean similarity is between 0.15, where the MOS becomes 1, and 0.3.
    out["speech_noise_-10db"] = ("speech", 16000, clip, _noisy(clip, -10, 18))
    # The voice activity detector scales by the largest positive sample, not by this peak.
    negative = 0.05 * np.random.default_rng(19).standard_normal(48000)
    negative[1000] = -0.99
    out["speech_negative_peak"] = ("speech", 16000, negative, _noisy(negative, 15, 20))
    out["speech_shortest"] = ("speech", 16000, clip[8000:18240], _noisy(clip, 15, 9)[8000:18240])
    out.update({f"audio_{k}": ("audio", 48000, *pair) for k, pair in _pairs(notes, 48000).items()})
    # The samples of a 16 kHz recording, read as 48 kHz audio: a real signal, not resampled.
    out["audio_recording"] = ("audio", 48000, speech, _noisy(speech, 25, 10))
    out["audio_shortest"] = ("audio", 48000, notes[4800:50880], _noisy(notes, 15, 11)[4800:50880])
    return out
