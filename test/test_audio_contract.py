"""The "audio in" contract of ``load_audio``: one test per input case.

The speech ONNX libraries share this list of cases, so that the same audio gives the
same float32 mono samples in each of them. Array cases go through
``load_audio(x, sample_rate=16000)`` and file cases go through ``load_audio(path)``.

The three write cases of the list (``write_roundtrip``, ``write_nan`` and
``write_int16_array``) do not apply: this library has no audio writer.
"""
from __future__ import annotations

import wave

import numpy as np
import pytest
import scipy.io.wavfile

from speechonnxmetrics._dsp.audio import AudioLoadError, load_audio

SR = 16000


def _tone(freq: float, sr: int = SR, amp: float = 0.5, duration: float = 1.0) -> np.ndarray:
    t = np.arange(int(sr * duration)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def _amplitude(x: np.ndarray, freq: float, sr: int) -> float:
    """Amplitude of the ``freq`` component of ``x``, without the 50 ms at each edge."""
    edge = sr // 20
    t = np.arange(len(x))[edge:-edge] / sr
    window = np.hanning(len(t))
    spectrum = np.sum(x[edge:-edge] * window * np.exp(-2j * np.pi * freq * t))
    return float(2 * np.abs(spectrum) / np.sum(window))


def _write_pcm(path, frames: bytes, sample_width: int, channels: int = 1, sr: int = SR):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sr)
        wf.writeframes(frames)
    return path


def _assert_audio(result, expected: np.ndarray, atol: float = 1e-6, sr: int = SR):
    x, out_sr = result
    assert out_sr == sr
    assert x.dtype == np.float32
    assert x.shape == expected.shape
    np.testing.assert_allclose(x, expected, rtol=0, atol=atol)


TONE = _tone(440)
LEFT, RIGHT = _tone(440), _tone(1000, amp=0.25)
STEREO = np.stack([LEFT, RIGHT], axis=1)
MONO_OF_STEREO = (LEFT + RIGHT) / 2


# --------------------------------------------------------------------------- arrays

def test_dtype_float32():
    _assert_audio(load_audio(TONE.astype(np.float32), sample_rate=SR), TONE)


def test_dtype_float64():
    _assert_audio(load_audio(TONE.astype(np.float64), sample_rate=SR), TONE)


def test_dtype_int16():
    x = np.round(TONE * 32768).astype(np.int16)
    _assert_audio(load_audio(x, sample_rate=SR), TONE, atol=0.51 / 32768)


def test_dtype_int32():
    x = np.round(TONE * 2147483648).astype(np.int32)
    _assert_audio(load_audio(x, sample_rate=SR), TONE)


def test_dtype_uint8():
    x = np.round(TONE * 128 + 128).astype(np.uint8)
    _assert_audio(load_audio(x, sample_rate=SR), TONE, atol=0.51 / 128)


def test_int16_stereo():
    x = np.round(STEREO * 32768).astype(np.int16)
    _assert_audio(load_audio(x, sample_rate=SR), MONO_OF_STEREO, atol=0.51 / 32768)


def test_int16_one_channel():
    x = np.round(TONE * 32768).astype(np.int16)[:, None]
    _assert_audio(load_audio(x, sample_rate=SR), TONE, atol=0.51 / 32768)


def test_float32_stereo():
    _assert_audio(load_audio(STEREO.astype(np.float32), sample_rate=SR), MONO_OF_STEREO)


def test_float32_one_channel():
    _assert_audio(load_audio(TONE.astype(np.float32)[:, None], sample_rate=SR), TONE)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
@pytest.mark.parametrize("channels", [1, 2])
def test_channels_first(channels, dtype):
    scale = 32767 if dtype == np.int16 else 1
    x = (STEREO[:, :channels] * scale).astype(dtype).T
    with pytest.raises(AudioLoadError, match="channels-first"):
        load_audio(x, sample_rate=SR)


def test_array_without_rate():
    with pytest.raises(AudioLoadError, match="sample_rate is required"):
        load_audio(TONE.astype(np.float32))


def test_nan_sample():
    x = TONE.astype(np.float32)
    x[5] = np.nan
    with pytest.raises(AudioLoadError, match="NaN/inf"):
        load_audio(x, sample_rate=SR)


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_inf_sample(value):
    x = TONE.astype(np.float32)
    x[5] = value
    with pytest.raises(AudioLoadError, match="NaN/inf"):
        load_audio(x, sample_rate=SR)


def test_empty_array():
    x = np.zeros(0, np.float32)
    _assert_audio(load_audio(x, sample_rate=SR), x)
    _assert_audio(load_audio(x, sample_rate=48000, target_sr=SR), x)


def test_one_sample():
    x = np.array([0.25], np.float32)
    _assert_audio(load_audio(x, sample_rate=SR), x)
    resampled, _ = load_audio(x, sample_rate=48000, target_sr=SR)
    assert resampled.shape == (1,)


def test_zeros():
    x = np.zeros(SR, np.float32)
    _assert_audio(load_audio(x, sample_rate=SR), x, atol=0)
    _assert_audio(load_audio(x, sample_rate=SR, target_sr=8000), x[:8000], atol=0, sr=8000)


def test_dc_offset():
    x = np.full(48000, 0.3, np.float32)
    _assert_audio(load_audio(x, sample_rate=48000), x, atol=0, sr=48000)
    resampled, _ = load_audio(x, sample_rate=48000, target_sr=SR)
    np.testing.assert_allclose(resampled[800:-800], 0.3, rtol=0, atol=1e-3)


def test_clipped():
    x = np.clip(_tone(440, amp=3.0), -1, 1).astype(np.float32)
    _assert_audio(load_audio(x, sample_rate=SR), x, atol=0)


def test_readonly_array():
    x = np.round(TONE * 32768).astype(np.int16)
    x.flags.writeable = False
    _assert_audio(load_audio(x, sample_rate=SR), TONE, atol=0.51 / 32768)


def test_noncontiguous_array():
    x = STEREO.astype(np.float32)[:, 1]
    assert not x.flags.c_contiguous
    _assert_audio(load_audio(x, sample_rate=SR), RIGHT)


@pytest.mark.parametrize("target_sr", [None, 8000])
@pytest.mark.parametrize("source", [
    TONE.astype(np.float32), TONE, (TONE * 32767).astype(np.int16), STEREO.astype(np.float32),
], ids=["float32", "float64", "int16", "float32_stereo"])
def test_caller_array_unmodified(source, target_sr):
    x = source.copy()
    load_audio(x, sample_rate=SR, target_sr=target_sr)
    np.testing.assert_array_equal(x, source)


# --------------------------------------------------------------------------- resampling

@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000])
def test_resample_length_and_level(sr):
    x, out_sr = load_audio(_tone(1000, sr=sr), sample_rate=sr, target_sr=SR)
    assert out_sr == SR
    assert abs(len(x) - SR) <= 1
    assert _amplitude(x, 1000, SR) == pytest.approx(0.5, abs=0.005)
    # the same samples at the same time: a shift of one input sample moves this tone by 0.06 or more
    np.testing.assert_allclose(x[800:-800], _tone(1000)[800 : len(x) - 800], atol=0.005)
    # one second of audio: the bins of the spectrum are 1 Hz apart
    assert abs(int(np.argmax(np.abs(np.fft.rfft(x, SR)))) - 1000) <= 1


@pytest.mark.parametrize(("sr", "freq"), [(48000, 11000), (44100, 11000), (22050, 9500)])
def test_resample_tone_above_nyquist(sr, freq):
    x, _ = load_audio(_tone(freq, sr=sr), sample_rate=sr, target_sr=SR)
    assert len(x) == SR
    # the edges hold the transient of a tone that starts and stops at once
    assert np.sqrt(np.mean(x[800:-800] ** 2)) < 1e-3


# 7 kHz is in the transition band of the torchaudio kernel, which takes 1.6 dB off it
@pytest.mark.parametrize(("sr", "target_sr", "freq", "expected"), [
    (8000, 16000, 3000, 0.5), (16000, 24000, 7000, 0.417),
])
def test_upsample_imaging(sr, target_sr, freq, expected):
    x, _ = load_audio(_tone(freq, sr=sr), sample_rate=sr, target_sr=target_sr)
    level = _amplitude(x, freq, target_sr)
    image = _amplitude(x, sr - freq, target_sr)
    assert level == pytest.approx(expected, abs=0.005)
    assert 20 * np.log10(image / level) < -40


# --------------------------------------------------------------------------- files

def test_wav_8bit(tmp_path):
    frames = np.round(TONE * 128 + 128).astype(np.uint8).tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=1)
    _assert_audio(load_audio(path), TONE, atol=0.51 / 128)


def test_wav_16bit(tmp_path):
    frames = np.round(TONE * 32768).astype("<i2").tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=2)
    _assert_audio(load_audio(path), TONE, atol=0.51 / 32768)


def test_wav_32bit_int(tmp_path):
    frames = np.round(TONE * 2147483648).astype("<i4").tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=4)
    _assert_audio(load_audio(path), TONE)


def test_wav_24bit(tmp_path):
    pytest.importorskip("soundfile", reason="the stdlib reader has no 24-bit support")
    samples = np.round(TONE * 8388608).astype("<i4")
    frames = samples.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    path = _write_pcm(tmp_path / "a.wav", frames, sample_width=3)
    _assert_audio(load_audio(path), TONE)


def test_wav_float32(tmp_path):
    pytest.importorskip("soundfile", reason="the stdlib reader has no float support")
    path = tmp_path / "a.wav"
    scipy.io.wavfile.write(path, SR, TONE.astype(np.float32))
    _assert_audio(load_audio(path), TONE)


def test_wav_float64(tmp_path):
    pytest.importorskip("soundfile", reason="the stdlib reader has no float support")
    path = tmp_path / "a.wav"
    scipy.io.wavfile.write(path, SR, TONE.astype(np.float64))
    _assert_audio(load_audio(path), TONE)


def test_wav_stereo(tmp_path):
    frames = np.round(STEREO * 32768).astype("<i2").tobytes()
    path = _write_pcm(tmp_path / "16bit.wav", frames, sample_width=2, channels=2)
    _assert_audio(load_audio(path), MONO_OF_STEREO, atol=0.51 / 32768)
    frames = np.round(STEREO * 128 + 128).astype(np.uint8).tobytes()
    path = _write_pcm(tmp_path / "8bit.wav", frames, sample_width=1, channels=2)
    _assert_audio(load_audio(path), MONO_OF_STEREO, atol=0.51 / 128)


def test_wav_wrong_extension(tmp_path):
    frames = np.round(TONE * 32768).astype("<i2").tobytes()
    path = _write_pcm(tmp_path / "a.txt", frames, sample_width=2)
    _assert_audio(load_audio(path), TONE, atol=0.51 / 32768)


def test_wav_zero_frames(tmp_path):
    path = _write_pcm(tmp_path / "a.wav", b"", sample_width=2, sr=22050)
    _assert_audio(load_audio(path), np.zeros(0), sr=22050)


def test_wav_garbage_file(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"this is not audio" * 100)
    with pytest.raises(AudioLoadError, match="cannot decode audio"):
        load_audio(path)


def test_wav_missing_file(tmp_path):
    with pytest.raises(AudioLoadError, match="audio file not found"):
        load_audio(tmp_path / "missing.wav")
