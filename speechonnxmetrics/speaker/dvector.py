"""The d-vector speaker embeddings of TTSDS2, in numpy.

``ttsds/benchmarks/speaker/dvector.py`` of ttsds/ttsds ``8ce85ad``, with the model of
https://github.com/yistLin/dvector: three LSTM layers, a linear layer and attentive
pooling. Its publisher states no licence for the weights, so the file comes from the
publisher at run time.

The checkpoint is a TorchScript zip. Only its raw tensor storages are read; its pickle
and code members are never opened, so the file cannot run code.
"""
from __future__ import annotations

import math
import zipfile

import numpy as np

from speechonnxmetrics._dsp.mel import mel_filterbank
from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics._dsp.stft import stft
from speechonnxmetrics.base import ModelEntry
from speechonnxmetrics.resolver import download_url

DVECTOR = ModelEntry(
    alias="ttsds_dvector",
    url="https://raw.githubusercontent.com/ttsds/ttsds/8ce85ad9e1072a542dc2a6735932a991ebf6e442"
        "/src/ttsds/dvector/dvector.pt",
    sha256="ca2cec7aa1e74d2aad9d141546a712a08984905b28e70fc10c9534862ddebeaa",
    license="unknown",
    license_url="https://github.com/yistLin/dvector",
    sample_rate=22050,
)

_HIDDEN = 256
#: the float32 storages of the pinned file, ``data/0`` to ``data/15``, row-major
WEIGHT_SHAPES = {
    **{
        f"lstm.{name}_l{layer}": shape
        for layer in range(3)
        for name, shape in (
            ("weight_ih", (4 * _HIDDEN, 40 if layer == 0 else _HIDDEN)),
            ("weight_hh", (4 * _HIDDEN, _HIDDEN)),
            ("bias_ih", (4 * _HIDDEN,)),
            ("bias_hh", (4 * _HIDDEN,)),
        )
    },
    "embedding.weight": (_HIDDEN, _HIDDEN),
    "embedding.bias": (_HIDDEN,),
    "linear.weight": (1, _HIDDEN),
    "linear.bias": (1,),
}


def load_weights(path: str) -> dict[str, np.ndarray]:
    """The tensors of a d-vector checkpoint, by parameter name."""
    with zipfile.ZipFile(path) as archive:
        root = archive.namelist()[0].split("/")[0]
        weights = {}
        for key, (name, shape) in enumerate(WEIGHT_SHAPES.items()):
            member = archive.getinfo(f"{root}/data/{key}")
            if member.file_size != 4 * math.prod(shape):
                raise ValueError(f"{path}: {member.filename} does not hold {name} {shape}")
            weights[name] = np.frombuffer(archive.read(member), dtype="<f4").reshape(shape)
    return weights


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _lstm(x: np.ndarray, w_ih: np.ndarray, w_hh: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """One ``torch.nn.LSTM`` layer over ``(frames, features)``; gates in the order i, f, g, o."""
    drive = x @ w_ih.T + bias
    hidden = w_hh.shape[1]
    h = c = np.zeros(hidden, dtype=np.float32)
    out = np.empty((len(x), hidden), dtype=np.float32)
    for t, step in enumerate(drive):
        i, f, g, o = (step + w_hh @ h).reshape(4, hidden)
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        h = out[t] = _sigmoid(o) * np.tanh(c)
    return out


def _log_mel(window: np.ndarray) -> np.ndarray:
    """``Wav2Mel``: 16 kHz, peak at -3 dBFS, 40 HTK mel bands; ``(frames, 40)``."""
    wav = hann_resample(window, 22050, 16000)
    peak = np.abs(wav).max()
    if peak > 0:
        wav = wav * np.float32(10.0 ** (-3.0 / 20.0) / peak)
    power = np.abs(stft(wav, n_fft=400, hop_size=160, win_size=400)) ** 2
    bank = mel_filterbank(16000, 400, 40, fmin=50.0, norm="htk")
    return np.log(np.maximum(bank @ power.astype(np.float32), 1e-9)).T


def _embed(mel: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """``AttentivePooledLSTMDvector.forward``: the unit embedding of ``(frames, 40)``."""
    x = mel
    for layer in range(3):
        x = _lstm(
            x,
            weights[f"lstm.weight_ih_l{layer}"],
            weights[f"lstm.weight_hh_l{layer}"],
            weights[f"lstm.bias_ih_l{layer}"] + weights[f"lstm.bias_hh_l{layer}"],
        )
    frames = np.tanh(x @ weights["embedding.weight"].T + weights["embedding.bias"])
    score = frames @ weights["linear.weight"][0] + weights["linear.bias"]
    attention = np.exp(score - score.max())
    pooled = (attention / attention.sum()) @ frames
    return pooled / np.linalg.norm(pooled)


class DVector:
    """d-vector embeddings of the 1 s windows of a clip, one each 0.5 s.

    ``license`` of the weights is ``DVECTOR.license``: ``"unknown"``. ``path`` names a
    local checkpoint; without it, the first use downloads the pinned file.
    """

    model = DVECTOR

    def __init__(self, path: str | None = None, *, cache_dir: str | None = None):
        self._weights = load_weights(
            path or download_url(DVECTOR.url, cache_dir, DVECTOR.sha256))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """``(windows, 256)`` for mono float audio at 22,050 Hz.

        A window of 0.5 s or less is left out, so a clip that short gives no rows. The
        TTSDS2 loader pads each clip to 16,000 samples and normalises its peak before
        this step.
        """
        audio = np.asarray(audio, dtype=np.float32)
        windows = (audio[start:start + 22050] for start in range(0, len(audio), 11025))
        embeddings = [_embed(_log_mel(w), self._weights) for w in windows if len(w) > 11025]
        return np.array(embeddings, dtype=np.float32).reshape(-1, _HIDDEN)
