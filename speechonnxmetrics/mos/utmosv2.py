"""UTMOSv2: no-reference naturalness MOS of synthetic speech (``utmosv2``, ``utmosv2_5fold``).

Reference: K. Baba, W. Nakata, Y. Saito and H. Saruwatari, "The T05 System for The VoiceMOS
Challenge 2024: Transfer Learning from Deep Image Classifier to Naturalness MOS Prediction of
High-Quality Synthetic Speech", IEEE SLT 2024. Code and weights
(``sarulab-speech/UTMOSv2``) are MIT.

One graph per fold joins a wav2vec2-base branch and four EfficientNetV2-S branches. numpy
makes its inputs as upstream's ``predict`` does: one 3 s crop of the waveform, and for each of
two 1.4 s frames four mel spectrograms of different window lengths, each mixed with that of a
second crop. The score is the mean over the folds and the repetitions.

Upstream draws the crops from the unseeded ``np.random``. Here each call starts a
``RandomState(crop_seed)`` and draws in upstream's order, so one clip always gets one score,
and that score is upstream's after ``np.random.seed(crop_seed)``.
"""
from __future__ import annotations

from typing import Any, Iterator, Sequence

import numpy as np

from speechonnxmetrics._dsp.mel import mel_filterbank
from speechonnxmetrics._dsp.resample import hann_resample
from speechonnxmetrics._dsp.stft import stft
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

SR = 16000
HF_REPO = "OpenVoiceOS-Model-Exports/utmos-onnx"
HF_REVISION = "417c324a2fbdaea0ed5db3c719ff108e18b8f019"
#: of each graph at ``HF_REVISION``
FOLD_SHA256 = {
    "utmosv2_fold0.onnx": "0b4e22ccd1c818711a819d0fd40bd719e6824a75d71c10a0fede25e35b2ccc9c",
    "utmosv2_fold1.onnx": "0822abd11c3631c24b8a4fc10edc9a1a3573866dd1e892ab3872edcb97d6baaf",
    "utmosv2_fold2.onnx": "7daf44bea21e2308ab6a60a5002ef2bc9eb80ac23e3c74cb1bcbd96a5b4665da",
    "utmosv2_fold3.onnx": "c7572a6de2d4a87556688c2ede1526a210236ebd3298bcbece54b0e6ea9dbd6b",
    "utmosv2_fold4.onnx": "374180bd1fd9aaa1ec1912e0903be2203698023b6839a4dd0a7046be3248605e",
}
FOLDS = (0, 1, 2, 3, 4)
_LICENSE_URL = (
    "https://huggingface.co/sarulab-speech/UTMOSv2/blob/506474f2b33dc77c234d668cc419be1861899cad/README.md")

#: the data domains of upstream, in the order of its one-hot input
DATASETS = (
    "bvcc", "sarulab", "blizzard2008", "blizzard2009", "blizzard2010-EH1",
    "blizzard2010-EH2", "blizzard2010-ES1", "blizzard2010-ES3", "blizzard2011", "somos",
)

_SSL_SAMPLES = 3 * SR
_FRAME_SAMPLES = 22400                     # 1.4 s
_N_FRAMES = 2
_WIN_LENGTHS = (4096, 2048, 1024, 512)
_N_FFT = 4096
_HOP = 32
_SIZE = 512                                # mel bands, and the width that the network sees


def _resize_matrix(n_in: int, n_out: int) -> np.ndarray:
    """``[n_in, n_out]`` weights of the antialiased bilinear resize of torchvision."""
    scale = n_in / n_out
    support = max(scale, 1.0)
    weights = np.zeros((n_in, n_out))
    for i in range(n_out):
        center = (i + 0.5) * scale
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), n_in)
        tri = np.maximum(0.0, 1.0 - np.abs(np.arange(lo, hi) - center + 0.5) / support)
        weights[lo:hi, i] = tri / tri.sum()
    return weights.astype(np.float32)


_MEL = mel_filterbank(SR, _N_FFT, _SIZE)
_RESIZE = _resize_matrix(1 + _FRAME_SAMPLES // _HOP, _SIZE)


def _mel_image(y: np.ndarray, win_length: int) -> np.ndarray:
    """``librosa`` mel power spectrogram in dB below its peak, mapped from -80..0 to 0..1."""
    spec = stft(y, n_fft=_N_FFT, hop_size=_HOP, win_size=win_length, pad_mode="constant")
    mel = _MEL @ (np.abs(spec) ** 2)
    db = 10.0 * np.log10(np.maximum(mel, 1e-10))
    db -= 10.0 * np.log10(max(float(mel.max()), 1e-10))
    return (np.maximum(db, db.max() - 80.0) + 80.0) / 80.0


def _tile_beyond(x: np.ndarray, length: int) -> np.ndarray:
    return x if x.size > length else np.tile(x, length // x.size + 1)


def _crop(x: np.ndarray, length: int, rng: np.random.RandomState) -> np.ndarray:
    start = rng.randint(0, x.size - length)
    return x[start:start + length]


def graph_inputs(x: np.ndarray, rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
    """One draw of the ``wave`` and ``specs`` inputs of the graph from 16 kHz audio."""
    wave = _crop(_tile_beyond(x, _SSL_SAMPLES), _SSL_SAMPLES, rng)
    wave = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
    long = _tile_beyond(x, _FRAME_SAMPLES)
    specs = []
    for _ in range(_N_FRAMES):
        first = _crop(long, _FRAME_SAMPLES, rng)
        for win_length in _WIN_LENGTHS:
            a = _mel_image(first, win_length)
            b = _mel_image(_crop(long, _FRAME_SAMPLES, rng), win_length)
            lam = rng.beta(0.4, 0.4)
            specs.append((lam * a + (1.0 - lam) * b).astype(np.float32) @ _RESIZE)
    return wave[np.newaxis].astype(np.float32), np.stack(specs)[np.newaxis]


class UTMOSv2(OnnxMetric):
    """UTMOSv2 naturalness MOS: one scalar on the 1-5 scale, higher is more natural.

    ``folds`` and ``num_repetitions`` default to what upstream's ``predict`` does, fold 0
    once. The paper uses all five folds, five times each. Each fold is a file of 814 MB that
    is downloaded at its first use. With more than one fold, one session is in memory at a
    time.
    """

    name = "utmosv2"
    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(
        self,
        *,
        folds: Sequence[int] = (0,),
        num_repetitions: int = 1,
        predict_dataset: str = "sarulab",
        crop_seed: int = 42,
        **kwargs: Any,
    ) -> None:
        folds = tuple(folds)
        if not folds or not set(folds) <= set(FOLDS):
            raise ValueError(f"folds must be some of {FOLDS}, not {folds}")
        if num_repetitions < 1:
            raise ValueError(f"num_repetitions must be 1 or more, not {num_repetitions}")
        if predict_dataset not in DATASETS:
            raise ValueError(f"predict_dataset must be one of {DATASETS}, not {predict_dataset!r}")
        self.folds = folds
        self.num_repetitions = num_repetitions
        self.predict_dataset = predict_dataset
        self.crop_seed = crop_seed
        entry = ModelEntry(
            alias="utmosv2",
            hf_repo=HF_REPO,
            hf_file=f"utmosv2_fold{folds[0]}.onnx",
            revision=HF_REVISION,
            license="MIT",
            sample_rate=SR,
            resampler=hann_resample,
            description="UTMOSv2 naturalness MOS predictor",
            license_url=_LICENSE_URL,
        )
        super().__init__(entry, **kwargs)

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            raise ValueError("cannot score empty audio")
        return {"audio": x}

    def _draws(self, x: np.ndarray) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        rng = np.random.RandomState(self.crop_seed)
        domain = np.zeros((1, len(DATASETS)), np.float32)
        domain[0, DATASETS.index(self.predict_dataset)] = 1.0
        for fold in self.folds:
            for _ in range(self.num_repetitions):
                wave, specs = graph_inputs(x, rng)
                yield fold, {"wave": wave, "specs": specs, "domain": domain}

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        scores, loaded, session = [], None, None
        for fold, inputs in self._draws(feed["audio"]):
            if len(self.folds) == 1:
                session = self.session
            elif fold != loaded:
                session = None  # frees the graph of the last fold before the next one loads
                session, loaded = self._create_session(f"utmosv2_fold{fold}.onnx"), fold
            scores.append(float(session.run(None, inputs)[0].reshape(-1)[0]))
        return [np.mean(scores)]

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mos = float(outputs[0])
        if not np.isfinite(mos):
            raise ValueError("UTMOSv2 produced a non-finite score")
        return mos


class UTMOSv2FiveFold(UTMOSv2):
    """``utmosv2_5fold``: the setting of the paper, five folds with five repetitions each."""

    name = "utmosv2_5fold"

    def __init__(
        self, *, folds: Sequence[int] = FOLDS, num_repetitions: int = 5, **kwargs: Any,
    ) -> None:
        super().__init__(folds=folds, num_repetitions=num_repetitions, **kwargs)
