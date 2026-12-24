"""Audio input and features of TTSDS2, as TTSDS 2.1.3 computes them.

The reference is https://github.com/ttsds/ttsds at commit
8ce85ad9e1072a542dc2a6735932a991ebf6e442 (MIT, declared by upstream), with
``pyannote.audio`` for the WeSpeaker feature. Upstream resamples with soxr HQ, and so
does the default of each ``resample`` argument, which takes a function
``(audio, orig_sr, new_sr)``.
"""
from __future__ import annotations

import tarfile
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from speechonnxmetrics._dsp.audio import load_audio
from speechonnxmetrics._dsp.fbank import fbank
from speechonnxmetrics._dsp.resample import Resampler, soxr_hq_resample
from speechonnxmetrics.base import AudioLike, _env_providers, _resolve_providers
from speechonnxmetrics.resolver import download_url, hf_download

#: The rate at which upstream loads each clip (``util/dataset.py``, ``Dataset``).
CLIP_RATE = 22050

_NOISE_URL = (
    "https://huggingface.co/datasets/ttsds/noise-reference/resolve/"
    "bd995bf9352094ea20f1789126bdce16713b501e/"
)

#: The four noise sets of upstream and the SHA-256 of each archive. The dataset
#: states no licence, so the package holds no copy.
NOISE_SETS = {
    "noise_all_ones": "2f9b277399bc0874aa424b29bad8a5000ea643315e34294d9e68c0534bb33a4f",
    "noise_all_zeros": "df4a21b2589f733ffa2a8974f8427881bf5634319586498faaafd21be359e487",
    "noise_normal_distribution": "59eda7a931d0dfbdcca8373d04d8e7a8379541694fba9a2f9bff2db8a77d77b8",
    "noise_uniform_distribution": "d9f4c064d4963955591d319517b5c40a2f009215c7e98a0ba2cdf238fcf5292e",
}

#: WeSpeaker ResNet34-LM as the WeSpeaker project exports and publishes it. Upstream
#: runs ``pyannote/wespeaker-voxceleb-resnet34-LM``, which holds the same weights.
_WESPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
_WESPEAKER_FILE = "voxceleb_resnet34_LM.onnx"
_WESPEAKER_REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"

# 1.0 s windows with a step of 0.5 s at 16 kHz (``benchmarks/speaker/wespeaker.py``)
_WINDOW = 16000
_STEP = 8000


def _read(source: AudioLike, sample_rate: int | None, resample: Resampler) -> np.ndarray:
    x, sr = load_audio(source, sample_rate)
    return x if sr == CLIP_RATE else resample(x, sr, CLIP_RATE)


def load_clip(
    source: AudioLike, sample_rate: int | None = None, *, resample: Resampler = soxr_hq_resample
) -> np.ndarray:
    """A clip of a test or reference set, at :data:`CLIP_RATE`.

    As ``DirectoryDataset``: zeros at the end up to 16000 samples (0.73 s at this
    rate), then division by the peak plus ``1e-6``. ``sample_rate`` is necessary when
    ``source`` is an array or raw PCM bytes.
    """
    x = _read(source, sample_rate, resample)
    if len(x) < 16000:
        x = np.pad(x, (0, 16000 - len(x)))
    return x / (np.max(np.abs(x)) + 1e-6)


def _trim(x: np.ndarray) -> np.ndarray:
    """``librosa.effects.trim`` with its defaults: 60 dB below the loudest frame."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 1024), 2048)[::512]
    db = 10 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-10))
    loud = np.flatnonzero(db > db.max() - 60)
    return x[loud[0] * 512 : (loud[-1] + 1) * 512]


def load_noise_clips(
    name: str, *, cache_dir: str | None = None, resample: Resampler = soxr_hq_resample
) -> list[np.ndarray]:
    """The clips of the noise set ``name`` of :data:`NOISE_SETS`, at :data:`CLIP_RATE`.

    Downloads the archive on the first call. As ``TarDataset``: the order of the
    archive, leading and trailing silence removed, no peak normalisation.
    """
    path = download_url(f"{_NOISE_URL}{name}.tar.gz", cache_dir, sha256=NOISE_SETS[name])
    clips = []
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            if member.name.endswith(".wav"):
                x = _read(tar.extractfile(member).read(), None, resample)
                clips.append(_trim(x) if len(x) else np.zeros(16000, dtype=np.float32))
    return clips


def _windows(x: np.ndarray) -> np.ndarray:
    """The windows of ``pyannote.audio`` ``Inference`` over a 16 kHz clip.

    A last window, filled with zeros at the end, takes what no full window covers.
    """
    full = max(0, (len(x) - _WINDOW) // _STEP + 1)
    windows = [x[i * _STEP : i * _STEP + _WINDOW] for i in range(full)]
    if len(x) < _WINDOW or (len(x) - _WINDOW) % _STEP:
        last = x[full * _STEP :]
        windows.append(np.pad(last, (0, _WINDOW - len(last))))
    return np.stack(windows)


def _features(window: np.ndarray) -> np.ndarray:
    """Kaldi fbank of one window with its mean over time removed, as the model expects."""
    features = fbank(window * 32768.0, 16000, win_length=400, hop_length=160, num_mel_bins=80)
    return features - features.mean(axis=0)


class WeSpeaker:
    """The ``wespeaker`` feature: one 256-value embedding for each window of each clip.

    Call it with the clips of a set, as :func:`load_clip` or :func:`load_noise_clips`
    give them. The result is the distribution that
    :func:`speechonnxmetrics.ttsds.score_sets` takes. The model is downloaded on the
    first call.
    """

    def __init__(
        self,
        *,
        resample: Resampler = soxr_hq_resample,
        providers: Sequence[str] | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.resample = resample
        self.providers = providers
        self.cache_dir = cache_dir
        self._session: Any = None
        self._lock = threading.Lock()

    @property
    def session(self) -> Any:
        with self._lock:
            if self._session is None:
                import onnxruntime as ort  # type: ignore[import-untyped]

                requested = list(self.providers) if self.providers is not None else _env_providers()
                self._session = ort.InferenceSession(
                    hf_download(
                        _WESPEAKER_REPO, _WESPEAKER_FILE, _WESPEAKER_REVISION, self.cache_dir
                    ),
                    providers=_resolve_providers(requested, ort.get_available_providers()),
                )
        return self._session

    def __call__(self, clips: Iterable[np.ndarray]) -> np.ndarray:
        embeddings = []
        for clip in clips:
            windows = _windows(self.resample(clip, CLIP_RATE, 16000))
            feats = np.stack([_features(w) for w in windows])
            embeddings.append(self.session.run(["embs"], {"feats": feats})[0])
        return np.vstack(embeddings)
