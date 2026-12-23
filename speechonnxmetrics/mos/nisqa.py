"""NISQA — no-reference multi-dimensional speech quality prediction.

Upstream publishes three models, and each is one version here. Their scores are not comparable.
``dim``, the default, predicts an overall MOS of transmitted speech plus the four perceptual
dimensions of the NISQA-v2 multidimensional model: noisiness, discontinuity, coloration and
loudness. ``mos_only`` is the NISQA-v2 model that predicts the overall MOS alone. ``tts``
predicts the naturalness of synthetic speech (NISQA-TTS, G. Mittag and S. Möller, "Deep
Learning Based Assessment of Synthetic Speech Naturalness", Interspeech 2020).

Reference: G. Mittag, B. Naderi, A. Chehadi and S. Möller, "NISQA: A Deep
CNN-Self-Attention Model for Multidimensional Speech Quality Prediction with
Crowdsourced Datasets", Interspeech 2021.

NISQA's code is MIT licensed, but its **weights are CC BY-NC-SA 4.0** — one of
the two NonCommercial artifacts in this package (the other is UTMOST). Commercial use of this metric is forbidden by
the weights' licence and derivatives must carry the same terms; selecting it is the
caller's decision, and nothing here blocks it.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from speechonnxmetrics._dsp.mel import melspectrogram
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

HF_REPO = "OpenVoiceOS-Model-Exports/nisqa-onnx"
#: pinned immutable commit SHA — an upstream model update must never silently
#: change scores; bump deliberately, in its own commit, if the weights change.
HF_REVISION = "3de0221b7bb4919dc2ba9a891da7fba76b06e573"
#: the revision that adds the ``mos_only`` and ``tts`` graphs
HF_REVISION_HEADS = "46881d09ef38a7cb0a62738181603c1e912681a8"

#: Mel frontend, as the ``args`` of each checkpoint define it. The hop and window are
#: given in *seconds* upstream and derived per file from its native rate, so NISQA
#: never resamples and the metric's ``sample_rate`` is ``None``.
N_FFT = 4096
HOP_SECONDS = 0.01
WIN_SECONDS = 0.02
N_MELS = 48
FMIN = 0.0
#: 20 kHz exceeds Nyquist for anything below 40 kHz, so the upper mel filters come out
#: empty on 16 kHz audio (librosa warns about exactly this). That is upstream's
#: configured value and the weights were trained through it — reproduced deliberately.
FMAX = 20000.0
AMIN = 1e-4
TOP_DB = 80.0

#: Segmentation of the ``[48, T]`` spectrogram into CNN patches.
SEG_LENGTH = 15
SEG_HOP = 4

#: Output order, from ``NISQA_lib.py`` (``mos_pred`` … ``loud_pred``, columns 0-4).
#: The ``NISQA_DIM`` class docstring disagrees — it lists coloration before
#: discontinuity — but the docstring is wrong and the code is right. Do not "fix"
#: this to match the docstring.
DIMENSIONS = ("mos", "noi", "dis", "col", "loud")
DEFAULT_VERSION = "dim"


class _Model(NamedTuple):
    filename: str
    revision: str
    fmax: float
    seg_hop: int
    #: ``ms_max_segments``; upstream refuses a longer clip. ``None``: no limit here.
    max_segments: int | None
    description: str


MODELS = {
    "dim": _Model("nisqa.onnx", HF_REVISION, FMAX, SEG_HOP, None, "NISQA-v2 five-dimension quality predictor"),
    "mos_only": _Model(
        "nisqa_mos_only.onnx", HF_REVISION_HEADS, FMAX, SEG_HOP, 1300, "NISQA-v2 overall quality MOS"
    ),
    "tts": _Model("nisqa_tts.onnx", HF_REVISION_HEADS, 8000.0, 1, 6000, "NISQA-TTS naturalness of synthetic speech"),
}


def melspec(audio: np.ndarray, sr: int, fmax: float = FMAX) -> np.ndarray:
    """``[48, T]`` dB-scaled magnitude mel spectrogram, in librosa's semantics.

    Equivalent to ``librosa.feature.melspectrogram(power=1.0, htk=False,
    norm='slaney')`` followed by ``librosa.amplitude_to_db(ref=1.0, amin=1e-4,
    top_db=80.0)``, computed through the package's single shared STFT/mel.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("cannot score empty audio")
    # Reflect padding needs at least n_fft//2 + 1 samples to mirror, and the CNN needs
    # SEG_LENGTH frames; check both here so short audio fails with a NISQA-level
    # message rather than deep inside the strided STFT.
    hop = int(sr * HOP_SECONDS)
    if x.size < N_FFT // 2 + 1 or 1 + x.size // hop < SEG_LENGTH:
        raise ValueError(
            f"audio too short for NISQA: {x.size} samples at {sr} Hz, "
            f"at least {max(N_FFT // 2 + 1, (SEG_LENGTH - 1) * hop)} are needed"
        )
    mel = melspectrogram(
        x, sr, n_fft=N_FFT, hop_size=int(sr * HOP_SECONDS), win_size=int(sr * WIN_SECONDS),
        n_mels=N_MELS, fmin=FMIN, fmax=fmax, norm="slaney", power=1.0, pad_mode="reflect",
    ).astype(np.float64)
    db = 20.0 * np.log10(np.maximum(mel, AMIN))
    return np.maximum(db, db.max() - TOP_DB)


def segment(spec: np.ndarray, hop: int = SEG_HOP) -> np.ndarray:
    """``[n_segments, 1, 48, 15]`` CNN patches from a ``[48, T]`` spectrogram.

    Sliding 15-frame windows taken every ``hop`` frames, giving
    ``ceil((T - 14) / hop)`` segments. There is no padding: the exported graph is
    padding-free and carries no ``n_wins`` input.
    """
    n_wins = spec.shape[1] - (SEG_LENGTH - 1)
    if n_wins < 1:
        raise ValueError(
            f"audio too short for NISQA: {spec.shape[1]} mel frames, "
            f"at least {SEG_LENGTH} are needed"
        )
    idx = np.arange(SEG_LENGTH)[None, :] + np.arange(0, n_wins, hop)[:, None]
    return spec[:, idx].transpose(1, 0, 2)[:, None].astype(np.float32)


class NISQA(OnnxMetric):
    """NISQA. ``version`` is ``"dim"``, the default, ``"mos_only"`` or ``"tts"``. The metric is
    named ``nisqa``, or ``nisqa_<version>`` when ``version`` is given.

    ``dim`` returns ``mos``, ``noi``, ``dis``, ``col`` and ``loud``; the other two return one
    float. ``mos_only`` and ``tts`` refuse a clip that upstream refuses as too long (about
    52 s and 60 s).

    The nominal scale is 1 to 5, but the models do not limit their output to it and
    nothing here clamps: ``dim`` gives measured values from 0.57 to 5.03.

    Rate-adaptive: audio is scored at whatever rate it arrives at, with the mel hop
    and window derived from that rate, exactly as the reference implementation does.
    """

    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(self, version: str | None = None, **kwargs: object) -> None:
        if version is not None and version not in MODELS:
            raise ValueError(f"unknown NISQA version {version!r}; one of {', '.join(MODELS)}")
        self._version = version or DEFAULT_VERSION
        self._model = model = MODELS[self._version]
        self.name = f"nisqa_{version}" if version else "nisqa"
        entry = ModelEntry(
            alias=self.name,
            hf_repo=HF_REPO,
            hf_file=model.filename,
            revision=model.revision,
            license="CC-BY-NC-SA-4.0",
            license_url="https://github.com/gabrielmittag/NISQA/blob/fe84f0f252abec382b24367d5b22498a7ce34dbb/weights/LICENSE_model_weights",
            sample_rate=None,
            description=f"{model.description} (NonCommercial weights)",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        segments = segment(melspec(audio, sr, self._model.fmax), self._model.seg_hop)
        limit = self._model.max_segments
        if limit is not None and len(segments) > limit:
            raise ValueError(f"audio too long for {self.name}: {len(segments)} segments, at most {limit}")
        return {"segments": segments[None]}

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        raw = [float(v) for v in np.asarray(outputs[0], dtype=np.float64).reshape(-1)]
        if not all(np.isfinite(v) for v in raw):
            raise ValueError("NISQA produced a non-finite score")
        return dict(zip(DIMENSIONS, raw)) if self._version == "dim" else raw[0]
