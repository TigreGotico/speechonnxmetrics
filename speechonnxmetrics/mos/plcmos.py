"""PLCMOS: MOS prediction for packet loss concealment.

Reference: L. Diener, M. Purin, S. Sootla, A. Saabas, R. Aichner and R. Cutler, "PLCMOS:
a data-driven non-intrusive metric for the evaluation of packet loss concealment
algorithms", Interspeech 2023 (arXiv:2305.15127). The weights and the reference script,
``PLCMOS/plc_mos.py``, are Microsoft's, in ``microsoft/PLC-Challenge`` under the MIT licence.

Each published model is one version, and the scores of two versions are not comparable.
``v0`` and ``v1_intrusive`` also take a reference signal. A v2 model also takes a "rater embedding":
the reference draws 15 random embeddings from NumPy's generator seeded with 23 and returns the
mean of the 15 scores.

``v0`` is ``0alpha`` in ``plc_mos.py``, ``v1`` and ``v1_intrusive`` are its ``0``, and ``v2_val``
is its ``2-val``.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from speechonnxmetrics.base import AudioLike, ModelEntry, OnnxMetric, Score

SR = 16000
N_FFT = 512
HOP = 256
URL = (
    "https://raw.githubusercontent.com/microsoft/PLC-Challenge/"
    "5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/"
)
DEFAULT_VERSION = "v2"


class _Model(NamedTuple):
    filename: str
    sha256: str
    intrusive: bool
    rater_embed: bool
    description: str
    #: the limit that ``plc_mos.py`` sets; ``None``: it sets none
    max_frames: int | None = None


MODELS = {
    "v0": _Model(
        "plcmos_v0.onnx", "34ca776550b1ef611eca849463ad9de52e4f27b2a26632969ae44b7530d8f934", True, False,
        "PLCMOS v0 (alpha) packet loss concealment MOS with a reference",
    ),
    "v1": _Model(
        "plcmos_v1_nonintrusive.onnx", "9aca9f5ddd998f0a304cc063b6620832c37cf65627c242accffb8dc38acb8c79",
        False, False, "PLCMOS v1 packet loss concealment MOS without a reference",
    ),
    "v1_intrusive": _Model(
        "plcmos_v1_intrusive.onnx", "748d2c08694d46aff31668c00c5182b0338d5441edafb1092cb8ecdfd71d286e",
        True, False, "PLCMOS v1 packet loss concealment MOS with a reference",
        # the graph reads the first 768 frames; upstream's assertion takes the wrong length
        max_frames=768,
    ),
    "v2_val": _Model(
        "plcmos_v2_val.onnx", "f8c39410fac44789dc0a197cf807b19ec87eb16e45aa2abeaaad4138a26564f1",
        False, True, "PLCMOS v2 validation model: trained with the v2 test set held out",
    ),
    "v2": _Model(
        "plcmos_v2.onnx", "c0ad3fc64ef9682b4749c0e96636b41c73b4b30bd123b9348feea06a96895286",
        False, True, "PLCMOS v2 packet loss concealment MOS predictor",
    ),
}

EMBED_ROUNDS = 15
EMBED_SEED = 23

#: A v2 graph needs 7 frames. The reference script fails on shorter audio too.
MIN_SAMPLES = 1281


def features(audio: np.ndarray) -> np.ndarray:
    """``[frames, 257]`` natural log power spectrum divided by 20, as ``plc_mos.py``
    computes it: 256 zeros before the signal, and zeros after it up to a full last frame.
    A bin with zero power gets the smallest non-zero power of the clip minus 120 dB, and
    each bin of digital silence gets -80 dB."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    n_frames = -(-(x.size + HOP) // HOP)
    x = np.pad(x, (HOP, (n_frames - 1) * HOP + N_FFT - HOP - x.size))
    # Keep the reference expression. hamming_window() differs in the last bit, and in a
    # frame with a held level the log makes that rounding difference a large one.
    frames = sliding_window_view(x, N_FFT)[::HOP] * np.hamming(N_FFT + 1)[:-1]
    power = np.abs(np.fft.rfft(frames)) ** 2
    nonzero = power > 0
    floor = np.log(power[nonzero].min()) - 12 * np.log(10) if nonzero.any() else -8 * np.log(10)
    logp = np.log(power, out=np.full(power.shape, floor), where=nonzero)
    return (logp / 20).astype(np.float32)


class PLCMOS(OnnxMetric):
    """PLCMOS: one scalar on the 1-5 scale, higher means better concealment.

    ``version`` is ``"v0"``, ``"v1"``, ``"v1_intrusive"``, ``"v2_val"`` or ``"v2"``, the default.
    The metric is named ``plcmos``, or ``plcmos_<version>`` when ``version`` is given. ``v0``
    and ``v1_intrusive`` need ``ref=``, which need not have the length of the clip.

    The whole clip is scored in one pass, without windows. ``v1_intrusive`` raises ``ValueError``
    for a clip or a reference above 768 frames (196352 samples at 16 kHz, 12.272 s); the other
    versions have no upper limit. A v2 version raises ``ValueError`` for audio shorter than 1281
    samples at 16 kHz, and each version for empty audio. The versions with a reference score
    digital silence, and the others refuse it.
    """

    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(self, version: str | None = None, **kwargs: object) -> None:
        if version is not None and version not in MODELS:
            raise ValueError(f"unknown PLCMOS version {version!r}; one of {', '.join(MODELS)}")
        model = MODELS[version or DEFAULT_VERSION]
        self.name = f"plcmos_{version}" if version else "plcmos"
        self.intrusive = model.intrusive
        self._rater_embed = model.rater_embed
        self._max_frames = model.max_frames
        entry = ModelEntry(
            alias=self.name,
            url=URL + model.filename,
            sha256=model.sha256,
            license="MIT",
            license_url="https://github.com/microsoft/PLC-Challenge/blob/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/LICENSE",
            sample_rate=SR,
            description=model.description,
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def __call__(
        self, deg: AudioLike, sr: int, *, ref: AudioLike | None = None, ref_sr: int | None = None
    ) -> Score:
        if not self.intrusive:
            return super().__call__(deg, sr)
        if ref is None:
            raise ValueError(f"metric {self.name!r} is intrusive and requires ref=...")
        feed = self._frontend(*self._load(deg, sr))
        clean = self._frontend(*self._load(ref, sr if ref_sr is None else ref_sr))
        feed["clean_audio"] = clean["degraded_audio"]
        return self._postprocess(self._run(feed))

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        minimum = MIN_SAMPLES if self._rater_embed else 1
        if audio.size < minimum:
            raise ValueError(f"{self.name} needs at least {minimum} samples at 16 kHz, got {audio.size}")
        if self._max_frames is not None and audio.size > (most := (self._max_frames - 1) * HOP):
            raise ValueError(
                f"{self.name} takes at most {most} samples at 16 kHz ({most / SR:.3f} s), got {audio.size}"
            )
        feed = {"degraded_audio": features(audio)[np.newaxis, np.newaxis]}
        if self._rater_embed:
            embeds = np.random.RandomState(EMBED_SEED).normal(size=(EMBED_ROUNDS, 64))
            feed["rater_embed"] = embeds.astype(np.float32)
        return feed

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        if not self._rater_embed:
            return [self.session.run(None, feed)[0]]
        # One run for each embedding, as the reference does: a batch of 15 copies of the
        # audio needs several times the memory.
        return [
            self.session.run(None, {**feed, "rater_embed": embed[np.newaxis]})[0]
            for embed in feed["rater_embed"]
        ]

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mos = float(np.mean(np.asarray(outputs, dtype=np.float64)))
        if not np.isfinite(mos):
            raise ValueError("PLCMOS produced a non-finite score")
        return mos
