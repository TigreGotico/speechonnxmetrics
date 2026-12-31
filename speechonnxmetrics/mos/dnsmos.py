"""DNSMOS — no-reference speech quality prediction (ITU-T P.835 and P.808).

Each version is a registered metric, and ``version=`` selects the same one:

=========================  ====================================  =====================
registered name            class                                 upstream
=========================  ====================================  =====================
``dnsmos``                 ``DNSMOS()``                          P.835,
                                                                 ``sig_bak_ovr.onnx``
``dnsmos_personalized``    ``DNSMOS(version="personalized")``    P.835, personalized
``dnsmos_two_model``       ``DNSMOS(version="two_model")``       first P.835 release,
                                                                 ``sig.onnx`` and
                                                                 ``bak_ovr.onnx``
``dnsmos_p808``            ``DNSMOSP808()``                      P.808,
                                                                 ``model_v8.onnx``
``dnsmos_p808_speechmos``  ``DNSMOSP808(version="speechmos")``   P.808 of the
                                                                 ``speechmos`` package
=========================  ====================================  =====================

Numbers of two versions are not comparable.

Reference: C. K. A. Reddy, V. Gopal and R. Cutler, "DNSMOS: A Non-Intrusive
Perceptual Objective Speech Quality Metric to Evaluate Noise Suppressors",
ICASSP 2021, and "DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech
Quality Metric to Evaluate Noise Suppressors", ICASSP 2022.

Weights are Microsoft's, MIT licensed (``DNS-Challenge/LICENSE-CODE``).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from speechonnxmetrics._dsp.mel import mel_filterbank
from speechonnxmetrics._dsp.resample import (
    Resampler,
    kaiser_best_022_resample,
    kaiser_best_resample,
)
from speechonnxmetrics._dsp.stft import stft
from speechonnxmetrics.base import ModelEntry, OnnxMetric, Score

#: DNSMOS is defined at 16 kHz on windows of exactly 9.01 s.
SR = 16000
INPUT_LENGTH = 9.01
WINDOW_SAMPLES = int(INPUT_LENGTH * SR)  # 144160

HF_REPO = "OpenVoiceOS-Model-Exports/dnsmos-onnx"
#: pinned immutable commit SHA — an upstream model update must never silently
#: change scores; bump deliberately, in its own commit, if the weights change.
#: Shared by both DNSMOS variants (P.835 and P.808) — one repo, one revision.
HF_REVISION = "27691a53aa069b27be6ac957013d43b3c442da9d"
#: Microsoft's package of the same model files, under its MIT licence file
LICENSE_URL = "https://pypi.org/project/speechmos/0.0.1.1/"

#: Cubic/quadratic score-fitting polynomials mapping raw network outputs onto the
#: MOS scale, in ``np.poly1d`` (highest-order-first) order. Omitting these leaves
#: scores on an uncalibrated internal scale.
POLYFIT = {
    "sig": (-0.08397278, 1.22083953, 0.0052439),
    "bak": (-0.13166888, 1.60915514, -0.39604546),
    "ovrl": (-0.06766283, 1.11546468, 0.04602535),
}
POLYFIT_PERSONALIZED = {
    "sig": (-0.01019296, 0.02751166, 1.19576786, -0.24348726),
    "bak": (-0.04976499, 0.44276479, -0.1644611, 0.96883132),
    "ovrl": (-0.00533021, 0.005101, 1.18058466, -0.11236046),
}
#: the polynomials of the first release, in ``polyval`` low-order-first order
POLY_TWO_MODEL = {
    "sig": (9.651228012789436761e-01, 6.592637550310214145e-01, 7.572372955623894730e-02),
    "bak": (-3.733460011101781717e+00, 2.700114234092929166e+00, -1.721332907340922813e-01),
    "ovrl": (8.924546794696789354e-01, 6.609981731940616223e-01, 7.600269530243179694e-02),
}


def segment(audio: np.ndarray, all_windows: bool = False, length: float = INPUT_LENGTH) -> np.ndarray:
    """Split ``audio`` into the ``[N, length * 16000]`` stack of windows DNSMOS scores.

    Audio shorter than one window is repeatedly concatenated with itself until it
    covers a window; longer audio is cut at a 1 s hop, and a trailing partial window
    is dropped. The per-window scores are averaged afterwards.

    By default the windows are the ones of ``dnsmos_local.py``. The float expressions of
    its 9.01 s windows make those that start at 7 s to 23 s (and at 119 s to 122 s) one
    sample short, and it skips them: seconds 15 to 24 of a long clip are not scored. It also
    counts whole seconds, so it can lose the last window of a clip of another length.
    ``all_windows=True`` takes each full window. The 9 s windows of the first release
    lose none.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("cannot score empty audio")
    samples = int(length * SR)
    while x.size < samples:
        x = np.concatenate([x, x])
    if all_windows:
        windows = [x[s : s + samples] for s in range(0, x.size - samples + 1, SR)]
    else:
        n_hops = int(np.floor(x.size / SR) - length) + 1
        # the float expressions of the script, whose rounding drops windows
        cut = (x[int(i * SR) : int((i + length) * SR)] for i in range(n_hops))
        windows = [w for w in cut if w.size >= samples]
    return np.stack(windows).astype(np.float32)


def _run_each_window(session: Any, feed: dict[str, np.ndarray]) -> np.ndarray:
    """The output of ``session`` for one window at a time, as the script runs it: the memory
    of a run grows with its batch."""
    x = feed["input_1"]
    return np.concatenate([session.run(None, {"input_1": x[i : i + 1]})[0] for i in range(len(x))])


#: ``resampy=``: the release whose ``kaiser_best`` filter resamples. 0.4.3 is what an install
#: of ``librosa`` 0.8.1, the version that DNS-Challenge pins, takes; 0.2.2 is an older release
#: that it also accepts.
_RESAMPLERS = {"0.4.3": kaiser_best_resample, "0.2.2": kaiser_best_022_resample}


def _resampler(resampy: str) -> Resampler:
    if resampy not in _RESAMPLERS:
        raise ValueError(f"resampy must be one of {sorted(_RESAMPLERS)}, got {resampy!r}")
    return _RESAMPLERS[resampy]


def _refuse_resample(x: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    raise ValueError(
        f"the speechmos version takes {new_sr} Hz audio, not {orig_sr} Hz: speechmos refuses such "
        "an array, and with librosa 0.10 or later it resamples a file with soxr, which this package "
        "does not have"
    )


class DNSMOS(OnnxMetric):
    """P.835 DNSMOS: speech quality (``sig``), background intrusiveness (``bak``) and
    overall quality (``ovrl``), each on the nominal 1-5 MOS scale. The upstream scripts
    do not clamp the scores and neither does this class, so a score can be below 1.

    ``version`` is ``"default"``, ``"personalized"`` or ``"two_model"``;
    ``personalized=True`` is ``version="personalized"``.

    ``all_windows=True`` scores each full window, not only the ones of the upstream script
    (see :func:`segment`).

    ``two_model`` is ``dnsmos_local.py`` of the first release (DNS-Challenge ``79c4190``): one
    model for ``sig``, one for ``bak`` and ``ovrl``, log power spectra of 9 s windows, and no
    value for a clip under 2 s. Its features are those of librosa 0.8.1. The script does not
    resample; this class does, as for the other versions. Its ``bak`` can be below 1 on
    speech with loud white noise, and its ``range`` is ``None``.
    """

    name = "dnsmos"
    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(
        self, personalized: bool = False, *, version: str = "default", resampy: str = "0.4.3",
        all_windows: bool = False, **kwargs: object,
    ) -> None:
        if personalized:
            if version not in ("default", "personalized"):
                raise ValueError(f"personalized=True cannot go with version={version!r}")
            version = "personalized"
        files = {
            "default": "sig_bak_ovr.onnx",
            "personalized": "personalized/pdnsmos_sig_bak_ovr.onnx",
            "two_model": "sig.onnx",
        }
        if version not in files:
            raise ValueError(f"version must be one of {sorted(files)}, got {version!r}")
        name = "dnsmos" if version == "default" else f"dnsmos_{version}"
        entry = ModelEntry(
            alias=name,
            hf_repo=HF_REPO,
            hf_file=files[version],
            revision=HF_REVISION,
            license="MIT",
            license_url=LICENSE_URL,
            sample_rate=SR,
            resampler=_resampler(resampy),
            description="DNSMOS P.835 sig/bak/ovrl predictor",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]
        self.version = version
        self.personalized = version == "personalized"
        self.all_windows = all_windows
        self.name = name
        if version == "two_model":
            self.range = None

    @property
    def model_info(self) -> dict[str, str | None]:
        info = super().model_info
        if self.version == "two_model":
            info["filename_bak_ovr"] = "bak_ovr.onnx"
        return info

    def _create_session(self, hf_file: str = "") -> Any:
        if self.version != "two_model":
            return super()._create_session()
        return super()._create_session(), super()._create_session("bak_ovr.onnx")

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        if self.version != "two_model":
            return {"input_1": segment(audio, all_windows=self.all_windows)}
        if audio.size < 2 * SR:
            raise ValueError("this version of DNSMOS needs at least 2 s of audio")
        feats = np.stack([_logpowspec(w) for w in segment(audio, self.all_windows, 9)])
        return {"input_1": feats.astype(np.float32)}

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        if self.version != "two_model":
            return [_run_each_window(self.session, feed)]
        return [_run_each_window(session, feed) for session in self.session]

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        if self.version == "two_model":
            sig, bak_ovr = (np.asarray(o, dtype=np.float64) for o in outputs)
            scores = {
                key: float(np.mean(np.polynomial.polynomial.polyval(raw, POLY_TWO_MODEL[key])))
                for key, raw in (("sig", sig[:, 0]), ("bak", bak_ovr[:, 1]), ("ovrl", bak_ovr[:, 2]))
            }
        else:
            raw = np.asarray(outputs[0], dtype=np.float64)  # [N, 3] = sig, bak, ovrl
            coeffs = POLYFIT_PERSONALIZED if self.personalized else POLYFIT
            scores = {
                key: float(np.mean(np.polyval(coeffs[key], raw[:, i])))
                for i, key in enumerate(("sig", "bak", "ovrl"))
            }
        if not all(np.isfinite(v) for v in scores.values()):
            raise ValueError("DNSMOS produced a non-finite score")
        return scores


class DNSMOSP808(OnnxMetric):
    """P.808 DNSMOS: a single crowdsourced-listening MOS on the 1-5 scale.

    The frontend is a 120-band log-mel spectrogram of the first 9 s of each 9.01 s
    window (the reference drops the trailing 160 samples so the model sees exactly
    900 frames), power-to-dB referenced to the window maximum and clamped 80 dB
    below it, then affinely mapped to roughly ``[-1, 0]``.

    ``version="speechmos"`` computes the features as the ``speechmos`` package does with
    librosa 0.9.1 or later (zero padding, FFT bins at ``k * sr / n_fft``). It takes 16 kHz
    audio only.

    ``all_windows=True`` scores each full window, not only the ones of the upstream script
    (see :func:`segment`). ``speechmos`` loses the same windows.
    """

    name = "dnsmos_p808"
    intrusive = False
    range = (1.0, 5.0)
    higher_is_better = True

    def __init__(
        self, *, version: str = "default", resampy: str = "0.4.3", all_windows: bool = False, **kwargs: object
    ) -> None:
        if version not in ("default", "speechmos"):
            raise ValueError(f"version must be one of ['default', 'speechmos'], got {version!r}")
        if version == "speechmos" and resampy != "0.4.3":
            raise ValueError("the speechmos version does not resample with resampy")
        name = "dnsmos_p808" if version == "default" else "dnsmos_p808_speechmos"
        entry = ModelEntry(
            alias=name,
            hf_repo=HF_REPO,
            hf_file="model_v8.onnx",
            revision=HF_REVISION,
            license="MIT",
            license_url=LICENSE_URL,
            sample_rate=SR,
            resampler=_resampler(resampy) if version == "default" else _refuse_resample,
            description="DNSMOS P.808 MOS predictor",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]
        self.version = version
        self.all_windows = all_windows
        self.name = name

    def _run(self, feed: dict[str, np.ndarray]) -> list[Any]:
        return [_run_each_window(self.session, feed)]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        windows = segment(audio, all_windows=self.all_windows)
        feats = np.stack([_p808_melspec(w[:-160], self.version == "speechmos") for w in windows])
        return {"input_1": feats.astype(np.float32)}

    def _postprocess(self, outputs: list[np.ndarray]) -> Score:
        mos = float(np.mean(np.asarray(outputs[0], dtype=np.float64)))
        if not np.isfinite(mos):
            raise ValueError("DNSMOS P.808 produced a non-finite score")
        return mos


def _logpowspec(window: np.ndarray) -> np.ndarray:
    """``[901, 161]`` log power spectrum of a 9 s window, as the first release makes it."""
    power = np.abs(stft(window, n_fft=320, hop_size=160, win_size=320, pad_mode="reflect")) ** 2.0
    return np.log10(np.maximum(power, 1e-12)).T


def _p808_melspec(window: np.ndarray, speechmos: bool = False) -> np.ndarray:
    """``[900, 120]`` log-mel feature for one P.808 window, via the shared STFT/mel."""
    # librosa 0.8.1, which upstream pins: reflect padding, and FFT bins spread up to Nyquist.
    # librosa 0.9.1 or later, as speechmos runs with, pads with zeros and puts the bins at k * sr / n_fft.
    pad_mode = "constant" if speechmos else "reflect"
    power = np.abs(stft(window, n_fft=321, hop_size=160, win_size=321, pad_mode=pad_mode)) ** 2.0
    fb = mel_filterbank(SR, 321, 120, norm="slaney", freq_grid_to_nyquist=not speechmos)
    mel = (fb @ power).astype(np.float32)
    db = 10.0 * np.log10(np.maximum(mel.astype(np.float64), 1e-10))
    db -= 10.0 * np.log10(max(float(mel.max()), 1e-10))
    db = np.maximum(db, db.max() - 80.0)
    return ((db + 40.0) / 40.0).T
