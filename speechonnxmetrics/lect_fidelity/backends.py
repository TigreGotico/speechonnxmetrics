"""Phone recogniser backends: audio in, realised IPA segments out.

Every backend is an :class:`~speechonnxmetrics.base.OnnxMetric`, so it shares the
package's lazy session, provider selection and resampling. Its output is a list of IPA
segments, obtained by greedy CTC decoding and the backend's unit table from
:mod:`speechonnxmetrics.lect_fidelity.notation`.

Decoding can be restricted to the units whose IPA lies in a given phone inventory,
the union of the two lects' phones, so the recogniser chooses only among phones
either lect has; restricting to one lect would decide the measurement before it runs.
"""
from __future__ import annotations

import abc
from collections.abc import Callable

import numpy as np

from speechonnxmetrics._dsp.audio import load_audio
from speechonnxmetrics._dsp.fbank import fbank
from speechonnxmetrics._dsp.resample import resampy_resample
from speechonnxmetrics.base import AudioLike, ModelEntry, OnnxMetric
from speechonnxmetrics.lect_fidelity import inventories as inv
from speechonnxmetrics.lect_fidelity.notation import allosaurus_to_ipa, espeak_to_ipa, unit_table
from speechonnxmetrics.lect_fidelity.phones import canonical, segment


def ctc_greedy(logits: np.ndarray, blank: int = 0) -> list[int]:
    """Best-path CTC decoding: argmax per frame, merge repeats, drop blanks."""
    best = np.asarray(logits).reshape(-1, np.asarray(logits).shape[-1]).argmax(axis=-1)
    out: list[int] = []
    prev = -1
    for unit in best.tolist():
        if unit != prev and unit != blank:
            out.append(unit)
        prev = unit
    return out


class PhoneBackend(OnnxMetric, abc.ABC):
    """A CTC phone recogniser whose output units are ``symbols``."""

    intrusive = False
    range = None
    higher_is_better = True
    #: output unit index -> backend symbol (``None`` for the blank)
    symbols: tuple[str | None, ...]
    #: backend symbol -> IPA string
    table: dict[str, str]

    def _decode(self, logits: np.ndarray, inventory: frozenset[str] | None) -> list[int]:
        logits = np.asarray(logits, dtype=np.float32).reshape(-1, np.asarray(logits).shape[-1])
        if inventory is not None:
            logits = np.where(self._allowed(inventory)[None, :], logits, -np.inf)
        return ctc_greedy(logits)

    def _allowed(self, inventory: frozenset[str]) -> np.ndarray:
        """Output units kept by an inventory restriction: the blank, and every unit
        whose IPA segments all lie in ``inventory`` (canonical forms)."""
        allowed = np.zeros(len(self.symbols), dtype=bool)
        allowed[0] = True
        for i, symbol in enumerate(self.symbols[1:], 1):
            ipa = self.table.get(symbol or "")
            if ipa and all(canonical(s) in inventory for s in segment(ipa)):
                allowed[i] = True
        return allowed

    def _to_ipa(self, units: list[int]) -> list[str]:
        return segment("".join(self.table.get(self.symbols[u] or "", "") + " " for u in units))

    def _postprocess(self, outputs: list[np.ndarray]) -> list[str]:  # type: ignore[override]
        return self._to_ipa(self._decode(outputs[0], None))

    def logits(self, audio: AudioLike, sr: int | None = None) -> np.ndarray:
        """The model's per-frame output scores for ``audio``."""
        x, out_sr = self._load(audio, sr)
        return self.session.run(None, self._frontend(x, out_sr))[0]

    def raw(self, audio: AudioLike, sr: int | None = None) -> list[str]:
        """The backend's own symbols for ``audio``, before mapping."""
        symbols = (self.symbols[u] for u in ctc_greedy(self.logits(audio, sr)))
        return [s for s in symbols if s is not None]

    def phones(
        self, audio: AudioLike, sr: int | None = None, inventory: frozenset[str] | None = None
    ) -> list[str]:
        """The realised IPA segments of ``audio``, decoded among the units whose IPA
        lies in ``inventory`` when one is given."""
        return self.phones_from_logits(self.logits(audio, sr), inventory)

    def phones_from_logits(self, logits: np.ndarray, inventory: frozenset[str] | None = None) -> list[str]:
        """:meth:`phones` from scores already computed by :meth:`logits`."""
        return self._to_ipa(self._decode(logits, inventory))


#: Kaldi MFCC parameters of the Allosaurus ``uni2005`` model (its ``pm_config.json``).
ALLOSAURUS_SR = 8000
_WIN, _HOP, _BANKS, _LOW, _HIGH, _LIFTER = 200, 80, 40, 40.0, 3800.0, 22
#: Allosaurus gives a band of exactly zero energy the float64 epsilon, not Kaldi's float32
#: epsilon, and keeps a smaller non-zero energy, which a resample leaves at the edge of a
#: silence. The normalisation spreads such a value over every frame.
_FLOOR = float(np.finfo(np.float64).eps)


def _dct_ortho(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.sqrt(2.0 / n) * np.cos(np.pi * k * (2 * i + 1) / (2 * n))
    m[0] /= np.sqrt(2.0)
    return m


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    """``audio`` in ``[-1, 1]`` stored as 16-bit PCM and read back, as Allosaurus reads its
    input from a WAV file. A 16-bit source keeps its samples. Allosaurus is sensitive at
    this level."""
    pcm = np.clip(np.rint(np.asarray(audio, dtype=np.float64) * 32768.0), -32768, 32767)
    return pcm.astype(np.float32) / 32768.0


def allosaurus_features(audio: np.ndarray) -> np.ndarray:
    """Allosaurus input features for 8 kHz mono audio in ``[-1, 1]``: ``(T/3, 120)``.

    40 Kaldi MFCCs (povey window, 40 mel banks over 40 to 3800 Hz, DCT-II, lifter 22,
    no energy coefficient) on 16-bit sample values, normalised to zero mean and unit
    variance per coefficient over the utterance, then each frame stacked with its two
    neighbours, wrapping at the edges, and every third stacked frame kept.
    """
    x = np.asarray(audio, dtype=np.float64).reshape(-1) * 32768.0
    if x.size < _WIN:
        x = np.pad(x, (0, _WIN - x.size))
    logmel = fbank(
        x, ALLOSAURUS_SR, _WIN, _HOP, _BANKS, window="povey", low_freq=_LOW, high_freq=_HIGH, floor=_FLOOR,
        floor_zeros_only=True
    )
    cep = logmel.astype(np.float64) @ _dct_ortho(_BANKS).T
    cep *= 1.0 + (_LIFTER / 2.0) * np.sin(np.pi * np.arange(_BANKS) / _LIFTER)
    std = cep.std(axis=0)
    cep = (cep - cep.mean(axis=0)) / np.where(std > 0, std, 1.0)
    stacked = np.concatenate([np.roll(cep, 1, axis=0), cep, np.roll(cep, -1, axis=0)], axis=1)
    return stacked[::3].astype(np.float32)


class AllosaurusBackend(PhoneBackend):
    """Allosaurus ``uni2005``, a universal phone recogniser; GPL-3.0 weights. The
    default backend."""

    name = "allosaurus"
    symbols = (None,) + inv.ALLOSAURUS_INVENTORY
    table = unit_table(inv.ALLOSAURUS_INVENTORY, allosaurus_to_ipa)

    def __init__(self, model: str | None = None, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="allosaurus",
            hf_repo="OpenVoiceOS-Model-Exports/allosaurus-onnx",
            hf_file=model or "allosaurus_uni2005.onnx",
            revision="1234e2ef6ee47275cd865e5836a974ecb98bcf6f",
            license="GPL-3.0",
            sample_rate=ALLOSAURUS_SR,
            description="Allosaurus uni2005 universal phone recogniser, acoustic model only",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _load(self, audio: AudioLike, sr: int | None) -> tuple[np.ndarray, int]:
        # Allosaurus reads 16-bit samples at the rate of the file, then resamples them
        x, rate = load_audio(audio, sample_rate=sr)
        return resampy_resample(to_pcm16(x), rate, ALLOSAURUS_SR), ALLOSAURUS_SR

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        return {"feats": allosaurus_features(audio)[np.newaxis]}


class Wav2Vec2EspeakBackend(PhoneBackend):
    """``facebook/wav2vec2-xlsr-53-espeak-cv-ft``, XLSR-53 fine-tuned on espeak-ng
    phones over Common Voice; Apache-2.0 weights.

    It cannot judge Brazilian Portuguese: its Portuguese training labels came from
    espeak-ng's European voice, so it writes European phones (``ɨ``, coda ``ʃ``) for
    Brazilian speech. It is kept for comparison and for lect pairs where that bias is
    measured not to apply."""

    name = "wav2vec2_espeak"
    symbols = (None,) + inv.ESPEAK_INVENTORY[1:]
    table = unit_table(inv.ESPEAK_INVENTORY, espeak_to_ipa)

    def __init__(self, model: str | None = None, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="wav2vec2_espeak",
            hf_repo="OpenVoiceOS-Model-Exports/wav2vec2-xlsr-53-espeak-cv-ft-onnx",
            hf_file=model or "wav2vec2_xlsr53_espeak_cv_ft.onnx",
            revision="b07c09a08486c38f4c736cb1735e030f40e37bb7",
            license="Apache-2.0",
            sample_rate=16000,
            description="XLSR-53 fine-tuned on espeak-ng phone labels over Common Voice",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size < 400:
            x = np.pad(x, (0, 400 - x.size))
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        return {"input_values": x[np.newaxis].astype(np.float32)}


#: Output units 1..50 of the phone head of the Arabic aligner; unit 0 is the CTC blank.
ARABIC_ALIGNER_INVENTORY: tuple[str, ...] = (
    "a", "aː", "b", "d", "dˤ", "eː", "f", "h", "i", "iː", "j", "k", "l", "m", "n", "oː",
    "p", "q", "r", "s", "sˤ", "t", "tˤ", "u", "uː", "v", "w", "x", "z", "ð", "ðˤ", "ħ",
    "ɑ", "ɑː", "ɡ", "ɣ", "ɪ", "ɪː", "ɫ", "ʁ", "ʃ", "ʊ", "ʊː", "ʒ", "ʔ", "ʕ", "ˈ", "θ",
    "χ", "ə",
)
#: Symbols that arbtok writes and the phone head does not have, with the nearest symbol
#: of the head. The map applies only where no symbol of the head matches, so ``eː``
#: stays ``eː`` and a short ``e`` becomes ``ɪ``.
ARABIC_ALIGNER_SYMBOL_MAP = {"ɛː": "eː", "ɛ": "a", "e": "ɪ"}


class ArabicAlignerBackend(PhoneBackend):
    """The phone head of the Arabic forced aligner ``TigreGotico/arabic-phone-aligner``:
    raw 16 kHz audio in, log-probabilities of 50 phones and the blank out, one frame for
    each 20 ms."""

    name = "arabic_aligner"
    symbols = (None,) + ARABIC_ALIGNER_INVENTORY
    table = {s: s for s in ARABIC_ALIGNER_INVENTORY}

    def __init__(self, model: str | None = None, **kwargs: object) -> None:
        entry = ModelEntry(
            alias="arabic_aligner",
            hf_repo="TigreGotico/arabic-phone-aligner",
            hf_file=model or "onnx/model.onnx",
            revision="6d866ff011dbbef65a2387639040fb25bb0b6b2d",
            license="CC-BY-NC-4.0",
            sample_rate=16000,
            description="Phone head of the Arabic forced aligner, CTC over 50 phones",
        )
        super().__init__(entry, **kwargs)  # type: ignore[arg-type]
        # every symbol of the head, longest first, then the mapped symbols
        units = sorted(ARABIC_ALIGNER_INVENTORY, key=len, reverse=True)
        mapped = sorted(ARABIC_ALIGNER_SYMBOL_MAP, key=len, reverse=True)
        self._match = [(u, self.symbols.index(u)) for u in units]
        self._match += [(m, self.symbols.index(ARABIC_ALIGNER_SYMBOL_MAP[m])) for m in mapped]

    def _frontend(self, audio: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size < 400:
            x = np.pad(x, (0, 400 - x.size))
        return {"input_values": x[np.newaxis]}

    def logits(self, audio: AudioLike, sr: int | None = None) -> np.ndarray:
        x, out_sr = self._load(audio, sr)
        return self.session.run(["phone_logits"], self._frontend(x, out_sr))[0][0]

    def log_probs(self, audio: AudioLike, sr: int | None = None) -> np.ndarray:
        """Log-probabilities ``(frames, 51)`` of ``audio``; unit 0 is the blank."""
        z = self.logits(audio, sr).astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def tokenise(self, ipa: str) -> tuple[int, ...]:
        """The unit ids of an IPA string, by longest match over the head's symbols, then
        over :data:`ARABIC_ALIGNER_SYMBOL_MAP`. Raises ``ValueError`` on any other symbol."""
        out, i = [], 0
        while i < len(ipa):
            for symbol, unit in self._match:
                if ipa.startswith(symbol, i):
                    out.append(unit)
                    i += len(symbol)
                    break
            else:
                raise ValueError(f"{ipa[i]!r} at position {i} of {ipa!r} is not a symbol of the {self.name} backend")
        return tuple(out)


BACKENDS: dict[str, Callable[..., PhoneBackend]] = {
    "allosaurus": AllosaurusBackend,
    "wav2vec2_espeak": Wav2Vec2EspeakBackend,
    "arabic_aligner": ArabicAlignerBackend,
}
