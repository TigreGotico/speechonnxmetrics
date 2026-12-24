"""Name -> metric registry.

Two kinds of metric live here, deliberately not squeezed into one signature:

* **audio** metrics conform to :class:`speechonnxmetrics.base.Metric` — they take
  ``(deg, sr, *, ref=None, ref_sr=None)`` and return a float or a dict of floats. Both
  the pure-numpy :mod:`speechonnxmetrics.intrusive` functions and any
  :class:`~speechonnxmetrics.base.OnnxMetric` subclass fit this shape.
* **text** metrics (WER/CER/MER/WIL/WIP from :mod:`speechonnxmetrics.asr`) score two
  strings/corpora, not audio. Forcing them through the audio ``Metric`` signature would
  mean either lying about ``sample_rate``/``ref`` semantics or inventing a fake audio
  wrapper around a text comparison — instead they are registered under
  ``kind="text"`` with their own ``(reference, hypothesis) -> float`` shape, kept in
  the same registry so ``list_metrics()``/the CLI can enumerate everything in one
  place while ``score()``/``score_batch()`` (audio-only) simply never dispatch to them.

Importing this module touches neither onnxruntime nor the network — it only imports
the pure-numpy metric implementations, so ``import speechonnxmetrics`` stays fast and
offline-safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from speechonnxmetrics import asr, intrusive, mos

AudioFn = Callable[..., Any]
TextFn = Callable[..., float]

#: the licence of a metric that runs no model
NO_MODEL = "no model"
#: ``commercial_use`` of each licence; a licence that is not here gives ``"unknown"``
_COMMERCIAL_USE = {
    NO_MODEL: "yes",
    "Apache-2.0": "yes",
    "MIT": "yes",
    "CC-BY-4.0": "yes",
    "CC-BY-NC-4.0": "no",
    "CC-BY-NC-SA-4.0": "no",
}
_PACKAGE_LICENSE_URL = "https://github.com/TigreGotico/speechonnxmetrics/blob/dev/LICENSE"
_VISQOL_LICENSE_URL = "https://github.com/google/visqol/blob/a1598b143e73441b19d7ca054f55cd8f920565bf/LICENSE"


@dataclass(frozen=True)
class RegistryEntry:
    """One registered metric plus the metadata the CLI/`list_metrics` need."""

    name: str
    kind: str  # "audio" | "text"
    intrusive: bool
    requires_download: bool
    fn: AudioFn | TextFn
    range: tuple[float, float] | None = None
    higher_is_better: bool = True
    description: str = ""
    #: licence of the model that the metric runs, or ``NO_MODEL``
    license: str = "unknown"
    #: where the publisher of the model states ``license``
    license_url: str = ""

    @property
    def commercial_use(self) -> str:
        """``"yes"``, ``"no"`` or ``"unknown"``: whether ``license`` permits commercial use."""
        return _COMMERCIAL_USE.get(self.license, "unknown")


_REGISTRY: dict[str, RegistryEntry] = {}


def register(entry: RegistryEntry) -> RegistryEntry:
    """Register *entry* under its (lowercased) name; returns *entry*."""
    _REGISTRY[entry.name.lower()] = entry
    return entry


def get(name: str) -> RegistryEntry:
    """Look up a registered metric by name (case-insensitive).

    Raises :class:`KeyError` naming every available metric when ``name`` is unknown.
    """
    key = name.lower()
    if key not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown metric {name!r}. Available metrics: {known or '(none registered)'}")
    return _REGISTRY[key]


def list_metrics(
    intrusive: bool | None = None, requires_download: bool | None = None, kind: str | None = None,
    commercial_use: str | None = None,
) -> list[RegistryEntry]:
    """List registered metrics, optionally filtered by ``intrusive``/``requires_download``/``kind``/``commercial_use``.

    ``commercial_use`` is ``"yes"``, ``"no"`` or ``"unknown"``; another value raises ``ValueError``."""
    if commercial_use not in (None, "yes", "no", "unknown"):
        raise ValueError(f"commercial_use must be 'yes', 'no', 'unknown' or None, not {commercial_use!r}")
    entries: Iterable[RegistryEntry] = _REGISTRY.values()
    if intrusive is not None:
        entries = (e for e in entries if e.intrusive == intrusive)
    if requires_download is not None:
        entries = (e for e in entries if e.requires_download == requires_download)
    if kind is not None:
        entries = (e for e in entries if e.kind == kind)
    if commercial_use is not None:
        entries = (e for e in entries if e.commercial_use == commercial_use)
    return sorted(entries, key=lambda e: e.name)


def _wrap_intrusive(fn: AudioFn, *, higher_is_better: bool, range_: tuple[float, float] | None) -> AudioFn:
    """Adapt a ``metric(deg, sr, *, ref, ref_sr=None)`` function to the ``Metric``
    ``__call__`` shape, where ``ref`` is optional in the signature but required at
    call time for an intrusive metric."""

    def call(deg: Any, sr: int, *, ref: Any = None, ref_sr: int | None = None) -> float:
        return fn(deg, sr, ref=ref, ref_sr=ref_sr)

    call.__name__ = getattr(fn, "__name__", "metric")
    return call


_INTRUSIVE_SPECS: list[tuple[str, AudioFn, bool, tuple[float, float] | None]] = [
    ("stoi", intrusive.stoi, True, (0.0, 1.0)),
    ("estoi", intrusive.estoi, True, (-1.0, 1.0)),
    ("visqol_speech", intrusive.visqol_speech, True, (1.0, 5.0)),
    ("visqol_audio", intrusive.visqol_audio, True, (1.0, 5.0)),
    ("si_sdr", intrusive.si_sdr, True, None),
    ("sdr", intrusive.sdr, True, None),
    ("snr", intrusive.snr, True, None),
    ("mcd", intrusive.mcd, False, None),
    ("log_f0_rmse", intrusive.log_f0_rmse, False, None),
    ("vuv_error", intrusive.vuv_error, False, (0.0, 1.0)),
    ("lsd", intrusive.lsd, False, None),
    ("msd", intrusive.msd, False, None),
    ("mel_l1", intrusive.mel_l1, False, None),
]

for _name, _fn, _higher, _range in _INTRUSIVE_SPECS:
    # ViSQOL ships its two model files inside the package
    _visqol = _name.startswith("visqol_")
    register(
        RegistryEntry(
            name=_name,
            kind="audio",
            intrusive=True,
            requires_download=False,
            fn=_wrap_intrusive(_fn, higher_is_better=_higher, range_=_range),
            license="Apache-2.0" if _visqol else NO_MODEL,
            license_url=_VISQOL_LICENSE_URL if _visqol else _PACKAGE_LICENSE_URL,
            range=_range,
            higher_is_better=_higher,
            description=(_fn.__doc__ or "").strip().splitlines()[0] if _fn.__doc__ else "",
        )
    )

# MOS predictors: one shared instance each, so a session is built at most once per
# process and reused across every scored item. Instantiating them here is free — an
# OnnxMetric never creates its session in __init__.
_MOS_SPECS: list[tuple[str, Any, str]] = [
    ("dnsmos", mos.DNSMOS(), "DNSMOS P.835 sig/bak/ovrl quality triplet (1-5)"),
    ("dnsmos_p808", mos.DNSMOSP808(), "DNSMOS P.808 crowdsourced-listening MOS (1-5)"),
    ("sigmos", mos.SIGMOS(), "SIGMOS P.804 seven-dimension quality prediction (1-5)"),
    ("utmos", mos.UTMOS(), "UTMOS22 naturalness MOS (1-5)"),
    (
        "utmost",
        mos.UTMOST(),
        "UTMOST quality MOS for emotional speech (1-5); NonCommercial weights",
    ),
    (
        "nisqa",
        mos.NISQA(),
        "NISQA-v2 five-dimension quality prediction (1-5); NonCommercial weights",
    ),
    *((m.name, m, m.model.description) for m in map(mos.NISQA, ["dim", "mos_only", "tts"])),
    ("plcmos", mos.PLCMOS(), "PLCMOS v2 packet loss concealment MOS (1-5)"),
    *((m.name, m, f"{m.model.description} (1-5)") for m in map(mos.PLCMOS, ["v0", "v1", "v1_intrusive", "v2_val", "v2"])),
    (
        "audiobox_aesthetics",
        mos.AudioboxAesthetics(),
        "Audiobox-Aesthetics enjoyment, usefulness, complexity and production quality (1-10), not a MOS",
    ),
]

# the plain name is the model of the publisher's inference example
_MOS_SPECS.append(("dnsmos_pro", mos.DNSMOSPro(), "DNSMOS Pro MOS mean and variance, trained on NISQA (1-5)"))
for _version, _set in [("nisqa", "NISQA"), ("bvcc", "BVCC"), ("vcc2018", "VCC2018")]:
    _desc = f"DNSMOS Pro MOS mean and variance, trained on {_set} (1-5)"
    if _version == "bvcc":
        _desc += "; its training data includes samples restricted to non-commercial use"
    _MOS_SPECS.append((f"dnsmos_pro_{_version}", mos.DNSMOSPro(version=_version), _desc))

for _name, _metric, _desc in _MOS_SPECS:
    register(
        RegistryEntry(
            name=_name,
            kind="audio",
            intrusive=_metric.intrusive,
            requires_download=True,
            fn=_metric,
            range=_metric.range,
            higher_is_better=True,
            description=_desc,
            license=_metric.model.license,
            license_url=_metric.model.license_url,
        )
    )

# SCOREQ: the reference forms are intrusive, and they download a model. NonCommercial weights.
for _metric, _desc in [
    (mos.SCOREQ(), "SCOREQ MOS, natural speech"),
    (mos.SCOREQSynthetic(), "SCOREQ MOS, synthetic speech"),
    (mos.SCOREQRef(), "SCOREQ distance to clean speech, natural"),
    (mos.SCOREQRefSynthetic(), "SCOREQ distance to clean speech, synthetic"),
]:
    register(
        RegistryEntry(
            name=_metric.name,
            kind="audio",
            intrusive=_metric.intrusive,
            requires_download=True,
            fn=_metric,
            range=_metric.range,
            higher_is_better=_metric.higher_is_better,
            description=f"{_desc}; NonCommercial weights",
            license=_metric.model.license,
            license_url=_metric.model.license_url,
        )
    )

_TEXT_SPECS: list[tuple[str, TextFn, bool, tuple[float, float] | None]] = [
    ("wer", asr.wer, False, None),
    ("cer", asr.cer, False, None),
    ("mer", asr.mer, False, (0.0, 1.0)),
    ("wil", asr.wil, False, (0.0, 1.0)),
    ("wip", asr.wip, True, (0.0, 1.0)),
]

for _name, _fn, _higher, _range in _TEXT_SPECS:
    register(
        RegistryEntry(
            name=_name,
            kind="text",
            intrusive=True,
            requires_download=False,
            fn=_fn,
            license=NO_MODEL,
            license_url=_PACKAGE_LICENSE_URL,
            range=_range,
            higher_is_better=_higher,
            description=(_fn.__doc__ or "").strip().splitlines()[0] if _fn.__doc__ else "",
        )
    )
