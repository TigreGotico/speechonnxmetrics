"""The MOS predictors DNSMOS (P.835 and P.808), SIGMOS (P.804), UTMOS, UTMOSv2, UTMOST, NISQA, PLCMOS
and SCOREQ, and Audiobox-Aesthetics, whose scores are not a MOS.

Each metric is an :class:`~speechonnxmetrics.base.OnnxMetric` subclass, so importing
this module builds no inference session and touches neither disk nor network — the
ONNX weights are fetched on first call.

NISQA's weights are CC BY-NC-SA 4.0, and the UTMOST and SCOREQ weights are CC BY-NC 4.0 (all
NonCommercial). Audiobox-Aesthetics is CC BY 4.0, and every other model here is MIT — see
``docs/models.md`` for the per-model licence split. Nothing gates their use; the choice is the caller's.
"""
from __future__ import annotations

from speechonnxmetrics.mos.audiobox_aesthetics import AudioboxAesthetics
from speechonnxmetrics.mos.dnsmos import DNSMOS, DNSMOSP808
from speechonnxmetrics.mos.nisqa import NISQA
from speechonnxmetrics.mos.plcmos import PLCMOS
from speechonnxmetrics.mos.scoreq import SCOREQ, SCOREQRef, SCOREQRefSynthetic, SCOREQSynthetic
from speechonnxmetrics.mos.sigmos import SIGMOS
from speechonnxmetrics.mos.utmos import UTMOS
from speechonnxmetrics.mos.utmost import UTMOST
from speechonnxmetrics.mos.utmosv2 import UTMOSv2, UTMOSv2FiveFold

__all__ = ["AudioboxAesthetics", "DNSMOS", "DNSMOSP808", "NISQA", "PLCMOS", "SIGMOS", "UTMOS", "UTMOST"]
__all__ += ["SCOREQ", "SCOREQRef", "SCOREQRefSynthetic", "SCOREQSynthetic", "UTMOSv2", "UTMOSv2FiveFold"]
