#!/usr/bin/env python
"""Write ``nisqa_versions_fixture.json`` with the ``run_predict`` path of upstream NISQA.

The oracle is the unmodified code and checkpoints of ``gabrielmittag/NISQA`` at commit
``fe84f0f252abec382b24367d5b22498a7ce34dbb``. The fixture holds the score of each clip for each
of the three checkpoints, and the package versions of the run. It also holds the scores of
:func:`long_clip`, 70 s, which upstream refuses with the ``ms_max_segments`` of its checkpoints;
for it, the script raises that setting.

Usage, in an environment with ``torch``, ``librosa``, ``pandas``, ``scipy``, ``matplotlib``,
``PyYAML``, ``tqdm`` and ``soundfile``::

    python generate_nisqa_versions_fixture.py --upstream NISQA_CLONE
"""
import argparse
import hashlib
import json
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).parent
#: our version name -> checkpoint and its SHA-256
CHECKPOINTS = {
    "dim": ("nisqa.tar", "7ec4cf937514dd3f8860b21e66fabd8ca87a168572675ef8d979c4c4ad2e805c"),
    "mos_only": ("nisqa_mos_only.tar", "16b2632bea0a481b1bba485587a8da2265f2c7797b525712ae0c072986ee783c"),
    "tts": ("nisqa_tts.tar", "c556a954cd9536360b4fe6f524ad432816509cd22f436f345b281a7851360656"),
}
CLIPS = [
    "demo/source.wav",
    "demo/reference_aria.wav",
    "demo/bicodec__aria.wav",
    "demo/chatterbox__sonia.wav",
    "utmost_librispeech.wav",
]


def long_clip():
    """The 16 kHz clips of ``CLIPS``, one after the other and repeated, cut to 70 s."""
    import numpy as np
    import soundfile as sf

    parts = []
    for clip in CLIPS:
        audio, sr = sf.read(HERE / "audio" / clip, dtype="float32")
        assert audio.ndim == 1, clip
        if sr == 16000:
            parts.append(audio)
    x = np.concatenate(parts)
    return np.tile(x, -(-70 * 16000 // x.size))[: 70 * 16000]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True, type=Path)
    args = ap.parse_args()

    sys.path.insert(0, str(args.upstream))
    import soundfile as sf
    from nisqa.NISQA_model import nisqaModel

    def predict(checkpoint, wav, **settings):
        frame = nisqaModel({
            "mode": "predict_file", "pretrained_model": str(checkpoint), "deg": str(wav),
            "output_dir": None, "ms_channel": None, "tr_bs_val": 1, "tr_num_workers": 0,
            "tr_parallel": False, **settings,
        }).predict()
        return {c[: -len("_pred")]: float(frame[c].iloc[0]) for c in frame.columns if c.endswith("_pred")}

    scores, long_scores = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "long.wav"
        sf.write(wav, long_clip(), 16000, subtype="FLOAT")
        for name, (filename, want) in CHECKPOINTS.items():
            path = args.upstream / "weights" / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != want:
                raise SystemExit(f"{path} is not the pinned checkpoint")
            scores[name] = {f"test/fixtures/audio/{c}": predict(path, HERE / "audio" / c) for c in CLIPS}
            long_scores[name] = predict(path, wav, ms_max_segments=20000)
    fixture = {
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("torch", "librosa", "numpy")},
        },
        "scores": scores,
        "long_clip": long_scores,
    }
    (HERE / "nisqa_versions_fixture.json").write_text(json.dumps(fixture, indent=2) + "\n")
    print(json.dumps(fixture, indent=2))


if __name__ == "__main__":
    main()
