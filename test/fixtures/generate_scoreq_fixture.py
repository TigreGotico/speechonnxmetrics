"""Write ``scoreq_fixture.json`` with the scores of the unmodified upstream ``scoreq``
package.

Run it from the repository root in an environment of its own::

    uv venv /tmp/scoreq && uv pip install -p /tmp/scoreq/bin/python scoreq==1.0.1 'torchaudio<2.9'
    TORCHAUDIO_USE_SOX=0 /tmp/scoreq/bin/python test/fixtures/generate_scoreq_fixture.py

``TORCHAUDIO_USE_SOX=0`` keeps torchaudio off the system libsox. Upstream downloads its four
ONNX files into ``~/.cache/scoreq``. The script loads one model at a time.
"""
from __future__ import annotations

import gc
import json
import tempfile
import wave
from pathlib import Path

from scoreq import Scoreq

FIXTURES = Path(__file__).parent
AUDIO = "test/fixtures/audio/"
# 16 kHz clips only: upstream and this package resample other rates differently
CLIPS = [
    "demo/reference_aria.wav",
    "demo/bicodec__aria.wav",
    "utmost_librispeech.wav",
    "lect/pt-PT_0.wav",
]
PAIRS = [
    ("demo/bicodec__aria.wav", "demo/reference_aria.wav"),
    ("demo/reference_aria.wav", "demo/reference_aria.wav"),
    ("utmost_librispeech.wav", "demo/reference_sonia.wav"),
    ("lect/pt-PT_0.wav", "demo/reference_sonia.wav"),
    ("silence", "demo/reference_aria.wav"),
    ("demo/bicodec__aria.wav", "silence"),
]
MODELS = {
    "scoreq": ("natural", "nr"),
    "scoreq_synthetic": ("synthetic", "nr"),
    "scoreq_ref": ("natural", "ref"),
    "scoreq_ref_synthetic": ("synthetic", "ref"),
}


def main() -> None:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        silence = str(Path(tmp) / "silence.wav")
        with wave.open(silence, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(bytes(32000))  # 1 s

        def path(name: str) -> str:
            return silence if name == "silence" else AUDIO + name

        def key(name: str) -> str:
            return name if name == "silence" else AUDIO + name

        for metric, (domain, mode) in MODELS.items():
            model = Scoreq(data_domain=domain, mode=mode)
            if mode == "nr":
                out[metric] = [{"deg": key(c), "score": model.predict(path(c))} for c in CLIPS]
            else:
                out[metric] = [
                    {"deg": key(d), "ref": key(r), "score": model.predict(path(d), path(r))}
                    for d, r in PAIRS
                ]
            del model
            gc.collect()

    (FIXTURES / "scoreq_fixture.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(MODELS)} models, {sum(map(len, out.values()))} scores")


if __name__ == "__main__":
    main()
