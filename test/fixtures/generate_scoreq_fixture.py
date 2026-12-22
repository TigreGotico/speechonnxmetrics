"""Write ``scoreq_fixture.json`` with the scores of the unmodified upstream ``scoreq``
package, and ``scoreq_resample_reference.npz`` with clips at other rates and the 16 kHz
audio that ``scoreq`` makes from them.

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

import numpy as np
import torch
import torchaudio
from scoreq import Scoreq

FIXTURES = Path(__file__).parent
AUDIO = "test/fixtures/audio/"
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
#: each other rate gets two clips, A to score and B as its reference
RATES = [8000, 10000, 22050, 44100, 48000]
SPEECH = {"a": "utmost_librispeech.wav", "b": "demo/reference_sonia.wav"}
MODELS = {
    "scoreq": ("natural", "nr"),
    "scoreq_synthetic": ("synthetic", "nr"),
    "scoreq_ref": ("natural", "ref"),
    "scoreq_ref_synthetic": ("synthetic", "ref"),
}


def write_wav(path: str, samples: np.ndarray, rate: int) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.astype("<i2").tobytes())


def other_rate_clips() -> dict[str, np.ndarray]:
    """Half a second of speech at each rate, with noise so that the clip holds content up
    to its Nyquist frequency, as int16."""
    torch.manual_seed(0)
    clips = {}
    for name, source in SPEECH.items():
        speech, sr = torchaudio.load(AUDIO + source)
        speech = speech[:, 8000:16000]
        for rate in RATES:
            x = torchaudio.functional.resample(speech, sr, rate)
            x = x + 0.02 * torch.randn_like(x)
            clips[f"{name}_{rate}"] = (x.clamp(-1, 1)[0] * 32767).round().numpy().astype(np.int16)
    return clips


def main() -> None:
    out = {}
    clips = other_rate_clips()
    resampled = {}
    other = {metric: {} for metric in MODELS}
    with tempfile.TemporaryDirectory() as tmp:
        silence = str(Path(tmp) / "silence.wav")
        write_wav(silence, np.zeros(16000), 16000)  # 1 s
        for key_, samples in clips.items():
            write_wav(str(Path(tmp) / f"{key_}.wav"), samples, int(key_.split("_")[1]))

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
            for rate in RATES:
                a, b = (str(Path(tmp) / f"{n}_{rate}.wav") for n in SPEECH)
                other[metric][str(rate)] = model.predict(a) if mode == "nr" else model.predict(a, b)
                for name, clip in zip(SPEECH, (a, b)):
                    resampled[f"{name}16_{rate}"] = model.load_processing(clip)[0].numpy()
            del model
            gc.collect()

    out["other_rates"] = other
    np.savez_compressed(FIXTURES / "scoreq_resample_reference.npz", **clips, **resampled)
    (FIXTURES / "scoreq_fixture.json").write_text(json.dumps(out, indent=1) + "\n")
    count = sum(len(out[m]) + len(other[m]) for m in MODELS)
    print(f"{len(MODELS)} models, {count} scores, {len(resampled)} resampled clips")


if __name__ == "__main__":
    main()
