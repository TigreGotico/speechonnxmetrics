#!/usr/bin/env python
"""Write ``audiobox_aesthetics_fixture.json`` with Meta's Audiobox-Aesthetics.

The oracle is the unmodified ``audiobox_aesthetics`` package 0.0.4 of
``facebookresearch/audiobox-aesthetics`` (CC BY 4.0) with the safetensors weights of
``facebook/audiobox-aesthetics``, in float32 on the CPU.

- ``scores``: the scores of each clip, of the stereo signal of :func:`stereo` and of the
  signals of :func:`speech_at`.
- ``windows``: for each length of :data:`LENGTHS`, the number of real samples in each window
  that ``make_inference_batch`` cuts from :func:`ramp`, and the SHA-256 of the windows.
- ``pooling``: the scores of each window of one clip, before the weighted mean.

Usage, in an environment with ``audiobox_aesthetics`` and ``soundfile``::

    python generate_audiobox_aesthetics_fixture.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "audiobox_aesthetics_fixture.json"
WEIGHTS_SHA256 = "a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e"
AXES = ["CE", "CU", "PC", "PQ"]
CLIPS = [
    "demo/source.wav",  # 10.73 s: two windows
    "demo/reference_aria.wav",
    "utmost_librispeech.wav",
    "source.wav",  # 10 kHz
    "facodec_aria.wav",  # 10 kHz
    "demo/chatterbox__aria.wav",  # 24 kHz, 10.04 s: the second window holds 40 ms
]
POOLED_CLIP = "demo/source.wav"
RATES = [8000, 22050, 44100, 48000]
LENGTHS = [1, 16000, 160000, 160001, 400000]


def ramp(n_samples: int) -> np.ndarray:
    """A signal in which each sample differs from its neighbours."""
    return (np.arange(1, n_samples + 1) / 2**20).astype(np.float32)


def stereo() -> np.ndarray:
    """``[samples, 2]`` at 16 kHz: three seconds of one voice on each side."""
    import soundfile as sf

    sides = [sf.read(HERE / "audio" / "demo" / f"reference_{v}.wav", dtype="float32")[0] for v in ("aria", "sonia")]
    return np.stack([side[:48000] for side in sides], axis=1)


def speech_at(rate: int) -> np.ndarray:
    """Two seconds of a 16 kHz speech clip, played at ``rate``."""
    import soundfile as sf

    return sf.read(HERE / "audio" / "demo" / "reference_aria.wav", dtype="float32")[0][: 2 * rate]


def main() -> None:
    import soundfile as sf
    import torch
    from audiobox_aesthetics.infer import AesPredictor, make_inference_batch
    from huggingface_hub import hf_hub_download

    weights = Path(hf_hub_download("facebook/audiobox-aesthetics", "model.safetensors"))
    found = hashlib.sha256(weights.read_bytes()).hexdigest()
    if found != WEIGHTS_SHA256:
        raise SystemExit(f"model.safetensors has SHA-256 {found}, expected {WEIGHTS_SHA256}")

    # Without a checkpoint path the package loads the safetensors weights.
    predictor = AesPredictor(checkpoint_pth=None)

    def predict(audio: np.ndarray, sr: int) -> dict:
        wav = torch.from_numpy(np.atleast_2d(audio.T))
        return predictor.forward([{"path": wav, "sample_rate": sr}])[0]

    window_scores = []
    predictor.model.register_forward_hook(lambda _module, _args, preds: window_scores.append(preds))

    scores = {}
    for clip in CLIPS:
        window_scores.clear()
        scores[f"test/fixtures/audio/{clip}"] = predict(*sf.read(HERE / "audio" / clip, dtype="float32"))
        if clip == POOLED_CLIP:
            rows = torch.stack(
                [predictor.target_transform[a].inverse(window_scores[0][a]) for a in AXES], dim=-1
            )
            pooling = {"clip": f"test/fixtures/audio/{clip}", "windows": rows.tolist()}
    scores["stereo"] = predict(stereo(), 16000)
    for rate in RATES:
        scores[f"speech at {rate} Hz"] = predict(speech_at(rate), rate)

    windows = {}
    for n_samples in LENGTHS:
        wavs, masks, _, _ = make_inference_batch([torch.from_numpy(ramp(n_samples))[None]])
        windows[str(n_samples)] = {
            "real_samples": [int(m.sum()) for m in masks],
            "wav_sha256": hashlib.sha256(torch.stack(wavs).numpy().tobytes()).hexdigest(),
            "mask_sha256": hashlib.sha256(torch.stack(masks).numpy().tobytes()).hexdigest(),
        }

    OUT.write_text(json.dumps({"scores": scores, "windows": windows, "pooling": pooling}, indent=2) + "\n")
    for name, row in scores.items():
        print(name, row)


if __name__ == "__main__":
    main()
