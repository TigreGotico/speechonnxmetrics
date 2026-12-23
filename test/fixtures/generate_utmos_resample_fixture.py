"""Write ``utmos_resample_reference.npz`` and ``utmos_resample_fixture.json``: clips at
other rates, the 16 kHz audio that upstream UTMOS and UTMOST make from them, the upstream
scores, and torchaudio's Kaiser resample of the same clips.

``DIR`` holds the unmodified sources of https://github.com/tarepan/SpeechMOS at tag v1.2.0
(``SpeechMOS-1.2.0``) and https://github.com/sarulab-speech/UTMOST at commit 9b2a9da
(``UTMOST-9b2a9da32c32a5727eb0d35fccb26f53a9cb72dd``). Run from the repository root in an
environment of its own::

    uv venv /tmp/utmos && uv pip install -p /tmp/utmos/bin/python \\
        'torch<2.9' 'torchaudio<2.9' numpy soundfile safetensors huggingface_hub
    TORCHAUDIO_USE_SOX=0 /tmp/utmos/bin/python test/fixtures/generate_utmos_resample_fixture.py --upstream DIR

The script downloads both sets of weights (UTMOST's are CC BY-NC 4.0) and loads one model
at a time.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

FIXTURES = Path(__file__).parent
SOURCE = FIXTURES / "audio" / "utmost_librispeech.wav"
RATES = [8000, 22050, 48000]
#: rates whose phase offsets are not exact in float32, so the Kaiser kernel's precision shows
KAISER_RATES = [22050, 44100]
UTMOS_URL = "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt"
UTMOST_REVISION = "b2c77d39a40a7ff097b2cd722c2be910d69cc818"


def noisy_speech(rate: int) -> np.ndarray:
    """One second of speech at ``rate`` with noise, so that the clip holds content up to its
    Nyquist frequency, as int16."""
    speech, sr = torchaudio.load(SOURCE)
    x = torchaudio.functional.resample(speech[:, sr // 2 : sr // 2 + sr], sr, rate)
    x = x + 0.02 * torch.randn_like(x)
    return (x.clamp(-1, 1)[0] * 32767).round().numpy().astype(np.int16)


def as_float(samples: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(samples.astype(np.float32) / 32768.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    upstream = parser.parse_args().upstream
    sys.path[:0] = [
        str(upstream / "SpeechMOS-1.2.0"),
        str(upstream / "UTMOST-9b2a9da32c32a5727eb0d35fccb26f53a9cb72dd"),
    ]
    from speechmos.utmos22.strong.model import UTMOS22Strong
    from utmost.api import UTMOST
    from utmost.audio import load_audio

    torch.manual_seed(0)
    clips = {rate: noisy_speech(rate) for rate in sorted({*RATES, *KAISER_RATES})}
    arrays = {f"clip_{rate}": clip for rate, clip in clips.items()}
    for rate in RATES:
        upsampled = torchaudio.functional.resample(as_float(clips[rate]), rate, 16000)
        assert torch.equal(upsampled, load_audio(as_float(clips[rate]), rate))
        arrays[f"hann16_{rate}"] = upsampled.numpy()
    for rate in KAISER_RATES:
        kaiser = torchaudio.transforms.Resample(
            rate, 16000, resampling_method="sinc_interp_kaiser", lowpass_filter_width=16,
            rolloff=0.945, beta=14.769656459379492, dtype=torch.float64,
        )
        arrays[f"kaiser16_{rate}"] = kaiser(as_float(clips[rate]).double()).float().numpy()

    scores: dict[str, dict[str, float]] = {"utmos": {}, "utmost": {}}
    model = UTMOS22Strong()
    state = torch.hub.load_state_dict_from_url(UTMOS_URL, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        for rate in RATES:
            scores["utmos"][str(rate)] = float(model(as_float(clips[rate])[None], rate)[0])
    del model, state
    gc.collect()

    model = UTMOST.from_pretrained("sarulab-speech/UTMOST", device="cpu", fp16=False, revision=UTMOST_REVISION)
    for rate in RATES:
        scores["utmost"][str(rate)] = model.predict(as_float(clips[rate]), sample_rate=rate)["qmos"]

    np.savez_compressed(FIXTURES / "utmos_resample_reference.npz", **arrays)
    (FIXTURES / "utmos_resample_fixture.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(f"{len(clips)} clips, {len(arrays)} arrays, {sum(len(s) for s in scores.values())} scores", scores)


if __name__ == "__main__":
    main()
