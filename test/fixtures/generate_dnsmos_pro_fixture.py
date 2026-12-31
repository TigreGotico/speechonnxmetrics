#!/usr/bin/env python
"""Write ``dnsmos_pro_fixture.json`` and ``dnsmos_pro_rates.npz`` with the publisher's DNSMOS Pro.

The oracle is the unmodified ``utils.py``, ``audio.py`` and TorchScript files of
https://github.com/fcumlin/DNSMOSPro at commit 72f0fa4f71a41e70f12718be214665b1bf4fcbec,
with the versions of its ``requirements.txt`` (torch 2.1.0, librosa 0.10.2, numpy 1.26.4).
``soxr``, which the publisher does not pin, is the release that librosa takes; the JSON
names it. Run from the repository root::

    PYTHONPATH=. python test/fixtures/generate_dnsmos_pro_fixture.py --upstream DIR

``dnsmos_pro_rates.npz`` holds clips at other rates than 16 kHz, with and without noise. The
JSON holds the score of each with ``librosa.resample`` (``soxr_hq``), and the largest
difference that each resampler preset of the package makes against it, in score and in
samples.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soxr
import torch

from speechonnxmetrics._dsp import resample

FIXTURES = Path(__file__).parent
AUDIO = FIXTURES / "audio"
SR = 16000
RATES = [8000, 22050, 24000, 48000]
RATE_SOURCES = ["demo/source.wav", "demo/chatterbox__aria.wav"]
PRESETS = ["kaiser_resample", "hann_resample", "kaiser_best_resample", "kaiser_best_022_resample", "fft_resample"]
VERSIONS = {"nisqa": "NISQA", "bvcc": "BVCC", "vcc2018": "VCC2018"}
#: each clip is (file, samples): the file from its second second on, repeated or cut to that
#: length, or ``None`` for the whole file
CLIPS = [
    ("demo/source.wav", None),
    ("demo/reference_aria.wav", None),
    ("demo/reference_sonia.wav", None),
    ("demo/bicodec__aria.wav", None),
    ("lect/pt-PT_2.wav", None),
    ("utmost_librispeech.wav", None),
    ("demo/source.wav", 320),
    ("demo/source.wav", 481),
    ("demo/source.wav", 8000),
    ("demo/source.wav", 159999),
    ("demo/source.wav", 160000),
    ("demo/source.wav", 160001),
    ("demo/source.wav", 480000),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    upstream = parser.parse_args().upstream
    sys.path.insert(0, str(upstream))
    import audio
    import utils

    torch.set_num_threads(4)

    def score(model: torch.jit.ScriptModule, samples: np.ndarray) -> list[float]:
        spec = torch.FloatTensor(utils.stft(samples))
        with torch.no_grad():
            return model(spec[None, None, ...])[0].tolist()

    def crop(samples: np.ndarray) -> np.ndarray:
        return np.squeeze(audio.Audio(samples, SR).repetitive_crop(10 * SR).samples)

    rng = np.random.RandomState(0)
    rate_clips: dict[str, np.ndarray] = {}
    for source in RATE_SOURCES:
        speech, native = librosa.load(AUDIO / source, sr=None)
        for rate in RATES:
            x = speech if rate == native else librosa.resample(speech, orig_sr=native, target_sr=rate)
            x = x[: 2 * rate]
            for label, clip in (("clean", x), ("noise", x + 0.01 * rng.standard_normal(x.size))):
                key = f"{Path(source).stem}|{label}|{rate}"
                rate_clips[key] = (np.clip(clip, -1, 1) * 32767).round().astype(np.int16)
    np.savez_compressed(FIXTURES / "dnsmos_pro_rates.npz", **rate_clips)

    speech, _ = librosa.load(AUDIO / "demo/source.wav", sr=SR)
    out: dict = {
        "versions": {
            "torch": torch.__version__, "librosa": librosa.__version__,
            "numpy": np.__version__, "soxr": soxr.__version__,
        },
        "clips": [{"file": f, "samples": n} for f, n in CLIPS],
        # the publisher's front end of samples 16000 to 16480 of demo/source.wav
        "spectrogram": utils.stft(speech[SR : SR + 481]).tolist(),
        "scores": {},
        "rate_scores": {},
        "preset_max_difference": {},
        # the largest difference of one sample from soxr_hq, full scale 1.0
        "preset_max_sample_difference": {},
    }
    for key, clip in rate_clips.items():
        _, label, rate = key.split("|")
        x = clip.astype(np.float32) / 32768.0
        want = librosa.resample(x, orig_sr=int(rate), target_sr=SR, res_type="soxr_hq")
        for preset in PRESETS:
            got = getattr(resample, preset)(x, int(rate), SR)
            assert got.size == want.size, (preset, key, got.size, want.size)
            worst = out["preset_max_sample_difference"].setdefault(preset, {})
            worst[f"{label}|{rate}"] = max(worst.get(f"{label}|{rate}", 0.0), float(np.max(np.abs(got - want))))
    for version, folder in VERSIONS.items():
        model = torch.jit.load(str(upstream / "runs" / folder / "model_best.pt"), map_location="cpu")
        assert not model.training, "the publisher's example does not call eval()"
        whole, cropped = [], []
        for name, samples in CLIPS:
            x, _ = librosa.load(AUDIO / name, sr=SR)
            if samples:
                x = np.resize(x[SR:], samples)
            whole.append(score(model, x))
            cropped.append(score(model, crop(x)))
        out["scores"][version] = {"whole": whole, "crop_10s": cropped}
        out["rate_scores"][version] = {}
        for key, clip in rate_clips.items():
            _, label, rate = key.split("|")
            x = clip.astype(np.float32) / 32768.0
            want = score(model, librosa.resample(x, orig_sr=int(rate), target_sr=SR, res_type="soxr_hq"))
            out["rate_scores"][version][key] = want
            for preset in PRESETS:
                got = score(model, getattr(resample, preset)(x, int(rate), SR))
                worst = out["preset_max_difference"].setdefault(preset, {}).setdefault(f"{label}|{rate}", [0.0, 0.0])
                for i in range(2):
                    worst[i] = max(worst[i], abs(got[i] - want[i]))
    (FIXTURES / "dnsmos_pro_fixture.json").write_text(json.dumps(out, indent=1) + "\n")
    for preset, rows in out["preset_max_difference"].items():
        print(preset, {k: [round(v, 4) for v in pair] for k, pair in rows.items()})
    for preset, rows in out["preset_max_sample_difference"].items():
        print("samples", preset, {k: round(v, 5) for k, v in rows.items()})


if __name__ == "__main__":
    main()
