#!/usr/bin/env python
"""Export Meta's Audiobox-Aesthetics to ONNX and check it against Meta's package.

The graph scores one window of 10 s at 16 kHz::

    wav[1, 160000] float32, mask[1, 160000] bool (true on real samples)  ->  scores[1, 4]

``scores`` holds CE, CU, PC and PQ, with the mean and standard deviation of the checkpoint
applied. The weights come from ``model.safetensors`` of ``facebook/audiobox-aesthetics``
(CC BY 4.0) at a pinned revision, so no pickle is loaded.

Each recording on the command line goes through Meta's ``AesPredictor`` in float32 and
through ``speechonnxmetrics`` with the new graph. The script fails when a score differs by
more than ``TOLERANCE``.

Usage, in an environment with ``audiobox_aesthetics``, ``onnx``, ``onnxruntime`` and
``soundfile``. Use torch 2.15.0: the graph that torch 2.9.1 writes does not load in ONNX
Runtime::

    python conversion/export_audiobox_aesthetics.py --out audiobox-aesthetics.onnx \\
        test/fixtures/audio/demo/source.wav test/fixtures/audio/source.wav
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from audiobox_aesthetics.infer import AesPredictor
from audiobox_aesthetics.model.aes import AXES_NAME, AesMultiOutput
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from speechonnxmetrics.mos import AudioboxAesthetics  # noqa: E402

UPSTREAM = "facebook/audiobox-aesthetics"
REVISION = "9b1dd8e5df9af7216e836a98974fe3b82c56ded6"
SHA256 = {
    "config.json": "0b8eabc5ced92cefed116a3aca8f1e59d2a33dc4d376b9e86dfb9c072e1d280d",
    "model.safetensors": "a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e",
}
#: the tolerance of the parity test in test/test_audiobox_aesthetics.py
TOLERANCE = 5e-5


def pinned(name: str) -> Path:
    path = Path(hf_hub_download(UPSTREAM, name, revision=REVISION))
    with path.open("rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != SHA256[name]:
        raise SystemExit(f"{name} has SHA-256 {found}, expected {SHA256[name]}")
    return path


def load_upstream() -> AesMultiOutput:
    model = AesMultiOutput(**json.loads(pinned("config.json").read_text()))
    model.load_state_dict(load_file(pinned("model.safetensors")))
    return model.eval()


class Scores(torch.nn.Module):
    def __init__(self, model: AesMultiOutput):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([model.target_transform[a]["mean"] for a in AXES_NAME]))
        self.register_buffer("std", torch.tensor([model.target_transform[a]["std"] for a in AXES_NAME]))

    def forward(self, wav: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        preds = self.model({"wav": wav.unsqueeze(1), "mask": mask.unsqueeze(1)})
        return torch.stack([preds[a] for a in AXES_NAME], dim=-1) * self.std + self.mean


def export(model: AesMultiOutput, out: Path) -> None:
    wav = torch.randn(1, 160000, generator=torch.Generator().manual_seed(0)) * 0.1
    mask = torch.arange(160000)[None] < 120000
    with torch.no_grad():
        torch.onnx.export(
            Scores(model).eval(), (wav, mask), str(out),
            input_names=["wav", "mask"], output_names=["scores"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )


def check(model: AesMultiOutput, out: Path, clips: list[str]) -> None:
    predictor = AesPredictor(checkpoint_pth=None)
    predictor.model = model  # the pinned weights
    metric = AudioboxAesthetics()
    metric.model.hf_file = str(out)
    diffs = []
    for clip in clips:
        audio, sr = sf.read(clip, dtype="float32", always_2d=True)
        want = predictor.forward([{"path": torch.from_numpy(audio.T.copy()), "sample_rate": sr}])[0]
        got = metric(audio, sr)
        diff = np.max([abs(got[a.lower()] - want[a]) for a in AXES_NAME])  # keeps a NaN
        diffs.append(diff)
        print(f"{clip}: {len(audio) / sr:.2f} s at {sr} Hz, max |onnx - torch| {diff:.2e}")
    worst = np.max(diffs)
    print(f"{len(clips)} recordings, worst difference {worst:.2e}, limit {TOLERANCE:.0e}")
    assert worst < TOLERANCE, f"parity failed: {worst}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="+", help="recordings at any rate and length, for the parity check")
    ap.add_argument("--out", type=Path, default=Path("audiobox-aesthetics.onnx"))
    args = ap.parse_args()

    model = load_upstream()
    export(model, args.out)
    check(model, args.out, args.wav)
    with args.out.open("rb") as f:
        print(f"{args.out}: {args.out.stat().st_size} bytes, sha256 {hashlib.file_digest(f, 'sha256').hexdigest()}")


if __name__ == "__main__":
    main()
