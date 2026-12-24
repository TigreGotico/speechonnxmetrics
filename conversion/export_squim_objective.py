#!/usr/bin/env python
"""Export TorchAudio-SQUIM objective to ONNX with dynamic batch and time axes.

The model is ``torchaudio.pipelines.SQUIM_OBJECTIVE``. The graph takes 16 kHz audio
``[batch, samples]`` and returns ``stoi``, ``pesq`` and ``si_sdr``, each ``[batch]``.

The script then scores each clip with torchaudio's model and with the graph, and stops when
a score differs by its tolerance or more, or is NaN. A clip at another rate than 16 kHz is
resampled as each side does it.

Usage, from the repository root, in an environment with torch 2.11, torchaudio 2.11, onnx
and onnxruntime::

    PYTHONPATH=. python conversion/export_squim_objective.py --out squim_objective.onnx --clips CLIP ...

A ``CLIP`` is a mono 16-bit WAV file, or ``FILE:SAMPLES``: the file from sample 16000 on,
repeated or cut to that many samples.
"""
import argparse
import hashlib
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

SR = 16000
#: the largest difference from torchaudio that each output can have; SI-SDR is in dB
TOLERANCE = {"stoi": 1e-4, "pesq": 1e-3, "si_sdr": 1e-2}


class Layer(torch.nn.Module):
    """``nn.TransformerEncoderLayer`` in evaluation mode, with no length in a reshape.

    torch's attention puts the length of the traced example into the graph.
    """

    def __init__(self, layer: torch.nn.TransformerEncoderLayer) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.layer.self_attn
        projected = F.linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (p.unflatten(-1, (attention.num_heads, attention.head_dim)).transpose(1, 2) for p in projected)
        weights = torch.softmax(q @ k.transpose(-1, -2) / attention.head_dim**0.5, dim=-1)
        x = self.layer.norm1(x + attention.out_proj((weights @ v).transpose(1, 2).flatten(2)))
        return self.layer.norm2(x + self.layer.linear2(F.relu(self.layer.linear1(x))))


def read_clip(clip: str) -> tuple[np.ndarray, int]:
    path, _, samples = clip.partition(":")
    with wave.open(path, "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        x, rate = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768.0, f.getframerate()
    return (np.resize(x[SR:], int(samples)) if samples else x), rate


def check_parity(publisher: torch.nn.Module, graph: Path, clips: list[str]) -> None:
    import onnxruntime

    from speechonnxmetrics._dsp.resample import hann_resample

    session = onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    differences = []
    for clip in clips:
        x, rate = read_clip(clip)
        theirs = torch.from_numpy(np.array(x))[None]
        if rate != SR:
            theirs = torchaudio.functional.resample(theirs, rate, SR)
            x = hann_resample(x, rate, SR)
        with torch.no_grad():
            want = [t.item() for t in publisher(theirs)]
        got = [float(t[0]) for t in session.run(None, {"wave": x[None]})]
        differences.append(np.abs(np.subtract(got, want)))
    # np.max gives NaN for a NaN anywhere, and NaN fails the comparison
    worst = dict(zip(TOLERANCE, np.max(np.array(differences), axis=0)))
    print(f"{len(clips)} clips, largest difference", {name: f"{value:.1e}" for name, value in worst.items()})
    failed = [name for name, value in worst.items() if not value < TOLERANCE[name]]
    if failed:
        raise SystemExit(f"{graph.name} differs from torchaudio in {failed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("squim_objective.onnx"))
    parser.add_argument("--clips", nargs="+", required=True)
    args = parser.parse_args()
    publisher = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval()
    model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval()
    for branch in model.branches:
        branch[0] = Layer(branch[0])
    torch.onnx.export(
        model,
        (torch.randn(2, 32000) * 0.1,),
        str(args.out),
        input_names=["wave"],
        output_names=list(TOLERANCE),
        dynamic_axes={"wave": {0: "batch", 1: "time"}, **{name: {0: "batch"} for name in TOLERANCE}},
        opset_version=17,
        dynamo=False,
    )
    checkpoint = Path(torch.hub.get_dir()) / "torchaudio" / "models" / "squim_objective_dns2020.pth"
    for path in (checkpoint, args.out):
        print(f"{path.name}: {path.stat().st_size} bytes, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    check_parity(publisher, args.out, args.clips)


if __name__ == "__main__":
    main()
