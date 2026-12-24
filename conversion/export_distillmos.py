#!/usr/bin/env python
"""Export DistillMOS to ONNX with a dynamic batch axis.

The model is ``distillmos.ConvTransformerSQAModel`` of https://github.com/microsoft/Distill-MOS
(PyPI ``distillmos`` 0.9.1). The graph takes windows of 122880 samples at 16 kHz,
``[windows, 122880]``, and returns the MOS of each window, ``[windows, 1]``. The caller cuts
the windows and averages them, as ``forward`` of the model does.

The script then scores each clip with the publisher's model and with the windows of this
package and the graph, and stops when a score differs by ``TOLERANCE`` or more, or is NaN. A
clip at another rate than 16 kHz is resampled as each side does it.

Usage, from the repository root, in an environment with ``distillmos==0.9.1``, torch 2.11.0,
torchaudio 2.11.1, onnx and onnxruntime::

    PYTHONPATH=. python conversion/export_distillmos.py --out distillmos.onnx --clips CLIP ...

A ``CLIP`` is a mono 16-bit WAV file, or ``FILE:SAMPLES``: the file from sample 16000 on,
repeated or cut to that many samples.
"""
import argparse
import hashlib
import math
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

N_FFT = 320
HOP = 160
WINDOW_SAMPLES = 122880
SR = 16000
TOLERANCE = 1e-4


class Graph(torch.nn.Module):
    """The publisher's forward pass for one window each, with ``torch.stft`` written as a
    convolution with the DFT basis, which ONNX holds."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.cnn = model.cnn.cnn
        self.head = model.transformer_pool_attn
        angle = 2 * math.pi * torch.outer(torch.arange(N_FFT // 2 + 1), torch.arange(N_FFT)).double() / N_FFT
        window = torch.hann_window(N_FFT, dtype=torch.float64)
        basis = torch.cat((torch.cos(angle) * window, -torch.sin(angle) * window))
        self.register_buffer("basis", basis.float().unsqueeze(1))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        x = wave / (torch.amax(torch.abs(wave), dim=1, keepdim=True) + 1e-8)
        x = F.pad(x.unsqueeze(1), ((N_FFT - HOP) // 2, (N_FFT - HOP) // 2), mode="reflect")
        spectrum = F.conv1d(x, self.basis, stride=HOP)
        real, imag = spectrum.split(N_FFT // 2 + 1, dim=1)
        magnitude = torch.clip((real**2 + imag**2) ** 0.5, 1e-12).unsqueeze(1)
        compressed = magnitude**0.3 * torch.stack((real, imag), dim=1) / magnitude
        features = torch.flatten(self.cnn(compressed), 1, 2)
        return 1 + 4 * self.head(features.permute(0, 2, 1))


def read_clip(clip: str) -> tuple[np.ndarray, int]:
    path, _, samples = clip.partition(":")
    with wave.open(path, "rb") as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        x, rate = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768.0, f.getframerate()
    return (np.resize(x[SR:], int(samples)) if samples else x), rate


def check_parity(publisher: torch.nn.Module, graph: Path, clips: list[str]) -> None:
    import onnxruntime
    import torchaudio

    from speechonnxmetrics._dsp.resample import hann_resample
    from speechonnxmetrics.mos.distillmos import windows

    session = onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    differences = []
    for clip in clips:
        x, rate = read_clip(clip)
        theirs = torch.from_numpy(np.array(x))[None]
        if rate != SR:
            theirs = torchaudio.transforms.Resample(rate, SR)(theirs)
            x = hann_resample(x, rate, SR)
        with torch.no_grad():
            want = publisher(theirs).item()
        got = np.mean(session.run(None, {"wave": windows(x)})[0])
        differences.append(abs(float(got) - want))
    # np.max gives NaN for a NaN anywhere, and NaN fails the comparison
    worst = np.max(differences)
    print(f"{len(clips)} clips, largest difference {worst:.1e}")
    if not worst < TOLERANCE:
        raise SystemExit(f"{graph.name} differs from the publisher by {worst}")


def main() -> None:
    from distillmos import ConvTransformerSQAModel

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("distillmos.onnx"))
    parser.add_argument("--clips", nargs="+", required=True)
    args = parser.parse_args()
    # the fast path of torch's transformer encoder has no ONNX operator
    torch.backends.mha.set_fastpath_enabled(False)
    publisher = ConvTransformerSQAModel().eval()
    model = Graph(publisher).eval()
    torch.onnx.export(
        model,
        (torch.randn(2, WINDOW_SAMPLES) * 0.1,),
        str(args.out),
        input_names=["wave"],
        output_names=["mos"],
        dynamic_axes={"wave": {0: "windows"}, "mos": {0: "windows"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"{args.out.name}: {args.out.stat().st_size} bytes, sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}")
    check_parity(publisher, args.out, args.clips)


if __name__ == "__main__":
    main()
