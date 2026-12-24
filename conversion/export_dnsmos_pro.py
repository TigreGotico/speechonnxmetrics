#!/usr/bin/env python
"""Export the three DNSMOS Pro models to ONNX with dynamic batch and frame axes.

The publisher releases each model as TorchScript in ``runs/<set>/model_best.pt`` of
https://github.com/fcumlin/DNSMOSPro. The graph takes the log10 STFT magnitude
``[batch, 1, frames, 161]`` and returns ``[batch, 2]``: the mean and the variance of the MOS.

The script then scores each clip, whole and cut to 10 s, with the publisher's ``utils.stft``
and TorchScript file and with the front end of this package and the graph. It stops when a
mean or a variance differs by ``TOLERANCE`` or more, or is NaN.

Usage, from the repository root, in an environment with the versions of the publisher's
``requirements.txt``, torch 2.1.0, gin-config 0.5.0, onnx and onnxruntime::

    PYTHONPATH=. python conversion/export_dnsmos_pro.py --upstream DIR --out OUT --clips CLIP ...

``DIR`` is a clone of the publisher's repository at ``COMMIT``. A ``CLIP`` is a WAV file, or
``FILE:SAMPLES``: the file from its second second on, repeated or cut to that many samples
at 16 kHz.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

COMMIT = "72f0fa4f71a41e70f12718be214665b1bf4fcbec"
SR = 16000
TOLERANCE = 1e-4
CHECKPOINTS = {
    "nisqa": ("NISQA", "04b280a24ad9f0d3c2507140b69b1ae6ccbdba8cfc2ed6f2bec9c821e4794959"),
    "bvcc": ("BVCC", "dfadd819314a64cbf1e753f7a58b71d67739445fa48623013a5d8e452a4c7194"),
    "vcc2018": ("VCC2018", "3531b82cafd9d76fdc8add7659903a774d37f3c42555e0d4403aa8065ae97ed5"),
}


class Graph(torch.nn.Module):
    """The publisher's network with its global max pool written as ``amax``.

    The publisher pools with a kernel of the size of its input, which a trace would fix at
    the length of the example. A trace of the TorchScript modules fails, so the layers come
    from the publisher's ``model.py`` and the weights from the TorchScript file.
    """

    def __init__(self, scripted: torch.jit.ScriptModule) -> None:
        super().__init__()
        from model import DnsmosPro

        model = DnsmosPro()
        model.load_state_dict(scripted.state_dict())
        self.convolutions = model._encoder.encoder
        self.head = model._head
        # the BVCC file holds the factor as an attribute, the other two as the constant 4
        self.variance_factor = getattr(scripted, "_variance_factor", 4.0)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        out = self.head(torch.amax(self.convolutions(spec), dim=(2, 3)))
        mean = 2 * out[:, 0:1] + 3
        variance = self.variance_factor * torch.nn.functional.softplus(out[:, 1:2])
        return torch.cat((mean, variance), dim=1)


def read_clip(clip: str) -> np.ndarray:
    import librosa

    path, _, samples = clip.partition(":")
    x = librosa.load(path, sr=SR)[0]
    return np.resize(x[SR:], int(samples)) if samples else x


def check_parity(scripted: torch.jit.ScriptModule, graph: Path, clips: list[str], version: str) -> None:
    import audio
    import onnxruntime
    import utils

    from speechonnxmetrics.mos.dnsmos_pro import log_spectrogram

    session = onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    differences = []
    for clip in clips:
        whole = read_clip(clip)
        cropped = np.squeeze(audio.Audio(whole, SR).repetitive_crop(10 * SR).samples)
        for x in (whole, cropped):
            with torch.no_grad():
                want = scripted(torch.FloatTensor(utils.stft(x))[None, None]).numpy()
            got = session.run(None, {"spec": log_spectrogram(x)[None, None].astype(np.float32)})[0]
            differences.append(np.abs(got - want)[0])
    # np.max gives NaN for a NaN anywhere, and NaN fails the comparison
    mean, variance = np.max(np.array(differences), axis=0)
    print(f"{version}: {len(clips)} clips, largest difference of mean {mean:.1e}, of variance {variance:.1e}")
    if not np.max(differences) < TOLERANCE:
        raise SystemExit(f"{graph.name} differs from the publisher by {np.max(differences)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream))
    args.out.mkdir(parents=True, exist_ok=True)
    for version, (folder, sha256) in CHECKPOINTS.items():
        checkpoint = args.upstream / "runs" / folder / "model_best.pt"
        found = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if found != sha256:
            raise SystemExit(f"{checkpoint} has sha256 {found}, not {sha256}")
        model = torch.jit.load(str(checkpoint), map_location="cpu")
        print(f"{version}: saved in {'training' if model.training else 'evaluation'} mode")
        model.eval()
        out = args.out / f"dnsmos_pro_{version}.onnx"
        torch.onnx.export(
            Graph(model).eval(),
            (torch.randn(1, 1, 400, 161),),
            str(out),
            input_names=["spec"],
            output_names=["mos"],
            dynamic_axes={"spec": {0: "batch", 2: "frames"}, "mos": {0: "batch"}},
            opset_version=17,
        )
        print(f"{out.name}: {out.stat().st_size} bytes, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
        check_parity(model, out, args.clips, version)


if __name__ == "__main__":
    main()
