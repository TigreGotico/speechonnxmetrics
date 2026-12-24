#!/usr/bin/env python
"""Export the three DNSMOS Pro models to ONNX with dynamic batch and frame axes.

The publisher releases each model as TorchScript in ``runs/<set>/model_best.pt`` of
https://github.com/fcumlin/DNSMOSPro. The graph takes the log10 STFT magnitude
``[batch, 1, frames, 161]`` and returns ``[batch, 2]``: the mean and the variance of the MOS.

Usage, in an environment with torch 2.1.0, gin-config 0.5.0 and onnx::

    python export_dnsmos_pro.py --upstream DIR --out OUT

``DIR`` is a clone of the publisher's repository at ``COMMIT``.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import torch

COMMIT = "72f0fa4f71a41e70f12718be214665b1bf4fcbec"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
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


if __name__ == "__main__":
    main()
