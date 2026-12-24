#!/usr/bin/env python
"""Export the NISQA ``mos_only`` and ``tts`` checkpoints to ONNX and check them against torch.

The checkpoints and the model code are those of ``gabrielmittag/NISQA`` at commit
``fe84f0f252abec382b24367d5b22498a7ce34dbb``. The weights are CC BY-NC-SA 4.0, and so is each
export. The graphs have the input of ``nisqa.onnx``: ``segments`` of shape
``[batch, n_segments, 1, 48, 15]``, without padding and without ``n_wins``.

Usage, in an environment with ``torch``, ``onnx``, ``onnxruntime``, ``librosa``, ``pandas``,
``scipy``, ``matplotlib``, ``PyYAML`` and ``tqdm``::

    python export_nisqa.py --upstream NISQA_CLONE --out DIR
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

CHECKPOINTS = {
    "nisqa_mos_only": "16b2632bea0a481b1bba485587a8da2265f2c7797b525712ae0c072986ee783c",
    "nisqa_tts": "c556a954cd9536360b4fe6f524ad432816509cd22f436f345b281a7851360656",
}
#: numbers of segments of the parity check
LENGTHS = (1, 2, 7, 50, 333, 1300)


def build(upstream: Path, name: str):
    """The unmodified upstream model with the weights of ``name``."""
    import torch

    sys.path.insert(0, str(upstream))
    from nisqa import NISQA_lib

    path = upstream / "weights" / f"{name}.tar"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINTS[name]:
        raise SystemExit(f"{path} is not the pinned checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = checkpoint["args"]
    keys = NISQA_lib.NISQA.__init__.__code__.co_varnames[1 : NISQA_lib.NISQA.__init__.__code__.co_argcount]
    model = NISQA_lib.NISQA(**{k: args[k] for k in keys if k in args})
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


def unpadded(model):
    """``model`` for clips without padding. Upstream masks and packs by ``n_wins``, which does
    not trace to a graph with a free number of segments."""
    import torch
    from torch.nn import functional as F

    class Unpadded(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, segments):
            batch, n = segments.shape[0], segments.shape[1]
            x = segments.reshape(batch * n, 1, segments.shape[3], segments.shape[4])
            original = F.adaptive_max_pool2d
            F.adaptive_max_pool2d = window_max
            try:
                x = self.model.cnn.model(x).reshape(batch, n, -1)
            finally:
                F.adaptive_max_pool2d = original
            td = self.model.time_dependency.model
            if hasattr(td, "lstm"):
                # an explicit state keeps the batch size out of the graph
                state = x.new_zeros(2, x.shape[0], td.lstm.hidden_size)
                x = td.lstm(x, (state, state))[0]
                hidden = td.lstm.hidden_size
                pooled = torch.cat((x[:, -1, :hidden], x[:, 0, hidden:]), dim=1)
                return self.model.pool.model.linear(pooled)
            x = td.norm1(td.linear(x))
            for layer in td.layers:
                x = layer.norm1(x + attention(layer.self_attn, x))
                x = layer.norm2(x + layer.linear2(F.relu(layer.linear1(x))))
            pool = self.model.pool.model
            weights = torch.softmax(pool.linear2(F.relu(pool.linear1(x))).transpose(2, 1), dim=2)
            return pool.linear3(torch.bmm(weights, x).squeeze(1))

    def window_max(x, output_size):
        """``F.adaptive_max_pool2d`` with each window written out, which ONNX can trace."""
        for dim, out in ((2, output_size[0]), (3, output_size[1])):
            size = int(x.shape[dim])
            windows = [
                x.narrow(dim, i * size // out, -(-(i + 1) * size // out) - i * size // out).amax(dim, keepdim=True)
                for i in range(out)
            ]
            x = torch.cat(windows, dim=dim)
        return x

    def attention(mha, x):
        """``nn.MultiheadAttention`` with one head; a trace of it keeps the sequence length."""
        d = x.shape[-1]
        q, k, v = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).split(d, dim=-1)
        weights = torch.softmax(q @ k.transpose(1, 2) / d**0.5, dim=-1)
        return mha.out_proj(weights @ v)

    return Unpadded().eval()


def check(model, path: Path, name: str) -> None:
    """Compare the graph with the unmodified upstream forward pass."""
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for n in LENGTHS:
        x = rng.uniform(-60.0, 30.0, (2, n, 1, 48, 15)).astype(np.float32)
        with torch.no_grad():
            want = model(torch.from_numpy(x), torch.tensor([n, n])).numpy()
        got = session.run(None, {"segments": x})[0]
        difference = float(np.abs(got - want).max())
        print(f"{name}: {n} segments, largest difference {difference:.2e}")
        worst = max(worst, difference)
    if worst > 1e-4:
        raise SystemExit(f"{name}: the export differs from torch by {worst:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    import torch

    args.out.mkdir(parents=True, exist_ok=True)
    for name in CHECKPOINTS:
        model = build(args.upstream, name)
        path = args.out / f"{name}.onnx"
        torch.onnx.export(
            unpadded(model), (torch.zeros(1, 20, 1, 48, 15),), str(path), opset_version=17, dynamo=False,
            input_names=["segments"], output_names=["scores"],
            dynamic_axes={"segments": {0: "batch", 1: "n_segments"}, "scores": {0: "batch"}},
        )
        check(model, path, name)
        print(name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
