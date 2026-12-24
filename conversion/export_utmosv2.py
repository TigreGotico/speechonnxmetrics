#!/usr/bin/env python
"""Export one fold of UTMOSv2 (``sarulab-speech/UTMOSv2``, MIT) to ONNX.

The graph takes the tensors that upstream's dataset makes, so numpy can make them:
``wave[1, 48000]`` (zero mean, unit variance), ``specs[1, 8, 512, 512]`` and the one-hot
``domain[1, 10]``. It gives ``mos[1]``.

Usage, with torch (CPU), torchaudio, torchvision, timm, transformers, librosa, tqdm, onnx and
onnxruntime installed, a checkout of https://github.com/sarulab-speech/UTMOSv2 at cc2700d on
``PYTHONPATH``, and the fold checkpoint from https://huggingface.co/sarulab-speech/UTMOSv2::

    PYTHONPATH=UTMOSv2-checkout python conversion/export_utmosv2.py \
        --checkpoint fold0_s42_best_model.pth --out utmosv2_fold0.onnx

The export needs about 4 GB of memory.
"""
import argparse

import numpy as np
import onnxruntime as ort
import timm
import torch
import transformers


def build_model(checkpoint: str):
    """Upstream's model with the weights of ``checkpoint``, which hold every parameter."""
    create = timm.create_model
    timm.create_model = lambda name, **kw: create(name, **{**kw, "pretrained": False})
    config = transformers.AutoConfig.from_pretrained("facebook/wav2vec2-base")
    transformers.AutoModel.from_pretrained = lambda *_: transformers.AutoModel.from_config(config)
    import utmosv2

    return utmosv2.create_model(checkpoint_path=checkpoint, device="cpu")


class CatAvgMax(torch.nn.Module):
    """timm's ``catavgmax`` pooling to ``(None, 1)``, which the exporter refuses."""

    def forward(self, x):
        return torch.cat([x.mean(3, keepdim=True), x.amax(3, keepdim=True)], 1)


class Graph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, wave, specs, domain):
        return self.model(wave, specs.unsqueeze(2).expand(-1, -1, 3, -1, -1), domain).squeeze(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.backends.mha.set_fastpath_enabled(False)
    model = build_model(args.checkpoint)._model.eval().requires_grad_(False)
    # the graph gets the normalised waveform, so the processor of the encoder is left out
    encoder = model.ssl.encoder
    encoder.forward = lambda x: encoder.model(x, output_hidden_states=True).hidden_states

    torch.manual_seed(0)
    inputs = (torch.randn(1, 48000), torch.rand(1, 8, 512, 512), torch.eye(10)[1:2])
    graph = Graph(model).eval()
    want = graph(*inputs).numpy()
    model.spec_long.pooling = CatAvgMax()

    torch.onnx.export(graph, inputs, args.out, input_names=["wave", "specs", "domain"],
                      output_names=["mos"], opset_version=17, dynamo=False)
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    got = session.run(None, {i.name: a.numpy() for i, a in zip(session.get_inputs(), inputs)})[0]
    worst = np.abs(got - want).max()
    print(f"wrote {args.out}; difference from torch {worst:.2e}")
    assert worst < 1.5e-4, "the graph does not match torch"


if __name__ == "__main__":
    main()
