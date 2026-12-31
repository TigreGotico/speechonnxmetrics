#!/usr/bin/env python
"""Export the UTMOST quality MOS (qMOS) head to ONNX with a dynamic time axis.

UTMOST (sarulab-speech/UTMOST, arXiv 2612.00824) is a multi-task model. Its qMOS and
category outputs do not read the requested emotion, so the exported graph needs no
emotion input: a 16 kHz mono waveform in, one qMOS (1-5) out. The graph holds the whole
inference path: centre crop to 8 s and zero-mean unit-variance scaling for WavLM, the
UTMOS22 side feature on the full waveform, the acoustic BLSTM, and the average over the
64 listener embeddings. The emotion branch, VAD head and category head are left out.

The upstream source is imported from a checkout (`--utmost-src`) of
https://github.com/sarulab-speech/UTMOST; it is not on PyPI. The weights come from a
local copy (`--weights-dir`) of https://huggingface.co/sarulab-speech/UTMOST.

Usage:
    python export_utmost.py --utmost-src UTMOST --weights-dir weights --clips-dir clips \
        --out-dir out
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class UTMOSTQuality(nn.Module):
    """(1, T) 16 kHz waveform -> (1,) qMOS, averaged over the listener embeddings."""

    def __init__(self, upstream: nn.Module):
        super().__init__()
        self.net = upstream.network
        self.register_buffer("listener_ids", upstream.listener_ids.clone())
        self.max_samples = int(upstream.config.sample_rate * upstream.config.max_duration_sec)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        net, m = self.net, self.max_samples
        # Centre crop, as UTMOST._prepare. The start index stays a tensor so the slice is
        # dynamic in the exported graph.
        length = torch.ones_like(wave[0]).sum()
        start = torch.clamp(torch.floor((length - m) / 2), min=0).long()
        cropped = wave[:, start:start + m]
        cropped = (cropped - cropped.mean()) / torch.sqrt(cropped.var(unbiased=False) + 1e-7)

        side = net.utmos22.embed(wave)
        ssl = net.backbone(cropped, None)
        side = net.utmos_proj(side).unsqueeze(1).expand(-1, ssl.size(1), -1)
        acoustic = net.acoustic_encoder(torch.cat([ssl, side], dim=-1))[0]

        listeners = net.listener_embedding(self.listener_ids)  # (L, 64)
        n = listeners.size(0)
        joint = torch.cat(
            [acoustic.expand(n, -1, -1), listeners.unsqueeze(1).expand(-1, acoustic.size(1), -1)], dim=-1
        )
        frames = 1.0 + 4.0 * torch.sigmoid(net.qmos_frame_head(joint).squeeze(-1))  # (L, F)
        return frames.mean(dim=1).mean(dim=0, keepdim=True)


def patch_pad_to_multiple(utmos22_module) -> None:
    """Drop the tail padding of the UTMOS22 transformer: it is masked out of attention and
    sliced off afterwards, so the real frames are identical, and its ``math.ceil`` on a
    traced size would freeze the length."""
    utmos22_module.pad_to_multiple = lambda x, multiple: (x, 0)


def convert_fp16(src: Path, dst: Path, min_elements: int = 1024) -> None:
    """Store the large float32 weights as float16 and cast them back to float32 at run time.

    Activations and arithmetic stay float32, so the graph runs on any ONNX Runtime provider.
    ``onnxconverter_common`` full-graph conversion produced a graph that ONNX Runtime
    refused to load (Cast type mismatch) and truncated the epsilon constants.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    casts = []
    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT or int(np.prod(init.dims)) < min_elements:
            continue
        name = init.name
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), name + "__fp16")
        init.CopyFrom(half)
        casts.append(helper.make_node("Cast", [name + "__fp16"], [name], to=TensorProto.FLOAT, name=name + "__cast"))
    for node in reversed(casts):
        graph.node.insert(0, node)
    onnx.save(model, str(dst))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--utmost-src", required=True, help="checkout of sarulab-speech/UTMOST")
    ap.add_argument("--weights-dir", required=True, help="dir with config.json and model.safetensors")
    ap.add_argument("--clips-dir", required=True, help="dir of .flac/.wav speech clips for parity")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--clips", type=int, default=20)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.utmost_src).resolve()))
    import onnxruntime as ort
    import soundfile as sf
    import utmost.utmos22 as utmos22
    from utmost.api import UTMOST

    patch_pad_to_multiple(utmos22)
    upstream = UTMOST.from_pretrained(args.weights_dir, device="cpu", fp16=False)
    model = UTMOSTQuality(upstream).eval()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fp32, fp16 = out / "utmost.onnx", out / "utmost.fp16.onnx"

    dummy = torch.randn(1, 6 * 16000) * 0.1
    with torch.inference_mode():
        torch.onnx.export(
            model, (dummy,), str(fp32),
            input_names=["wave"], output_names=["mos"],
            dynamic_axes={"wave": {1: "time"}},
            opset_version=args.opset, do_constant_folding=True, dynamo=False,
        )
    print(f"wrote {fp32}")
    convert_fp16(fp32, fp16)
    print(f"wrote {fp16}")

    clips = sorted(Path(args.clips_dir).glob("*.flac")) + sorted(Path(args.clips_dir).glob("*.wav"))
    clips = clips[: args.clips]
    sessions = {
        "fp32": ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]),
        "fp16": ort.InferenceSession(str(fp16), providers=["CPUExecutionProvider"]),
    }
    rows, worst = [], {"fp32": 0.0, "fp16": 0.0}
    for clip in clips:
        wave, sr = sf.read(str(clip), dtype="float32")
        assert sr == 16000, f"{clip.name}: expected 16 kHz, got {sr}"
        ref = upstream.predict(torch.from_numpy(wave), sample_rate=sr)["qmos"]
        row = {"clip": clip.name, "seconds": round(len(wave) / sr, 2), "torch": ref}
        for tag, sess in sessions.items():
            got = float(sess.run(None, {"wave": wave[None, :]})[0].reshape(-1)[0])
            row[tag] = got
            row[f"{tag}_absdiff"] = abs(got - ref)
            worst[tag] = float(np.maximum(worst[tag], abs(got - ref)))
        rows.append(row)
        print(json.dumps(row))
    print(f"max abs diff fp32 {worst['fp32']:.3e}  fp16 {worst['fp16']:.3e}  ({len(rows)} clips)")
    (out / "parity.json").write_text(json.dumps({"rows": rows, "max_absdiff": worst}, indent=1))
    assert worst["fp32"] < 1e-3, "fp32 parity above 1e-3"
    assert worst["fp16"] < 1.5e-2, "fp16 parity above 1.5e-2"


if __name__ == "__main__":
    main()
