#!/usr/bin/env python
"""Export the encoder of ``openai/whisper-small.en`` with what TTSDS2 reads from it.

TTSDS2 (https://github.com/ttsds/ttsds, commit 8ce85ad9e1072a542dc2a6735932a991ebf6e442) takes
the 13 encoder hidden states of this model. From each state ``(batch, 1500, 768)`` it takes
``state[-1]`` and the mean over the last axis, which is the mean over the width, not over time.
The feature is the mean of these 13 vectors, 1500 values.

The graph takes ``input_features`` ``(1, 80, 3000)``, the log-mel spectrogram of
``WhisperFeatureExtractor``, and returns ``last_hidden_state`` ``(1, 1500, 768)`` and
``hidden_state_means`` ``(1, 13, 1500)``, the mean over the width of each of the 13 states. The
feature of TTSDS2 is ``hidden_state_means[0].mean(axis=0)``.

With ``--clips``, the script compares the graph with the extraction of TTSDS2 (``generate`` of
the whole Whisper model). It always writes ``parity.json``. Environment as for ``export_hubert.py``::

    python export_whisper_encoder.py --out-dir out --clips test/fixtures/audio
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from export_hubert import LIMIT, frechet, upstream_audio

REPO = "openai/whisper-small.en"
REVISION = "e8727524f962ee844a7319d92be39ac1bd25655a"
SHA256 = "6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066"


class Encoder(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, input_features: torch.Tensor):
        out = self.inner(input_features, output_hidden_states=True)
        means = torch.stack([state.mean(dim=-1) for state in out.hidden_states], dim=1)
        return out.last_hidden_state, means


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--clips", type=Path, help="directory of WAV clips, read recursively")
    args = ap.parse_args()

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    checkpoint = Path(hf_hub_download(REPO, "model.safetensors", revision=REVISION))
    found = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert found == SHA256, f"{checkpoint}: sha256 {found}"
    for name in ("config.json", "generation_config.json"):
        hf_hub_download(REPO, name, revision=REVISION)

    reference = WhisperForConditionalGeneration.from_pretrained(checkpoint.parent).eval()
    inner = WhisperForConditionalGeneration.from_pretrained(checkpoint.parent, attn_implementation="eager")
    model = Encoder(inner.model.encoder).eval()

    names = ["last_hidden_state", "hidden_state_means"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "whisper_small_en_encoder.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            (torch.randn(1, 80, 3000),),
            str(out),
            input_names=["input_features"],
            output_names=names,
            opset_version=args.opset,
            dynamo=False,
        )
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out}: {out.stat().st_size} bytes, sha256 {digest}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])

    report = {"file": out.name, "sha256": digest, "random": [], "clips": []}
    x = np.random.default_rng(0).standard_normal((1, 80, 3000)).astype(np.float32)
    with torch.no_grad():
        want = reference.model.encoder(torch.from_numpy(x), output_hidden_states=True)
    last, means = sess.run(names, {"input_features": x})
    want_means = torch.stack([s.mean(dim=-1) for s in want.hidden_states], dim=1).numpy()
    report["random"].append({
        "max_absdiff": float(np.abs(want.last_hidden_state.numpy() - last).max()),
        "means_max_absdiff": float(np.abs(want_means - means).max()),
    })
    print(json.dumps(report["random"][-1]))

    if args.clips:
        processor = WhisperFeatureExtractor.from_pretrained(REPO, revision=REVISION)
        features_torch, features_onnx = [], []
        for path in sorted(args.clips.rglob("*.wav")):
            wave = upstream_audio(path)
            x = processor(wave, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                states = reference.generate(
                    input_features=x, return_dict_in_generate=True, output_hidden_states=True
                ).encoder_hidden_states
            want = torch.stack([s[-1].mean(dim=1) for s in states]).mean(dim=0).numpy()
            last, means = sess.run(names, {"input_features": x.numpy()})
            got = means[0].mean(axis=0)
            assert want.shape == got.shape == (1500,), (want.shape, got.shape)
            report["clips"].append({
                "clip": str(path.relative_to(args.clips)),
                "states": len(states),
                "max_absdiff": float(np.abs(states[-1].numpy() - last).max()),
                "feature_max_absdiff": float(np.abs(want - got).max()),
                "feature_max_abs": float(np.abs(want).max()),
            })
            print(json.dumps(report["clips"][-1]))
            features_torch.append(want)
            features_onnx.append(got)
        a, b = np.stack(features_torch).astype(np.float64), np.stack(features_onnx).astype(np.float64)
        report["feature"] = {
            "rows": len(a),
            "max_absdiff": float(np.abs(a - b).max()),
            "cov_max_absdiff": float(np.abs(np.cov(a, rowvar=False) - np.cov(b, rowvar=False)).max()),
            "cov_max_abs": float(np.abs(np.cov(a, rowvar=False)).max()),
            "frechet": frechet(a, b),
        }
        print(json.dumps(report["feature"]))

    (args.out_dir / "parity.json").write_text(json.dumps(report, indent=1) + "\n")
    # np.max keeps a NaN, and the comparison below is then False
    worst = np.max([v for r in report["random"] + report["clips"] for k, v in r.items() if k.endswith("max_absdiff")])
    print(f"worst max |onnx - torch| = {worst:.3e}")
    assert worst < LIMIT, f"parity {worst} is not below {LIMIT}"

    times = []
    for _ in range(3):
        start = time.perf_counter()
        sess.run(names, {"input_features": x if isinstance(x, np.ndarray) else x.numpy()})
        times.append(time.perf_counter() - start)
    print(f"one 30 s window, one thread: {min(times):.2f} s to {max(times):.2f} s")


if __name__ == "__main__":
    main()
