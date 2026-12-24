#!/usr/bin/env python
"""Export the wav2vec 2.0 and WavLM encoders that TTSDS2 reads, each cut after the state it reads.

TTSDS2 (https://github.com/ttsds/ttsds, commit 8ce85ad9e1072a542dc2a6735932a991ebf6e442) reads
``hidden_states[8]`` of ``facebook/wav2vec2-base``, the last hidden state of
``facebook/wav2vec2-base-960h`` and ``hidden_states[11]`` of ``microsoft/wavlm-base-plus``.

The graph takes ``input_values`` ``(1, T)``, a 16 kHz waveform with T >= 400, and returns
``(1, frames, 768)``. For the two wav2vec 2.0 models the waveform is normalised to zero mean and
unit variance. For WavLM it is not.

The three models normalise each channel of the first convolution over time. ONNX Runtime does
this in float32 with an error that the transformer layers make larger, so the graph computes
the mean and the variance in float64.

The script compares the graph with the torch model on random input and writes ``parity.json``.
With ``--clips``, it also compares it with the extraction of TTSDS2 and computes the Frechet
distance between the two features. Environment as for ``export_hubert.py``::

    python export_wav2vec2_family.py wav2vec2-base --out-dir out --clips test/fixtures/audio
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from export_hubert import LIMIT, frechet, normalise, upstream_audio

# name: repo, revision, weight file, its sha256, hidden state (None: the last one),
# and the repo and revision of the feature extractor that TTSDS2 uses with the model
MODELS = {
    "wav2vec2-base": (
        "facebook/wav2vec2-base", "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8",
        "pytorch_model.bin", "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21", 8,
        "facebook/wav2vec2-base-960h", "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
    ),
    "wav2vec2-base-960h": (
        "facebook/wav2vec2-base-960h", "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        "model.safetensors", "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a", None,
        "facebook/wav2vec2-base-960h", "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
    ),
    "wavlm-base-plus": (
        "microsoft/wavlm-base-plus", "4c66d4806a428f2e922ccfa1a962776e232d487b",
        "pytorch_model.bin", "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51", 11,
        "microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
    ),
}


class ChannelNorm(torch.nn.Module):
    """``GroupNorm`` with one group for each channel, with the statistics in float64."""

    def __init__(self, norm: torch.nn.GroupNorm):
        super().__init__()
        assert norm.num_groups == norm.num_channels
        self.weight, self.bias, self.eps = norm.weight, norm.bias, norm.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide = x.double()
        mean = wide.mean(dim=-1, keepdim=True)
        var = ((wide - mean) ** 2).mean(dim=-1, keepdim=True)
        y = ((wide - mean) / torch.sqrt(var + self.eps)).float()
        return y * self.weight[:, None] + self.bias[:, None]


class Encoder(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.inner(input_values).last_hidden_state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--clips", type=Path, help="directory of WAV clips, read recursively")
    args = ap.parse_args()

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    repo, revision, weights, sha256, layer, processor_repo, processor_revision = MODELS[args.model]
    checkpoint = Path(hf_hub_download(repo, weights, revision=revision))
    found = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert found == sha256, f"{checkpoint}: sha256 {found}"
    hf_hub_download(repo, "config.json", revision=revision)

    # from_pretrained reads a .bin file with torch.load(weights_only=True)
    reference = AutoModel.from_pretrained(checkpoint.parent).eval()
    inner = AutoModel.from_pretrained(checkpoint.parent, attn_implementation="eager").eval()
    # without a final layer norm, the output of layer n is hidden_states[n]
    assert not inner.config.do_stable_layer_norm
    if layer:
        inner.encoder.layers = inner.encoder.layers[:layer]
    first = inner.feature_extractor.conv_layers[0]
    first.layer_norm = ChannelNorm(first.layer_norm)

    name = f"hidden_states_{layer}" if layer else "last_hidden_state"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.model.replace("-", "_")
    out = args.out_dir / (f"{stem}_layer{layer}.onnx" if layer else f"{stem}.onnx")
    with torch.no_grad():
        torch.onnx.export(
            Encoder(inner).eval(),
            (torch.randn(1, 32000),),
            str(out),
            input_names=["input_values"],
            output_names=[name],
            dynamic_axes={"input_values": {1: "time"}, name: {1: "frames"}},
            opset_version=args.opset,
            dynamo=False,
        )
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out}: {out.stat().st_size} bytes, sha256 {digest}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
    processor = Wav2Vec2FeatureExtractor.from_pretrained(processor_repo, revision=processor_revision)

    def run(x: np.ndarray) -> np.ndarray:
        return sess.run(None, {"input_values": x})[0]

    def torch_state(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            result = reference(torch.from_numpy(x), output_hidden_states=True)
        return (result.hidden_states[layer] if layer else result.last_hidden_state).numpy()

    report = {"file": out.name, "sha256": digest, "do_normalize": processor.do_normalize, "random": [], "clips": []}
    rng = np.random.default_rng(0)
    for samples in (400, 719, 16000, 51234, 480000):
        x = rng.standard_normal((1, samples)).astype(np.float32)
        want, got = torch_state(x), run(x)
        assert want.shape == got.shape, (samples, want.shape, got.shape)
        report["random"].append({"samples": samples, "max_absdiff": float(np.abs(want - got).max())})
        print(json.dumps(report["random"][-1]))

    if args.clips:
        frames_torch, frames_onnx = [], []
        for path in sorted(args.clips.rglob("*.wav")):
            wave = upstream_audio(path)
            want = torch_state(processor(wave, sampling_rate=16000, return_tensors="np").input_values)
            got = run(normalise(wave)[None] if processor.do_normalize else wave.astype(np.float32)[None])
            report["clips"].append({
                "clip": str(path.relative_to(args.clips)),
                "samples_16k": len(wave),
                "max_absdiff": float(np.abs(want - got).max()),
                "max_abs": float(np.abs(want).max()),
            })
            print(json.dumps(report["clips"][-1]))
            frames_torch.append(want[0])
            frames_onnx.append(got[0])
        # the feature that goes to the distance: all frames, or one time mean for each clip
        if layer:
            a, b = np.vstack(frames_torch), np.vstack(frames_onnx)
        else:
            a, b = (np.stack([f.mean(0) for f in frames]) for frames in (frames_torch, frames_onnx))
        a, b = a.astype(np.float64), b.astype(np.float64)
        report["feature"] = {
            "rows": len(a),
            "max_absdiff": float(np.abs(a - b).max()),
            "mean_max_absdiff": float(np.abs(a.mean(0) - b.mean(0)).max()),
            "cov_max_absdiff": float(np.abs(np.cov(a, rowvar=False) - np.cov(b, rowvar=False)).max()),
            "cov_max_abs": float(np.abs(np.cov(a, rowvar=False)).max()),
            "frechet": frechet(a, b),
        }
        print(json.dumps(report["feature"]))

    (args.out_dir / "parity.json").write_text(json.dumps(report, indent=1) + "\n")
    # np.max keeps a NaN, and the comparison below is then False
    worst = np.max([r["max_absdiff"] for r in report["random"] + report["clips"]])
    print(f"worst max |onnx - torch| = {worst:.3e}")
    assert worst < LIMIT, f"parity {worst} is not below {LIMIT}"

    x = np.random.default_rng(0).standard_normal((1, 160000)).astype(np.float32)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        run(x)
        times.append(time.perf_counter() - start)
    print(f"10 s clip, one thread: {min(times):.2f} s to {max(times):.2f} s")


if __name__ == "__main__":
    main()
