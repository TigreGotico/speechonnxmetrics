#!/usr/bin/env python
"""Export ``facebook/hubert-base-ls960`` to ONNX, with the hidden state that TTSDS2 reads.

HuBERT (W.-N. Hsu et al., "HuBERT: Self-Supervised Speech Representation Learning by Masked
Prediction of Hidden Units", 2021). TTSDS2 (https://github.com/ttsds/ttsds, commit
8ce85ad9e1072a542dc2a6735932a991ebf6e442) reads ``hidden_states[7]`` of this checkpoint, for
its generic HuBERT feature and for its HuBERT speaking rate. Weights are Apache-2.0, and the
exported graph carries the same licence.

The graph takes ``input_values`` ``(1, T)``, a 16 kHz waveform normalised to zero mean and
unit variance (``(x - mean) / sqrt(var + 1e-7)``, T >= 400), and returns ``hidden_states_7``
``(1, frames, 768)``, one frame for each 20 ms. The graph ends after transformer layer 7.

The script compares the graph with the torch model on random input and writes
``parity.json``. With ``--clips``, it also compares it with the extraction of TTSDS2 (the
audio chain of its ``DirectoryDataset`` and ``HubertBenchmark``, in torch), computes the
Frechet distance between the frames of the two, and writes ``frames.npz``.

Usage, in an environment with ``torch``, ``transformers``, ``onnx``, ``onnxruntime`` and,
for ``--clips``, ``librosa``::

    python export_hubert.py --out-dir out --clips test/fixtures/audio
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

REPO = "facebook/hubert-base-ls960"
REVISION = "dba3bb02fda4248b6e082697eee756de8fe8aa8a"
SHA256 = "062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad"
LAYER = 7
LIMIT = 1e-3


class HiddenState(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        # this encoder has no final layer norm, so the output of the last kept layer is
        # hidden_states[LAYER] of the whole model
        return self.inner(input_values).last_hidden_state


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.mean(0) - b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # the trace of sqrtm(ca cb) is the sum of the square roots of the eigenvalues of ca cb
    cross = np.sqrt(np.linalg.eigvals(ca @ cb).astype(complex)).sum().real
    return float(diff @ diff + np.trace(ca) + np.trace(cb) - 2 * cross)


def normalise(wave: np.ndarray) -> np.ndarray:
    return ((wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)).astype(np.float32)


def upstream_audio(path: Path) -> np.ndarray:
    """The samples that TTSDS2 gives to the feature extractor of HuBERT."""
    import librosa

    wave, _ = librosa.load(path, sr=22050)
    if wave.shape[0] < 16000:
        wave = np.pad(wave, (0, 16000 - wave.shape[0]))
    wave = wave / (np.max(np.abs(wave)) + 1e-6)
    return librosa.resample(wave, orig_sr=22050, target_sr=16000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--clips", type=Path, help="directory of WAV clips, read recursively")
    args = ap.parse_args()

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import HubertModel, Wav2Vec2FeatureExtractor

    checkpoint = Path(hf_hub_download(REPO, "pytorch_model.bin", revision=REVISION))
    found = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert found == SHA256, f"{checkpoint}: sha256 {found}"
    hf_hub_download(REPO, "config.json", revision=REVISION)

    # from_pretrained reads a .bin file with torch.load(weights_only=True)
    reference = HubertModel.from_pretrained(checkpoint.parent).eval()
    inner = HubertModel.from_pretrained(checkpoint.parent, attn_implementation="eager").eval()
    inner.encoder.layers = inner.encoder.layers[:LAYER]
    model = HiddenState(inner).eval()

    name = f"hidden_states_{LAYER}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"hubert_base_ls960_layer{LAYER}.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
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

    def run(x: np.ndarray) -> np.ndarray:
        return sess.run(None, {"input_values": x})[0]

    def torch_state(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return reference(torch.from_numpy(x), output_hidden_states=True).hidden_states[LAYER].numpy()

    report = {"file": out.name, "sha256": digest, "random": [], "clips": []}
    rng = np.random.default_rng(0)
    for samples in (400, 719, 16000, 51234, 480000):
        x = rng.standard_normal((1, samples)).astype(np.float32)
        want, got = torch_state(x), run(x)
        assert want.shape == got.shape, (samples, want.shape, got.shape)
        report["random"].append({"samples": samples, "max_absdiff": float(np.abs(want - got).max())})
        print(json.dumps(report["random"][-1]))

    if args.clips:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/hubert-large-ls960-ft", revision="ece5fabbf034c1073acae96d5401b25be96709d8"
        )
        frames_torch, frames_onnx = [], []
        for path in sorted(args.clips.rglob("*.wav")):
            wave = upstream_audio(path)
            want = torch_state(processor(wave, sampling_rate=16000, return_tensors="np").input_values)
            got = run(normalise(wave)[None])
            report["clips"].append({
                "clip": str(path.relative_to(args.clips)),
                "samples_16k": len(wave),
                "max_absdiff": float(np.abs(want - got).max()),
                "max_abs": float(np.abs(want).max()),
            })
            print(json.dumps(report["clips"][-1]))
            frames_torch.append(want[0])
            frames_onnx.append(got[0])
        a, b = np.vstack(frames_torch).astype(np.float64), np.vstack(frames_onnx).astype(np.float64)
        report["feature"] = {
            "frames": len(a),
            "mean_max_absdiff": float(np.abs(a.mean(0) - b.mean(0)).max()),
            "cov_max_absdiff": float(np.abs(np.cov(a, rowvar=False) - np.cov(b, rowvar=False)).max()),
            "cov_max_abs": float(np.abs(np.cov(a, rowvar=False)).max()),
            "frechet": frechet(a, b),
        }
        print(json.dumps(report["feature"]))
        np.savez(args.out_dir / "frames.npz", torch=a, onnx=b, lengths=[len(f) for f in frames_torch])

    (args.out_dir / "parity.json").write_text(json.dumps(report, indent=1) + "\n")
    # np.max keeps a NaN, and the comparison below is then False
    worst = np.max([r["max_absdiff"] for r in report["random"] + report["clips"]])
    print(f"worst max |onnx - torch| = {worst:.3e}")
    assert worst < LIMIT, f"parity {worst} is not below {LIMIT}"


if __name__ == "__main__":
    main()
