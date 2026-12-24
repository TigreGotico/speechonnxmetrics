#!/usr/bin/env python
"""Export the masked prosody model to ONNX, cut after the layer that TTSDS2 reads.

The model is ``cdminix/masked_prosody_model`` (author on Hugging Face: ``cdminix``), with
weights under CC BY 4.0. TTSDS2 (https://github.com/ttsds/ttsds, commit
8ce85ad9e1072a542dc2a6735932a991ebf6e442) reads ``representations`` of ``return_layer=7``:
the output of conformer layer index 7 of 0 to 15.

The graph takes ``features`` int64 ``(1, 3, T)``, 1 <= T <= 5000: the pitch, energy and
voicing buckets of ``speechonnxmetrics/_dsp/mpm.py``. It returns ``representations``
``(1, T, 256)`` and ends after layer index 7.

The model code is that of TTSDS2 (``src/ttsds/util/mpm.py`` and ``mpm_modules.py``), from a
checkout that ``--ttsds-src`` names. The script compares the graph with the whole torch
model on random input and writes ``parity.json``. With ``--clips``, it also compares the
two on the input that TTSDS2 makes from each clip, and on the mean, the covariance and the
Frechet distance of the frames.

Usage, in an environment with ``torch``, ``transformers``, ``onnx``, ``onnxruntime``,
``pyyaml`` and, for ``--clips``, ``librosa``, ``pyworld`` and ``soundfile``::

    python export_masked_prosody_model.py --ttsds-src ttsds --out-dir out \\
        --clips test/fixtures/audio
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

from export_hubert import LIMIT, frechet

REPO = "cdminix/masked_prosody_model"
REVISION = "b8230cf6faac6ac3495bcb9ebad15fdebf13ad38"
SHA256 = "7a59ced3572a2df6cd6681f1d9861f70a87e65c7bfc646f9b3335809281cd34b"
LAYER = 7


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream_model(src: Path, checkpoint: Path, config: Path) -> torch.nn.Module:
    import yaml

    util = src / "src" / "ttsds" / "util"
    sys.modules["mpm_upstream"] = types.ModuleType("mpm_upstream")
    sys.modules["mpm_upstream"].__path__ = [str(util)]
    modules = load("mpm_upstream.mpm_modules", util / "mpm_modules.py")
    code = load("mpm_upstream.mpm", util / "mpm.py")
    values = yaml.safe_load(config.read_text())
    bins, max_length = values.pop("bins"), values.pop("max_length")
    margs = modules.ModelArgs(**values)
    margs.bins, margs.max_length = bins, max_length
    model = code.MaskedProsodyModel(margs)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


class Representations(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        m = self.model
        x = (m.pitch_embedding(features[:, 0]) + m.energy_embedding(features[:, 1])
             + m.vad_embedding(features[:, 2]))
        # the encoder has no final norm, so the last kept layer is the output
        return m.transformer(m.positional_encoding(x))


def upstream_features(path: Path, measures) -> np.ndarray:
    """``DirectoryDataset`` and the front end of ``MPMBenchmark`` of TTSDS2."""
    import librosa

    wave, _ = librosa.load(path, sr=22050)
    wave = np.pad(wave, (0, max(0, 16000 - wave.shape[0])))
    wave = wave / (np.max(np.abs(wave)) + 1e-6)
    frames = np.array([1000])
    pitch, energy, vad = (
        torch.tensor(measure(wave, frames)["measure"]) for measure in
        (measures.PitchMeasure(), measures.EnergyMeasure(), measures.VoiceActivityMeasure()))
    bins = torch.linspace(0, 1, 128)
    pitch = torch.bucketize(torch.clip(pitch, 50, 300) / (300 - 50), bins)
    energy = torch.bucketize(torch.clip(energy, 0, 0.2) / (0.2 - 0), bins)
    vad = torch.bucketize(torch.clip(vad, 0, 1) / (1 - 0), torch.linspace(0, 1, 2))
    n = min(len(pitch), len(energy), len(vad))
    return torch.stack([pitch[:n], energy[:n], vad[:n]]).unsqueeze(0).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ttsds-src", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--clips", type=Path, help="directory of WAV clips, read recursively")
    args = ap.parse_args()

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    checkpoint = Path(hf_hub_download(REPO, "pytorch_model.bin", revision=REVISION))
    found = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert found == SHA256, f"{checkpoint}: sha256 {found}"
    config = Path(hf_hub_download(REPO, "model_config.yml", revision=REVISION))

    reference = upstream_model(args.ttsds_src, checkpoint, config)
    cut = upstream_model(args.ttsds_src, checkpoint, config)
    cut.transformer.layers = cut.transformer.layers[:LAYER + 1]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"masked_prosody_model_layer{LAYER}.onnx"
    example = torch.zeros(1, 3, 200, dtype=torch.long)
    # the fused attention kernel of torch has no ONNX operator
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        torch.onnx.export(
            Representations(cut).eval(),
            (example,),
            str(out),
            input_names=["features"],
            output_names=["representations"],
            dynamic_axes={"features": {2: "frames"}, "representations": {1: "frames"}},
            opset_version=args.opset,
            dynamo=False,
        )
    torch.backends.mha.set_fastpath_enabled(True)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out}: {out.stat().st_size} bytes, sha256 {digest}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])

    def run(x: np.ndarray) -> np.ndarray:
        return sess.run(None, {"features": x})[0]

    def torch_state(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return reference(torch.from_numpy(x), return_layer=LAYER)["representations"].numpy()

    def compare(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        want, got = torch_state(x), run(x)
        assert want.shape == got.shape, (x.shape, want.shape, got.shape)
        return want[0], got[0], {"frames": x.shape[2], "max_absdiff": float(np.abs(want - got).max()),
                                 "max_abs": float(np.abs(want).max())}

    report = {"file": out.name, "sha256": digest, "torch": torch.__version__,
              "onnxruntime": ort.__version__, "random": [], "clips": []}
    rng = np.random.default_rng(0)
    for frames in (1, 2, 3, 7, 8, 64, 200, 513, 1000, 5000):
        x = np.stack([rng.integers(0, 129, frames), rng.integers(0, 128, frames),
                      rng.integers(0, 2, frames)])[None]
        report["random"].append(compare(x)[2])
        print(json.dumps(report["random"][-1]))

    if args.clips:
        measures = load("ttsds_measures", args.ttsds_src / "src" / "ttsds" / "util" / "measures.py")
        frames_torch, frames_onnx = [], []
        for path in sorted(args.clips.rglob("*.wav")):
            want, got, row = compare(upstream_features(path, measures))
            report["clips"].append({"clip": str(path.relative_to(args.clips)), **row})
            print(json.dumps(report["clips"][-1]))
            frames_torch.append(want)
            frames_onnx.append(got)
        a, b = (np.vstack(f).astype(np.float64) for f in (frames_torch, frames_onnx))
        report["feature"] = {
            "clips": len(frames_torch),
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

    x = np.zeros((1, 3, 862), dtype=np.int64)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        run(x)
        times.append(time.perf_counter() - start)
    print(f"10 s clip (862 frames), one thread: {min(times):.3f} s to {max(times):.3f} s")


if __name__ == "__main__":
    main()
