"""Write mpm_fixture.npz: the model input that TTSDS2's own code gives to the masked
prosody model.

``MPMBenchmark._get_distribution`` of ttsds/ttsds
``8ce85ad9e1072a542dc2a6735932a991ebf6e442`` runs with its own ``util/measures.py``; a
stand-in for the model records what it receives. No value comes from speechonnxmetrics.
Run in an environment with torch 2.8.0, librosa 0.11.0, pyworld 0.3.5, setuptools < 81,
numpy and soundfile:

    B=https://raw.githubusercontent.com/ttsds/ttsds/8ce85ad9e1072a542dc2a6735932a991ebf6e442/src/ttsds
    curl -o mpm.py $B/benchmarks/prosody/mpm.py -O $B/util/measures.py
    python test/fixtures/generate_mpm_fixture.py mpm.py measures.py
"""
import hashlib
import importlib.util
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

FIXTURES = Path(__file__).resolve().parent
SHA256 = {"mpm": "2a3527c58ea8a322b5aa27f4b26c8e5df2f68d4be920450ce5b4ae45a8bbda5f", "measures": "455a62457e7f908b3970a40c5299479b7914ee3a33275b0a712a3e3d44c988e9"}


def signals() -> dict[str, np.ndarray]:
    """Each case as float32 at 22,050 Hz."""
    clips = runpy.run_path(str(FIXTURES / "generate_world_f0_fixture.py"))["signals"]()
    cases = {name: x for name, (x, fs) in clips.items() if fs == 22050 and x.size}
    speech = cases["aria_22k"]
    rng = np.random.default_rng(0)
    # loud noise reaches the energy ceiling, and a multiple of the hop is where the frame
    # counts of the pitch and energy chains can differ
    cases["loud_22k"] = rng.uniform(-1, 1, 22050).astype(np.float32)
    cases["hops_22k"] = speech[:256 * 90]
    cases["ramp_22k"] = (speech[:44100] * np.linspace(0, 1, 44100)).astype(np.float32)
    return cases


def edge_values() -> np.ndarray:
    """Each bucket edge on the three scales, and the float32 values beside it."""
    edges = np.linspace(0, 1, 128)
    values = np.concatenate([edges, edges * 250, edges * 0.2]).astype(np.float32)
    values = np.concatenate([values, np.nextafter(values, -np.inf), np.nextafter(values, np.inf)])
    return values.astype(np.float32)


def upstream(mpm_path: str, measures_path: str):
    for key, path in (("mpm", mpm_path), ("measures", measures_path)):
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == SHA256[key], path

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    stubs = {name: types.ModuleType(name) for name in (
        "ttsds", "ttsds.util", "ttsds.util.mpm", "ttsds.util.dataset",
        "ttsds.benchmarks", "ttsds.benchmarks.benchmark")}
    stubs["ttsds.util.mpm"].MaskedProsodyModel = MagicMock()
    stubs["ttsds.util.dataset"].Dataset = object
    base = stubs["ttsds.benchmarks.benchmark"]
    base.Benchmark = type("Benchmark", (), {"__init__": lambda self, **kwargs: None})
    base.BenchmarkCategory = base.BenchmarkDimension = MagicMock()
    sys.modules.update(stubs)
    load("ttsds.util.measures", measures_path)
    return load("upstream_mpm", mpm_path).MPMBenchmark()


def main(mpm_path: str, measures_path: str) -> None:
    import librosa
    import torch

    assert librosa.__version__ == "0.11.0", librosa.__version__
    bench = upstream(mpm_path, measures_path)
    seen = []

    def model(model_input, return_layer):
        seen.append(model_input.numpy())
        return {"representations": torch.zeros(1, model_input.shape[2], 1)}

    bench.model = model
    out = {}
    cases = signals()
    for name, audio in cases.items():
        dataset = types.SimpleNamespace(
            sample_rate=22050, iter_with_progress=lambda _, a=audio: [(a.copy(), None)])
        bench._get_distribution(dataset)
        out[f"{name}.input"] = seen[-1].astype(np.int16)
        out[f"{name}.energy"] = bench.energy_measure(audio, np.array([1000]))["measure"]

    values = torch.tensor(edge_values())
    for feature, low, high in (("pitch", 50, 300), ("energy", 0, 0.2)):
        scaled = torch.clip(values, low, high) / (high - low)
        out[f"edges.{feature}"] = torch.bucketize(scaled, bench.bins).numpy().astype(np.int16)
    out["bins"] = bench.bins.numpy()
    np.savez_compressed(FIXTURES / "mpm_fixture.npz", **out)
    print(f"{len(cases)} signals in, {len(out)} arrays out, torch {torch.__version__}, "
          f"librosa {librosa.__version__}, numpy {np.__version__}")


if __name__ == "__main__":
    main(*sys.argv[1:])
