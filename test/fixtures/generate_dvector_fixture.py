"""Write dvector_fixture.npz: the embeddings that TTSDS2's own d-vector code gives.

``DVectorBenchmark`` of ttsds/ttsds ``8ce85ad9e1072a542dc2a6735932a991ebf6e442``,
``src/ttsds/benchmarks/speaker/dvector.py``, runs on each signal, once with the
publisher's weights and once with seeded random weights, which the offline test can
build again. The file holds embeddings only. Run in an environment with torch 2.8.0,
torchaudio, numpy and soundfile:

    B=https://raw.githubusercontent.com/ttsds/ttsds/8ce85ad9e1072a542dc2a6735932a991ebf6e442/src/ttsds
    curl -O $B/benchmarks/speaker/dvector.py -O $B/dvector/dvector.pt
    python test/fixtures/generate_dvector_fixture.py dvector.py dvector.pt
"""
import contextlib
import hashlib
import importlib.resources
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import soundfile as sf

FIXTURES = Path(__file__).resolve().parent
SHA256 = {
    "code": "b4eef477b152d1beee7a1662547715acc6010f37af343050b715194938375d81",
    "weights": "ca2cec7aa1e74d2aad9d141546a712a08984905b28e70fc10c9534862ddebeaa",
}


def clip(name: str, rate: int | None = None) -> np.ndarray:
    """A fixture clip at 22,050 Hz; ``rate`` first reduces or raises its rate. Both steps
    are linear interpolation, so that no resampler of a library is in the input."""
    x, fs = sf.read(FIXTURES / "audio" / name, dtype="float64")
    for new in (rate or fs, 22050):
        x = np.interp(np.arange(int(x.size * new / fs)) / new, np.arange(x.size) / fs, x)
        fs = new
    return x.astype(np.float32)


def as_loaded(x: np.ndarray) -> np.ndarray:
    """``DirectoryDataset.__getitem__`` after ``librosa.load``."""
    x = np.pad(x, (0, max(0, 16000 - x.size)))
    return (x / (np.abs(x).max() + 1e-6)).astype(np.float32)


def signals() -> dict[str, np.ndarray]:
    speech = clip("demo/reference_aria.wav")
    return {
        "aria": as_loaded(speech),
        "sonia_8k": as_loaded(clip("demo/reference_sonia.wav", 8000)[:66150]),
        "chatterbox_48k": as_loaded(clip("demo/chatterbox__aria.wav", 48000)[:44100]),
        "pt_br": as_loaded(clip("lect/pt-BR_0.wav")),
        "short_100": as_loaded(speech[20000:20100]),
        "silence": as_loaded(np.zeros(30000, dtype=np.float32)),
        # around the two window rules: a last window of 11,025 samples or fewer is left out
        "no_window": speech[20000:31025],
        "one_window": speech[20000:31026],
        "two_windows": speech[20000:42051],
    }


def random_weights(shapes: dict) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {name: rng.uniform(-0.1, 0.1, shape).astype(np.float32) for name, shape in shapes.items()}


def upstream(code: str, weights: str):
    """Upstream's ``DVectorBenchmark``, with stubs for the rest of the package."""
    for part, path in (("code", code), ("weights", weights)):
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == SHA256[part], path
    stubs = {name: types.ModuleType(name) for name in (
        "ttsds", "ttsds.benchmarks", "ttsds.benchmarks.benchmark", "ttsds.util", "ttsds.util.dataset")}
    base = stubs["ttsds.benchmarks.benchmark"]
    base.Benchmark = type("Benchmark", (), {"__init__": lambda self, **kwargs: None})
    base.BenchmarkCategory = base.BenchmarkDimension = MagicMock()
    stubs["ttsds.util.dataset"].Dataset = object
    sys.modules.update(stubs)
    importlib.resources.path = lambda *_: contextlib.nullcontext(Path(weights).resolve().parent)
    spec = importlib.util.spec_from_file_location("upstream_dvector", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DVectorBenchmark()


def embeddings(bench, audio: np.ndarray) -> np.ndarray:
    """The embedding of each window that ``_get_distribution`` computes for one clip."""
    model, seen = bench.dvector, []

    def record(mel):
        seen.append(model.embed_utterance(mel))
        return seen[-1]

    dataset = types.SimpleNamespace(sample_rate=22050, iter_with_progress=lambda _: [(audio, None)])
    bench.dvector = types.SimpleNamespace(embed_utterance=record)
    if len(audio) > 11025:  # np.vstack of no window raises upstream
        bench._get_distribution(dataset)
    bench.dvector = model
    return np.array([e.numpy() for e in seen], dtype=np.float32).reshape(-1, 256)


def main(code: str, weights: str) -> None:
    import torch
    import torchaudio

    torch.set_num_threads(1)
    bench = upstream(code, weights)
    cases = signals()
    out = {f"{name}.weights": embeddings(bench, x) for name, x in cases.items()}

    state = dict(bench.dvector.named_parameters())
    random = random_weights({name: tuple(p.shape) for name, p in state.items()})
    with torch.no_grad():
        for name, parameter in state.items():
            parameter.copy_(torch.from_numpy(random[name]))
    out.update({f"{name}.random": embeddings(bench, x) for name, x in cases.items()})

    np.savez_compressed(FIXTURES / "dvector_fixture.npz", **out)
    print(f"{len(cases)} signals in, {len(out)} arrays out, torch {torch.__version__}, "
          f"torchaudio {torchaudio.__version__}, numpy {np.__version__}")


if __name__ == "__main__":
    main(*sys.argv[1:])
