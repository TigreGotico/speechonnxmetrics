"""Write ``ttsds_wespeaker.npz`` with the clip loader and WeSpeaker feature of TTSDS.

The clips go through ``DirectoryDataset``, ``TarDataset`` and ``WeSpeakerBenchmark`` of
upstream, with its soxr resampling and ``pyannote.audio``. Nothing comes from this
package.

Run in a separate environment, with a clone of https://github.com/ttsds/ttsds at
commit 8ce85ad9e1072a542dc2a6735932a991ebf6e442::

    uv venv -p 3.12 venv
    uv pip install --python venv/bin/python --index https://download.pytorch.org/whl/cpu \
        --index-strategy unsafe-best-match torch==2.8.0+cpu torchaudio==2.8.0+cpu \
        "pyannote.audio>=4" librosa soxr soundfile
    venv/bin/python test/fixtures/generate_ttsds_wespeaker_fixture.py path/to/ttsds
"""
import importlib.util
import os
import subprocess
import sys
import tarfile
import tempfile
import types
from importlib.metadata import version
from pathlib import Path

import numpy as np

COMMIT = "8ce85ad9e1072a542dc2a6735932a991ebf6e442"
MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
MODEL_REVISION = "837717ddb9ff5507820346191109dc79c958d614"
HERE = Path(__file__).parent

# name, file rate, seconds
CLIPS = [
    ("short", 8000, 0.05),
    ("half", 44100, 0.4),
    ("one", 16000, 1.0),
    ("tiny", 22050, 0.05),
    ("odd", 22050, 1.7),
    ("long", 48000, 2.6),
]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream(clone, cache_dir):
    """The dataset module and the WeSpeaker benchmark of the clone."""
    head = subprocess.check_output(["git", "-C", clone, "rev-parse", "HEAD"], text=True)
    assert head.strip() == COMMIT, head
    source = Path(clone) / "src" / "ttsds"
    os.environ["TTSDS_CACHE_DIR"] = cache_dir
    for name in ("ttsds", "ttsds.util", "ttsds.benchmarks", "wespeaker"):
        sys.modules[name] = types.ModuleType(name)
    load("ttsds.util.cache", source / "util" / "cache.py")
    dataset = load("ttsds.util.dataset", source / "util" / "dataset.py")
    load("ttsds.util.distances", source / "util" / "distances.py")
    load("ttsds.util.parallel_distances", source / "util" / "parallel_distances.py")
    load("ttsds.benchmarks.benchmark", source / "benchmarks" / "benchmark.py")
    speaker = load("upstream_wespeaker", source / "benchmarks" / "speaker" / "wespeaker.py")

    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(MODEL, "pytorch_model.bin", revision=MODEL_REVISION)
    from_pretrained = speaker.Model.from_pretrained
    speaker.Model.from_pretrained = lambda name: from_pretrained(weights)
    return dataset, speaker.WeSpeakerBenchmark()


def main(clone):
    import librosa
    import soundfile
    import torch

    torch.set_num_threads(2)
    speech, rate = soundfile.read(HERE / "audio" / "demo" / "source.wav", dtype="float32")
    stored = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dataset_module, benchmark = upstream(clone, str(tmp / "cache"))
        (tmp / "clips").mkdir()
        start = rate  # skip the leading silence
        for name, file_rate, seconds in CLIPS:
            x = speech[start : start + int(seconds * rate)]
            if file_rate != rate:
                x = librosa.resample(x, orig_sr=rate, target_sr=file_rate)
            x = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
            soundfile.write(tmp / "clips" / f"{name}.wav", x, file_rate)
            stored[f"{name}/file"] = x
            stored[f"{name}/rate"] = np.array(file_rate)

        clips = dataset_module.DirectoryDataset(str(tmp / "clips"), name="clips")
        clips.wavs = [tmp / "clips" / f"{name}.wav" for name, _, _ in CLIPS]
        for i, (name, file_rate, _) in enumerate(CLIPS):
            x, _ = clips[i]
            stored[f"{name}/loaded"] = x
            stored[f"{name}/at_16k"] = librosa.resample(x, orig_sr=22050, target_sr=16000)
            clips.indices = np.array([i])
            stored[f"{name}/embeddings"] = benchmark._get_distribution(clips)
            clips.indices = None

        # One window of the features of pyannote, before the network.
        window = torch.from_numpy(stored["one/at_16k"])[None, None]
        stored["one/fbank"] = benchmark.model.compute_fbank(window)[0].numpy()

        # Trim of the noise loader: silence before and after noise, and all zeros.
        rng = np.random.default_rng(0)
        padded = np.concatenate(
            [np.zeros(5000), rng.uniform(-0.5, 0.5, 9000), 1e-4 * rng.uniform(-1, 1, 7000)]
        )
        trims = {"trim": padded, "zeros": np.zeros(12000)}
        with tarfile.open(tmp / "noise.tar.gz", "w:gz") as tar:
            for name, x in trims.items():
                stored[f"{name}/file"] = np.round(x * 32768).astype(np.int16)
                soundfile.write(tmp / f"{name}.wav", stored[f"{name}/file"], 22050)
                tar.add(tmp / f"{name}.wav", f"{name}.wav")
        noise = dataset_module.TarDataset(str(tmp / "noise.tar.gz"), name="noise")
        for i, name in enumerate(trims):
            stored[f"{name}/loaded"] = noise[i][0]

    packages = ("torch", "torchaudio", "pyannote.audio", "librosa", "soxr", "soundfile", "numpy")
    stored["versions"] = np.array(
        [f"ttsds {COMMIT}", f"{MODEL} {MODEL_REVISION}"] + [f"{p} {version(p)}" for p in packages]
    )
    np.savez_compressed(HERE / "ttsds_wespeaker.npz", **stored)
    for name, _, _ in CLIPS:
        print(name, stored[f"{name}/embeddings"].shape, len(stored[f"{name}/at_16k"]))
    print({name: len(stored[f"{name}/loaded"]) for name in trims})


if __name__ == "__main__":
    main(sys.argv[1])
