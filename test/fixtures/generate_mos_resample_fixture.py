"""Write the DNSMOS and SIGMOS values of ``mos_fixture.json`` with upstream's own code, and
``mos_resample_reference.npz`` with clips at several rates, upstream's resample of each,
upstream's P.808 features of the 16 kHz clip and the filterbank of the newer frequency grid.

The code is ``DNSMOS/dnsmos_local.py`` of microsoft/DNS-Challenge at commit 785ab12 and
``sigmos.py`` of microsoft/SIG-Challenge (the copy beside the model, equal to commit
bf45251), with the model files that the package pins. DNS-Challenge pins ``librosa==0.8.1``
and ``numpy==1.22.4``. It pins no ``resampy``, and an install takes 0.4.3. Its whole
``requirements.txt`` does not install (``soundfile==0.9.0`` is below what ``librosa`` 0.8.1
asks for, and ``torch==2.13.0`` conflicts with ``torchvision==0.11.1``), so the environment
here takes a later ``soundfile`` and no torch. SIG-Challenge pins nothing:
``sigmos.py`` resamples with the FFT method of ``librosa``, which is ``scipy.signal.resample``.
Run from the repository root in an environment of its own::

    uv venv -p 3.9 /tmp/mos && uv pip install -p /tmp/mos/bin/python librosa==0.8.1 \\
        resampy==0.4.3 numpy==1.22.4 numba==0.56.4 'setuptools<70' scipy==1.10.1 \\
        soundfile==0.12.1 onnxruntime==1.19.2 pandas==2.0.3 tqdm
    /tmp/mos/bin/python test/fixtures/generate_mos_resample_fixture.py

The script downloads the code and the models, and loads one model at a time. Run it again
with ``resampy==0.2.2`` in the environment for the values of that version.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from mos_long_clip import long_clip

FIXTURES = Path(__file__).parent
DEMO = FIXTURES / "audio" / "demo"
EXPORTS = "https://huggingface.co/OpenVoiceOS-Model-Exports/"
DNSMOS = EXPORTS + "dnsmos-onnx/resolve/27691a53aa069b27be6ac957013d43b3c442da9d/"
SIGMOS = EXPORTS + "sigmos-onnx/resolve/33ccd4fca5b8ffe03828530753f0b35769b8e880/"
SIGMOS_MODEL = "model-sigmos_1697718653_41d092e8-epo-200.onnx"
FILES = {
    "dnsmos_local.py": "https://raw.githubusercontent.com/microsoft/DNS-Challenge/"
    "785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/dnsmos_local.py",
    "sigmos.py": SIGMOS + "sigmos.py",
    SIGMOS_MODEL: SIGMOS + SIGMOS_MODEL,
    "model_v8.onnx": DNSMOS + "model_v8.onnx",
    "personalized.onnx": DNSMOS + "personalized/pdnsmos_sig_bak_ovr.onnx",
    "sig_bak_ovr.onnx": DNSMOS + "sig_bak_ovr.onnx",
}
#: rates of the stored clips; each model resamples the ones that are not its own
RATES = [8000, 16000, 22050, 48000]
SIGMOS_HEADS = ["COL", "DISC", "LOUD", "NOISE", "REVERB", "SIG", "OVRL"]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clip_path(key: str) -> Path:
    return DEMO / Path(key).name if key.startswith("demo/") else FIXTURES.parent.parent / key


def resample_reference() -> dict[str, np.ndarray]:
    """Half a second of speech at each rate, with noise so that it holds content up to its
    Nyquist frequency, and the upstream resample to 16 kHz (DNSMOS) and 48 kHz (SIGMOS)."""
    speech, sr = sf.read(FIXTURES / "audio" / "utmost_librispeech.wav")
    speech = speech[sr : sr + sr // 2]
    rng = np.random.RandomState(0)
    arrays = {}
    for rate in RATES:
        x = librosa.resample(speech, sr, rate) if rate != sr else speech
        x = x + 0.02 * rng.randn(x.size)
        clip = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
        arrays[f"clip_{rate}"] = clip
        x = clip.astype(np.float64) / 32768.0
        if rate != 16000:
            arrays[f"kaiser_best16_{rate}"] = librosa.resample(x, rate, 16000).astype(np.float32)
        if rate != 48000:
            arrays[f"fft48_{rate}"] = librosa.resample(x, orig_sr=rate, target_sr=48000, res_type="fft").astype(np.float32)
    return arrays


def newer_grid_filterbank() -> np.ndarray:
    """The P.808 filterbank with the FFT bins at ``k * sr / n_fft``, as librosa 0.9 and later
    place them, and as the other metrics of the package keep them."""
    old = librosa.filters.fft_frequencies
    librosa.filters.fft_frequencies = lambda sr, n_fft: np.arange(1 + n_fft // 2) * (sr / n_fft)
    try:
        return librosa.filters.mel(sr=16000, n_fft=321, n_mels=120)
    finally:
        librosa.filters.fft_frequencies = old


def triplet(got: dict) -> dict:
    return {k: float(got[k.upper()]) for k in ("bak", "ovrl", "sig")}


def dnsmos_values(dnsmos, work: Path, keys: list[str]) -> dict[str, dict]:
    """The P.835 scores of the model that is not personalized."""
    scorer = dnsmos.ComputeScore(str(work / "sig_bak_ovr.onnx"), str(work / "model_v8.onnx"))
    return {key: triplet(scorer(str(clip_path(key)), 16000, False)) for key in keys}


def long_values(dnsmos, work: Path) -> dict:
    """The values of ``dnsmos_local.py`` for the long clip at 16 kHz, and at 8 kHz made by
    taking every other sample."""
    out = {}
    for rate, samples in ((16000, long_clip()), (8000, long_clip()[::2])):
        path = work / f"long_{rate}.wav"
        sf.write(path, samples, rate, subtype="PCM_16")
        values = out[str(rate)] = {}
        for name, model, personalized in (("default", "sig_bak_ovr.onnx", False), ("personalized", "personalized.onnx", True)):
            scorer = dnsmos.ComputeScore(str(work / model), str(work / "model_v8.onnx"))
            got = scorer(str(path), 16000, personalized)
            values[name] = triplet(got)
            values["p808"] = float(got["P808_MOS"])
            del scorer
            gc.collect()
    return out


def resampy022_values() -> None:
    """With resampy 0.2.2: its resample of the clips and the DNSMOS values of the clips that
    are not at 16 kHz."""
    fixture = json.loads((FIXTURES / "mos_fixture.json").read_text())
    stored = dict(np.load(FIXTURES / "mos_resample_reference.npz"))
    for rate in RATES:
        if rate != 16000:
            x = stored[f"clip_{rate}"].astype(np.float64) / 32768.0
            stored[f"kaiser022_16_{rate}"] = librosa.resample(x, rate, 16000).astype(np.float32)
    np.savez_compressed(FIXTURES / "mos_resample_reference.npz", **stored)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("dnsmos_local.py", "model_v8.onnx", "personalized.onnx", "sig_bak_ovr.onnx"):
            urllib.request.urlretrieve(FILES[name], work / name)
        dnsmos = load("dnsmos_local", work / "dnsmos_local.py")
        scorer = dnsmos.ComputeScore(str(work / "personalized.onnx"), str(work / "model_v8.onnx"))
        for key, entry in fixture.items():
            if sf.info(str(clip_path(key))).samplerate == 16000:
                continue
            got = scorer(str(clip_path(key)), 16000, True)
            entry["dnsmos_resampy022"] = {
                "p808": float(got["P808_MOS"]),
                "personalized": triplet(got),
            }
        del scorer
        gc.collect()
        keys = [k for k, v in fixture.items() if "dnsmos_resampy022" in v]
        for key, value in dnsmos_values(dnsmos, work, keys).items():
            fixture[key]["dnsmos_resampy022"]["default"] = value
        long = json.loads((FIXTURES / "mos_long_fixture.json").read_text())
        long["8000_resampy022"] = long_values(dnsmos, work)["8000"]
    (FIXTURES / "mos_long_fixture.json").write_text(json.dumps(long, indent=2, sort_keys=True) + "\n")
    (FIXTURES / "mos_fixture.json").write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n")
    print(f"librosa {librosa.__version__}, resampy {sys.modules['resampy'].__version__}")


def two_model_values(fixture: dict, long: dict, work: Path) -> None:
    """The first release of ``dnsmos_local.py``, unchanged, on the 16 kHz clips. It does not
    resample, so it gives no reference for the other clips. It also scores the long clip."""
    base = "https://raw.githubusercontent.com/microsoft/DNS-Challenge/79c4190bf3/DNSMOS/"
    for name, save in (("dnsmos_local.py", "dnsmos_first.py"), ("sig.onnx", "sig.onnx"), ("bak_ovr.onnx", "bak_ovr.onnx")):
        urllib.request.urlretrieve(base + name, work / save)
        print(name, hashlib.sha256((work / save).read_bytes()).hexdigest())
    clips = work / "clips"
    clips.mkdir()
    keys = [k for k in fixture if sf.info(str(clip_path(k))).samplerate == 16000]
    for i, key in enumerate(keys):
        shutil.copy(clip_path(key), clips / f"{i}.wav")
    sf.write(clips / f"{len(keys)}.wav", long_clip(), 16000, subtype="PCM_16")
    load("dnsmos_first", work / "dnsmos_first.py").main(argparse.Namespace(
        sig_model_path=str(work / "sig.onnx"), bak_ovr_model_path=str(work / "bak_ovr.onnx"),
        testset_dir=str(clips), csv_path=str(work / "first.csv"), input_length=9, run_name="ref",
    ))
    with open(work / "first.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            index = int(row["filename"].split(".")[0])
            value = {"sig": float(row["SIG"]), "bak": float(row["BAK"]), "ovrl": float(row["OVR"])}
            if index < len(keys):
                fixture[keys[index]]["dnsmos_two_model"] = value
            else:
                long["16000_two_model"] = value


def main() -> None:
    fixture = json.loads((FIXTURES / "mos_fixture.json").read_text())
    arrays = resample_reference()
    arrays["mel321_grid_k_sr_over_n"] = newer_grid_filterbank()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, url in FILES.items():
            urllib.request.urlretrieve(url, work / name)
            print(name, hashlib.sha256((work / name).read_bytes()).hexdigest())

        dnsmos = load("dnsmos_local", work / "dnsmos_local.py")
        scorer = dnsmos.ComputeScore(str(work / "personalized.onnx"), str(work / "model_v8.onnx"))
        for key, entry in fixture.items():
            got = scorer(str(clip_path(key)), 16000, True)
            entry["dnsmos_p808"] = float(got["P808_MOS"])
            entry["dnsmos_personalized"] = triplet(got)
        audio = arrays["clip_16000"].astype(np.float64) / 32768.0
        arrays["p808_features16"] = scorer.audio_melspec(audio=audio).astype(np.float32)
        np.savez_compressed(FIXTURES / "mos_resample_reference.npz", **arrays)
        del scorer
        gc.collect()
        for key, value in dnsmos_values(dnsmos, work, list(fixture)).items():
            fixture[key]["dnsmos"] = value
        gc.collect()
        long = long_values(dnsmos, work)
        two_model_values(fixture, long, work)
        (FIXTURES / "mos_long_fixture.json").write_text(json.dumps(long, indent=2, sort_keys=True) + "\n")

        sigmos = load("sigmos", work / "sigmos.py").SigMOS(model_dir=str(work))
        for key, entry in fixture.items():
            audio, sr = sf.read(clip_path(key))
            # float64, as soundfile gives it and as upstream's example passes it
            got = sigmos.run(audio, sr=sr)
            entry["sigmos"] = {k[4:].lower(): float(v) for k, v in sorted(got.items())}
        # a clip at the model's own rate: no resample, so only the features are compared
        got = sigmos.run(arrays["clip_48000"].astype(np.float64) / 32768.0, sr=48000)
        arrays["sigmos48"] = np.array([got[f"MOS_{d}"] for d in SIGMOS_HEADS])
        np.savez_compressed(FIXTURES / "mos_resample_reference.npz", **arrays)

    (FIXTURES / "mos_fixture.json").write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n")
    print(f"{len(fixture)} clips, librosa {librosa.__version__}, resampy {sys.modules['resampy'].__version__}")


if __name__ == "__main__":
    import resampy

    resampy022_values() if resampy.__version__ == "0.2.2" else main()
