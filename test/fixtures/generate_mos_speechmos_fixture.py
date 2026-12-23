"""Write the P.808 values and features of the ``speechmos`` package, which runs with a
current ``librosa``, into ``mos_fixture.json`` and ``mos_resample_reference.npz``.

Run it after ``generate_mos_resample_fixture.py``, from the repository root, in an
environment of its own::

    uv venv /tmp/speechmos && uv pip install -p /tmp/speechmos/bin/python speechmos==0.0.1.1 \\
        librosa==1.0.1 onnxruntime pandas tqdm requests soundfile
    /tmp/speechmos/bin/python test/fixtures/generate_mos_speechmos_fixture.py
"""
from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
from mos_long_clip import long_clip
from speechmos import dnsmos

FIXTURES = Path(__file__).parent


def main() -> None:
    fixture = json.loads((FIXTURES / "mos_fixture.json").read_text())
    for key, entry in fixture.items():
        path = FIXTURES / "audio" / "demo" / Path(key).name if key.startswith("demo/") else FIXTURES.parent.parent / key
        audio, sr = sf.read(path, dtype="float32")
        if sr == 16000:
            entry["dnsmos_p808_speechmos"] = float(dnsmos.run(audio, sr, verbose=False)["p808_mos"])
    (FIXTURES / "mos_fixture.json").write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n")

    long = json.loads((FIXTURES / "mos_long_fixture.json").read_text())
    audio = long_clip().astype(np.float32) / 32768.0
    long["16000_speechmos"] = float(dnsmos.run(audio, 16000, verbose=False)["p808_mos"])
    (FIXTURES / "mos_long_fixture.json").write_text(json.dumps(long, indent=2, sort_keys=True) + "\n")

    stored = dict(np.load(FIXTURES / "mos_resample_reference.npz"))
    audio = stored["clip_16000"].astype(np.float32) / 32768.0
    features = dnsmos.DNSMOS.audio_melspec(None, audio=audio)
    stored["p808_features16_speechmos"] = features.astype(np.float32)
    np.savez_compressed(FIXTURES / "mos_resample_reference.npz", **stored)
    print(f"speechmos {version('speechmos')}, librosa {version('librosa')}")


if __name__ == "__main__":
    main()
