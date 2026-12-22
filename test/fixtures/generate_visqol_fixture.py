"""One-off generator for test/fixtures/visqol_fixture.json — not part of the test suite.

The per-band features and the exponential and SVR scores come from the unmodified C++ code
of google/visqol, through ``visqol_reference.cc``, which tells how to build it. The lattice
scores come from the TensorFlow Lite model of the same commit, run by its own runtime on
those features. Run it with an environment that has numpy and ai-edge-litert:

    python test/fixtures/generate_visqol_fixture.py <visqol_reference binary> <visqol checkout>
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, str(Path(__file__).parents[1]))
from visqol_cases import cases  # noqa: E402

OUT = Path(__file__).parent / "visqol_fixture.json"
LATTICE = "model/lattice_tcditugenmeetpackhref_ls2_nl60_lr12_bs2048_learn.005_ep2400_train1_7_raw.tflite"
INPUTS = {"fvnsim": "fvnsim", "fvnsim10": "fvnsim10_", "fstdnsim": "fstdnsim", "fvdegenergy": "fvdegenergy"}


def lattice_mos(features: dict, interpreter: Interpreter) -> float:
    if features["vnsim"] < 0.15:  # Visqol::AlterForSimilarityExtremes
        return 1.0
    predict = interpreter.get_signature_runner("predict")
    inputs = {f"{INPUTS[k]}{band}": np.float32([v]) for k in INPUTS for band, v in enumerate(features[k])}
    return float(predict(tau=np.float32([0.5]), **inputs)["predictions"].item())


def main(binary: str, checkout: str) -> None:
    pairs = cases()
    with tempfile.TemporaryDirectory() as tmp:
        lines = []
        for name, (mode, sr, ref, deg) in pairs.items():
            paths = [Path(tmp) / f"{name}.{side}" for side in ("ref", "deg")]
            for path, signal in zip(paths, (ref, deg)):
                signal.astype(np.float64).tofile(path)
            lines.append(f"{mode} {sr} {paths[0]} {paths[1]}\n")
        run = subprocess.run(
            [binary, f"{checkout}/model/libsvm_nu_svr_model.txt"],
            input="".join(lines), stdout=subprocess.PIPE, text=True, check=True,
        )
    interpreter = Interpreter(f"{checkout}/{LATTICE}", num_threads=1)
    results = {}
    for name, line in zip(pairs, run.stdout.splitlines(), strict=True):
        result = json.loads(line)
        if "error" not in result and pairs[name][0] == "speech":
            result["lattice_mos"] = lattice_mos(result, interpreter)
        results[name] = result
    OUT.write_text(json.dumps(results, indent=None, separators=(", ", ": ")).replace("}, ", "},\n") + "\n")
    print(f"scored {len(pairs)} pairs, wrote {len(results)} to {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
