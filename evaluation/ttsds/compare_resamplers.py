"""Measure the WeSpeaker feature of TTSDS2 under another resampler than upstream's.

Upstream resamples with soxr HQ. This script computes the feature with soxr HQ and
with the resampler that ``--resample`` names, and prints the difference of the
embeddings and of the feature score. It needs ``librosa`` and ``soxr``, which the
package does not depend on::

    PYTHONPATH=. python evaluation/ttsds/compare_resamplers.py \
        --resample kaiser_best_022_resample --reference DIR --test DIR
"""
import argparse
from pathlib import Path

import librosa
import numpy as np

from speechonnxmetrics import ttsds, ttsds_features
from speechonnxmetrics._dsp import resample as resamplers


def soxr_hq(x, orig_sr, new_sr):
    return librosa.resample(x, orig_sr=orig_sr, target_sr=new_sr)


def embeddings(resample, folders):
    feature = ttsds_features.WeSpeaker(resample=resample)
    sets = {
        name: feature(ttsds_features.load_clip(f, resample=resample) for f in files)
        for name, files in folders.items()
    }
    for name in ttsds_features.NOISE_SETS:
        sets[name] = feature(ttsds_features.load_noise_clips(name, resample=resample))
    return sets


def score(sets):
    result = ttsds.score_sets(
        {"wespeaker": sets["test"]},
        {"reference": {"wespeaker": sets["reference"]}},
        {name: {"wespeaker": sets[name]} for name in ttsds_features.NOISE_SETS},
    )
    return result.features["wespeaker"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resample", default="soxr_hq_resample", help="a preset of _dsp.resample")
    parser.add_argument("--reference", type=Path, required=True, help="folder of real speech")
    parser.add_argument("--test", type=Path, required=True, help="folder of synthetic speech")
    parser.add_argument("--clips", type=int, help="use the first CLIPS files of each folder")
    args = parser.parse_args()

    folders = {
        name: sorted(folder.rglob("*.wav"))[: args.clips]
        for name, folder in (("reference", args.reference), ("test", args.test))
    }
    upstream = embeddings(soxr_hq, folders)
    other = embeddings(getattr(resamplers, args.resample), folders)

    for name, a in upstream.items():
        b = other[name]
        line = f"{name}: {len(folders.get(name, []))} files, {len(a)} windows, {len(b)} with "
        line += args.resample
        if len(a) == len(b):
            cosine = np.sum(a * b, axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
            line += f", cosine min {cosine.min():.6f} mean {cosine.mean():.6f}"
        print(f"{line}, Fréchet distance {ttsds.frechet_distance(a, b):.6g}")
    for label, sets in (("soxr HQ", upstream), (args.resample, other)):
        print(label, score(sets))


if __name__ == "__main__":
    main()
