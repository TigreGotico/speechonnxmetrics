# TTSDS2

TTSDS2 (Text-to-Speech Distribution Score) scores a set of synthetic clips, not one
clip. For each feature it compares the distribution of the feature over the set with
the distribution over sets of real speech and over sets of noise.

`speechonnxmetrics.ttsds` computes the distances and the scores from feature values
that you give. It does not compute features from audio, and `list_metrics()` has no
`ttsds` entry.

## Score a set

`score_sets(test, references, noise)` takes a mapping from feature name to
distribution for the set under test, and the same kind of mapping for each reference
set and each noise set. The features `pitch`, `hubert_token_sr` and `allosaurus_sr` take a 1-D
array. Each other feature takes a 2-D array or its statistics. `score_sets` raises
`ValueError` for another kind. A distribution is one of these:

| Value | Meaning | Distance |
| :--- | :--- | :--- |
| 1-D array | one value for each clip or window | 2-Wasserstein distance |
| 2-D array `(rows, dimensions)` | embeddings or frames of all clips | squared Fréchet distance |
| `(mean, covariance)` tuple | the statistics of a 2-D array | squared Fréchet distance |

This example uses random values in place of features:

```python
import numpy as np

from speechonnxmetrics.ttsds import FEATURES, score_sets

rng = np.random.default_rng(0)


def features(mean):
    one_dimensional = {"pitch", "hubert_token_sr", "allosaurus_sr"}
    return {
        name: rng.normal(mean, 1, 50 if name in one_dimensional else (50, 4))
        for name in FEATURES
    }


result = score_sets(
    features(0.1),
    references={"real": features(0.0)},
    noise={"zeros": features(5.0), "ones": features(8.0)},
)
print(sorted(result.factors))  # ['generic', 'intelligibility', 'prosody', 'speaker']
print(result.total > 90)  # True
print(result.features["pitch"].noise)  # zeros
```

A feature score is `100 * noise / (noise + reference)`. `noise` is the distance to the
closest noise set and `reference` is the distance to the closest reference set.

Upstream uses four noise sets, from the dataset
[`ttsds/noise-reference`](https://huggingface.co/datasets/ttsds/noise-reference):
`noise_all_ones`, `noise_all_zeros`, `noise_normal_distribution` and
`noise_uniform_distribution`. To get the scores of upstream, give the features of these
four sets as `noise`. A total that you get with other noise sets is not comparable with
TTSDS2.

## Features and factors

| Factor | Feature names |
| :--- | :--- |
| `generic` | `hubert`, `wav2vec2`, `wavlm` |
| `speaker` | `wespeaker`, `dvector` |
| `prosody` | `pitch`, `mpm`, `hubert_token_sr`, `allosaurus_sr` |
| `intelligibility` | `wav2vec2_activations`, `whisper_activations` |

A factor score is the mean of its feature scores. The total gives each factor a weight
of 0.25. `result.factors` holds a factor only when each of its features has a score,
and `result.total` is `None` unless it holds all four.

## Differences from upstream and behaviour kept from it

The reference is the code of [TTSDS](https://github.com/ttsds/ttsds) 2.1.3, commit
`8ce85ad9e1072a542dc2a6735932a991ebf6e442`, not the paper.

Differences:

* Upstream gives a factor and a total also when features are absent or NaN. This
  package does not.
* Upstream reads reference files in the order of the file system.
  `reference_clips` sorts them.
* A 2-D set of one row raises `ValueError`. Upstream does so with `numpy` 2.2 or later, and
  returns a number without a meaning for two such sets with an older `numpy`.
* Upstream has an environment factor with a weight of 0. This package has none.
* Upstream adds `1e-6` to the covariance diagonals when the matrix square root of
  `scipy` is not finite. This package uses an eigendecomposition, which is finite for
  finite input, and has no such step.

Behaviour of upstream that changes scores and that this package keeps:

* The two distances are on different scales. The 1-D distance is a root, and the
  Fréchet distance is a square.
* For 1-D features of different sizes, the larger sample is cut at random (seed 0) to
  the size of the smaller one.
* The Fréchet distance is not clipped at zero. Round-off can make it a small negative
  number.
* When the reference distance and the noise distance are both zero, a 1-D feature
  scores NaN and a 2-D feature raises `ZeroDivisionError`.
* A NaN or infinite value in a 2-D feature raises `ValueError`. In a 1-D feature it gives
  a NaN distance, unless the random cut removes that value. The closest set is then the
  first set if its distance is NaN, and a later NaN distance is ignored.
* The first reference set is cut to 100 clips. Upstream makes this cut by accident,
  when it samples that set for the HuBERT speaking rate. Upstream keeps the cluster set in a
  mutable default argument, so only the first `BenchmarkSuite` in a process cuts its
  reference set, and a second one uses the clusters of the first one again.

## The first reference set

Before you compute features, pass the clips of the first reference set through
`reference_clips`. It sorts them and gives the 100 clips that upstream uses, in the
order that upstream uses. `reference_clips(clips, all_clips=True)` gives all clips.

```python
from speechonnxmetrics.ttsds import reference_clips

clips = [f"{i:03}.wav" for i in range(250)]
print(len(reference_clips(clips)))  # 100
print(max(reference_clips(clips)))  # 099.wav
print(len(reference_clips(clips, all_clips=True)))  # 250
```

## Licence

The code of `speechonnxmetrics.ttsds` is a port of
[TTSDS](https://github.com/ttsds/ttsds) by Christoph Minixhofer. TTSDS declares the
MIT licence in its `pyproject.toml` and README. The package holds the copyright line and the
licence text in `speechonnxmetrics/data/ttsds_LICENSE.txt`.
