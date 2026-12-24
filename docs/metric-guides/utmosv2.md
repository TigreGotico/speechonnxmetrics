# UTMOSv2
<!-- agent-hint
covers: what utmosv2 and utmosv2_5fold predict, their cost, their spread over seeds and which setting to use
source: speechonnxmetrics/mos/utmosv2.py, conversion/export_utmosv2.py, test/fixtures/generate_utmosv2_fixture.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/utmosv2.md"
see: utmos.md
-->

UTMOSv2 predicts the naturalness MOS of synthetic speech without a reference. This page
tells you which setting to use, and how large a difference between two scores must be.

## History

UTMOSv2 is the system of the T05 team in the VoiceMOS Challenge 2024. Baba, Nakata, Saito
and Saruwatari describe it in *The T05 System for The VoiceMOS Challenge 2024* (IEEE SLT
2024). It joins a speech encoder (wav2vec2) with image classifiers that read mel
spectrograms. It is a different model from [UTMOS](utmos.md), and **the scores of `utmos`
and `utmosv2` are not comparable**.

## Range and direction

The range is 1 to 5, and higher is better. Both names return a float. The native rate is
16 kHz mono, and the package resamples the input as upstream does for an array.

## The settings

The model reads random crops of the clip, and upstream has five trained folds. The score is
the mean over the folds and the repetitions.

| setting | call | downloads | time for a clip, one thread |
|---|---|---|---|
| fold 0, once (the default of upstream) | `utmosv2` | 0.8 GB | about 5 s |
| fold 0, five times | `UTMOSv2(num_repetitions=5)` | 0.8 GB | about 20 s |
| five folds, five times (the paper) | `utmosv2_5fold` | 4 GB | about 3 min |

With more than one fold, one graph is in memory at a time. One graph needs about 1.8 GB of
memory.

```python
from speechonnxmetrics.mos import UTMOSv2

UTMOSv2(num_repetitions=5)("test/fixtures/audio/source.wav", None)
```

`UTMOSv2` takes `folds`, `num_repetitions`, `predict_dataset` (the data domain, `sarulab`
by default), `crop_seed` (42 by default) and `seed_per_clip` (true by default).

## A score has a spread

The crops are random. Their random state comes from `crop_seed` and the samples of the clip,
so one clip gets the same score at each run, and two clips get their own crops. A fixed seed repeats a score, but it does not make the score more exact: another
seed gives another score.

The table gives the standard deviation of the score over seeds, for two clips: a 2 s clip
and a 10 s clip. The first row has 20 seeds, and each other row has 10.

| setting | 2 s clip | 10 s clip | smallest difference that means something, for one clip |
|---|---|---|---|
| fold 0, once | 0.114 | 0.229 | about 0.3 to 0.65 |
| fold 0, five times | 0.043 | 0.072 | about 0.12 to 0.2 |
| five folds, five times | 0.015 | 0.057 | about 0.04 to 0.16 |

The last column is 2.8 times the standard deviation (two scores, 95 %, for a normal scatter).
On three other clips, fold 0 once had 0.11, 0.16 and 0.27.

The settings do not give the same mean. On these clips the folds differ by up to 0.36, so
compare only scores of the same setting.

## Which setting to use

- **To judge or compare single clips**, use `utmosv2_5fold`. If it is too slow or too large,
  use fold 0 with five repetitions.
- **To compare the means of sets of clips**, for example two TTS systems, `utmosv2` is
  enough. Each clip gets its own crops, so the spread that the crops add to a mean over `n`
  clips is about the spread of one clip divided by the root of `n`. On six 2 s clips and eight
  seeds, the spread of the mean was 0.040, and the mean spread of a clip divided by the root
  of 6 was 0.038. This does not cover the spread from the choice of the clips.
- The default is the default of upstream, so that a score of `utmosv2` means what a score
  of upstream's `predict` means.

## Differences from upstream

- Upstream draws its crops without a seed. Take `np.random.seed(s)` before upstream's
  `predict`, and `crop_seed=s, seed_per_clip=False` here. For an array or a 16 kHz file, the
  two scores then differ by less than 1e-5.
- Upstream resamples a file at another rate with librosa (`soxr_hq`), and this package does
  not. On one 48 kHz file the two scores were 3.6177 and 3.6667.
- Upstream's `predict` has a `remove_silent_section` option that is on by default, but it
  has no effect: the option is reset before the dataset reads it. This package does not
  remove silence.

## Further reading

K. Baba, W. Nakata, Y. Saito and H. Saruwatari, *The T05 System for The VoiceMOS Challenge
2024: Transfer Learning from Deep Image Classifier to Naturalness MOS Prediction of
High-Quality Synthetic Speech*, IEEE SLT 2024. [Models and licences](../models.md) gives the
export details.

---
[← UTMOS](utmos.md) · [Home](../index.md) · [DNSMOS →](dnsmos.md)
