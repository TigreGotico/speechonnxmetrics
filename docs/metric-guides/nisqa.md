# NISQA
<!-- agent-hint
covers: what nisqa predicts, its range, its licence, when to use it and its call
source: speechonnxmetrics/mos/nisqa.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/nisqa.md"
see: plcmos.md
-->

NISQA predicts the overall quality of a clip and four quality dimensions, without a
reference. Its weights forbid commercial use.

## History

Gabriel Mittag and colleagues at the TU Berlin Quality and Usability Lab made NISQA.
They describe it in *NISQA: A Deep CNN-Self-Attention Model for Multidimensional Speech
Quality Prediction with Crowdsourced Datasets* (Mittag, Naderi, Chehadi and Möller,
Interspeech 2021). One overall MOS does not show why the quality is low. So NISQA also
predicts noisiness, coloration, discontinuity and loudness. Its training data is large
crowdsourced sets of telephone and network degradations. This package uses NISQA-v2.

## Versions

Upstream publishes three models. `nisqa` and `nisqa_dim` are the five-score model that this
page describes. `nisqa_mos_only` gives the overall quality alone. `nisqa_tts` rates the
naturalness of synthetic speech: use it for a text-to-speech or voice conversion system. Upstream
trained it for that, and the other two for transmitted speech. Scores of two versions are not
comparable. [Model versions](../metrics.md#model-versions) lists them.

Upstream's default setting refuses a clip above about 52 s (`dim`, `mos_only`) or 60 s (`tts`).
This package scores it, and the score equals that of upstream with `ms_max_segments` raised. The
clips of the [NISQA Corpus](https://github.com/gabrielmittag/NISQA/wiki/NISQA-Corpus), part of the
training data of NISQA v2, are 6 to 12 s long. A score of a long clip is outside what the model
saw.

## Range and direction

The nominal scale of each score is 1 to 5, and higher is better. The model does not
limit its output to that scale, and this library does not clamp it. The table gives the
values on three groups of inputs:

- the test clips of this package;
- degraded copies of the clips: added white noise, heavy clipping, low level, a 4 kHz band
  limit, and a sample rate of 8 kHz;
- two signals without speech: white noise and a square wave.

| score | lowest | highest |
| :--- | ---: | ---: |
| `nisqa.mos` | 0.57 | 5.03 |
| `nisqa.noi` | 0.87 | 4.65 |
| `nisqa.dis` | 1.59 | 4.93 |
| `nisqa.col` | 0.78 | 4.60 |
| `nisqa.loud` | 1.05 | 4.75 |

These are measured values, not limits. The result flattens to `nisqa.mos`,
`nisqa.noi`, `nisqa.dis`, `nisqa.col` and `nisqa.loud`. The output order follows the
upstream code. The upstream class docstring puts coloration before discontinuity, and
it is wrong.

NISQA does not resample. It takes its mel hop and window from the sample rate of the
file, as the reference does. It pools mel patches of 15 frames inside the graph, so it
rejects audio shorter than 15 mel frames.

## When to use it

- Use it for communication quality with a breakdown by dimension, next to DNSMOS. It
  gives a second MOS from an independent model.
- Do not use it for commercial work. Its weights are CC BY-NC-SA 4.0 (NonCommercial),
  and its code is MIT. For commercial use, choose UTMOS, DNSMOS or SIGMOS.
- Do not use it on very short clips, because of the 15-frame floor.

## In this library

The call downloads the model on the first run, so this page shows it without output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["nisqa"])
```

## Further reading

Mittag, Naderi, Chehadi, Möller, *NISQA*, Interspeech 2021. [Models and
licences](../models.md) gives the licence terms.

---
[← UTMOST](utmost.md) · [Home](../index.md) · [PLCMOS →](plcmos.md)
