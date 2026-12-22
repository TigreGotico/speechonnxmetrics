# Audiobox-Aesthetics
<!-- agent-hint
covers: what Audiobox-Aesthetics predicts, its range and direction, its windows, its licence, when to use it and its call
source: speechonnxmetrics/mos/audiobox_aesthetics.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/audiobox-aesthetics.md"
see: stoi-estoi.md
-->

Audiobox-Aesthetics predicts how listeners rate the aesthetics of a clip on four axes,
without a reference. The scores are not a MOS, and they measure neither intelligibility
nor similarity.

## History

One MOS mixes several opinions: the recording, the performance and the taste of the
listener. Researchers at Meta split the rating into four axes and trained a predictor on
about 97,000 clips of speech, music and sound effects, in *Meta Audiobox Aesthetics:
Unified Automatic Quality Assessment for Speech, Music, and Sound*
([arXiv:2502.05139](https://arxiv.org/abs/2502.05139)). The model is a WavLM encoder with
one small network for each axis.

## What it measures

| key | axis | question to the raters |
| :--- | :--- | :--- |
| `audiobox_aesthetics.ce` | Content enjoyment | How much do you enjoy the clip? Emotion, skill and expression count |
| `audiobox_aesthetics.cu` | Content usefulness | How likely is the clip as source material for content creation? |
| `audiobox_aesthetics.pc` | Production complexity | How many audio components does the scene have? |
| `audiobox_aesthetics.pq` | Production quality | How good are clarity, fidelity, dynamics, frequencies and spatialization? |

## Range and direction

Raters used a scale of 1 to 10. The model does not limit its output to that scale, and
this library does not clamp it.

For `ce`, `cu` and `pq`, higher is better. The registry has one direction for each metric,
so it gives "higher is better" for all four. A higher `pc` means a more complex scene, and
not a better one: a clean recording of one voice has a low `pc`.

## Input

The model takes 16 kHz mono. The package averages the channels and resamples the input.
It then cuts windows of 10 s without overlap. Zeros fill the last window, and a mask hides
them from the model. The score is the mean over the windows, weighted by the real samples
in each. This is the procedure of Meta's package. Audio shorter than 10 s is one masked
window.

Digital silence raises `SilentAudioError`, as for each no-reference metric of this
package. Meta's package returns scores for silence.

The windows run one at a time, so the memory grows little with the length. A process that
scores one clip on the CPU needs about 0.9 GB at the peak for one window and 1.1 GB for
three windows. The model holds most of it, and the peak depends on the machine: plan for
1.2 GB.

## Agreement with Meta's package

For 16 kHz audio the scores agree with Meta's package to 2e-5. The check covers speech from
30 ms to 25 s, stereo, noise and a low level.

At other sample rates the scores differ by up to 0.23 on speech and 0.27 on white noise in
the check, because the resamplers differ. Meta's package uses the default resampler of torchaudio, and
this package uses its own sharper filter for all metrics. With the audio that
torchaudio resamples as the input, the scores agree to 2e-5.

## When to use it

- Use it to rank generators of speech, music or sound, and to filter a corpus.
- Use it on music and sound effects. The MOS predictors of this package rate speech.
- Do not compare its scores with a MOS. The scale and the questions are different.
- Do not use it for intelligibility or for speaker similarity. Use
  [STOI](stoi-estoi.md) or [speaker similarity](speaker-similarity.md).

## Licence and attribution

The model is "Audiobox-Aesthetics" by Meta (Andros Tjandra and colleagues), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Commercial use is permitted. If
you redistribute the weights, name the authors, link the licence and state your changes.
[Models and licences](../models.md#audiobox-aesthetics) gives the text and the source of the ONNX file.

## In this library

The call downloads a model of 416 MB on the first run, so this page shows it without
output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["audiobox_aesthetics"])
```

---
[← PLCMOS](plcmos.md) · [Home](../index.md) · [STOI and ESTOI →](stoi-estoi.md)
