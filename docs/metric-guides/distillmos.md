# DistillMOS
<!-- agent-hint
covers: what DistillMOS predicts, its windows, its range, when to use it and its call
source: speechonnxmetrics/mos/distillmos.py, conversion/export_distillmos.py, test/fixtures/generate_distillmos_fixture.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/distillmos.md"
see: utmos.md
-->

DistillMOS predicts the quality MOS of a clip without a reference. This page tells you
where it comes from and when to use it.

## History

Stahl and Gamper of Microsoft describe it in *Distillation and Pruning for Scalable
Self-Supervised Representation-Based Speech Quality Assessment* (ICASSP 2025). A large
model on wav2vec 2.0 XLS-R features labelled unrated speech, and a small convolutional
transformer learned from those labels. The authors release it as the
[`distillmos`](https://github.com/microsoft/Distill-MOS) package.

## What it measures

It gives one estimate of the mean opinion score of the speech quality. The authors train it
on speech with noise, on speech of codecs, enhancement systems and text-to-speech systems,
and on rated datasets. They state that the training is primarily on English speech.

## Range and direction

The range is 1 to 5, and higher is better. `distillmos` returns a float.

## Length and sample rate

The model reads windows of 7.68 s. The package does what the code of the authors does. A
shorter clip is padded with zeros. A longer clip gives windows that are spaced evenly from
its start to its end, at most 1 s apart, and the score is their mean. The package runs 8
windows at a time, which bounds the memory of a long clip.

The native rate is 16 kHz mono. For another rate, the package resamples as the command line
of the authors does, with the default arguments of `torchaudio.transforms.Resample`.

## When to use it

- Use it when you need a quality MOS from a small model: it has 4 million parameters.
- Use it next to UTMOS or DNSMOS as a second opinion.
- Do not treat it as ground truth. See the golden rule in [Concepts](../concepts.md).
- Do not expect calibrated scores for other languages, or for tasks far from its training
  data.

## In this library

The call downloads the model on the first run, so this page shows it without output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["distillmos"])
```

## Further reading

Stahl and Gamper, [*Distillation and Pruning*](https://arxiv.org/abs/2502.05356), ICASSP
2025. [Models and licences](../models.md) gives the export details.

---
[← SIGMOS](sigmos.md) · [Home](../index.md) · [UTMOST →](utmost.md)
