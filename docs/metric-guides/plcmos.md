# PLCMOS
<!-- agent-hint
covers: what PLCMOS predicts, its range, when to use it, its input limits and its call
source: speechonnxmetrics/mos/plcmos.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/plcmos.md"
see: stoi-estoi.md
-->

PLCMOS predicts the MOS of speech that went through packet loss concealment (PLC),
without a reference. This page tells you where it comes from and when to use it.

## History

A call over a network loses packets, and a PLC algorithm fills the gaps. Microsoft made
PLCMOS to rate the result, and uses it in its audio deep packet loss concealment
challenges. Diener, Purin, Sootla, Saabas, Aichner and Cutler describe it in *PLCMOS: a
data-driven non-intrusive metric for the evaluation of packet loss concealment
algorithms* (Interspeech 2023). This package uses the v2 model from
[`microsoft/PLC-Challenge`](https://github.com/microsoft/PLC-Challenge), MIT licensed.

## What it measures

PLCMOS gives one score: its estimate of the listener rating of a clip with concealed
losses. The model also takes a "rater embedding", a vector of 64 numbers. The reference
script draws 15 random vectors with the seed 23 and returns the mean of the 15 scores.
This package does the same, so a clip gets the same score on each call. NumPy's global
random state does not change.

## Range and direction

The range is 1 to 5, and higher is better. `plcmos` returns a float. The native rate is
16 kHz mono, and the package resamples the input. The reference script accepts only
16 kHz, so it gives no score to compare for resampled audio.

## Input length

- The model needs 7 frames. Audio shorter than 1281 samples at 16 kHz (80 ms) raises
  `ValueError`. The reference script also fails on such audio.
- The model scores the whole clip in one pass, with no windows and no length limit, as
  the reference does. Memory grows with the length. On a CPU, a process that scored a
  60 s clip reached about 0.5 GB, and one that scored a 300 s clip reached about 1.3 GB.

## When to use it

- Use it to compare PLC algorithms, or codecs and networks that conceal lost packets.
- Do not use it as a general quality metric. Its training data is speech with concealed
  packet loss. For noise suppression, use DNSMOS or SIGMOS.
- Compare scores of the same speech material. On the clip `demo/source.wav`, the score
  is 4.83 for the intact clip. With 20 ms packets set to zero and no concealment, it is
  3.55 for 1 packet in 20, 3.48 for 1 in 10 and 1.75 for 1 in 5.

## In this library

The call downloads the model on the first run, so this page shows it without output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["plcmos"])
```

The scores are equal to the scores of Microsoft's `plc_mos.py`. The example clips of
that repository give 4.497762 (clean), 4.123963 (good PLC) and 2.740758 (poor PLC).

The `speechmos` package holds the same model file. It does not seed the generator, so
its score for a clip changes from one call to the next.

## Further reading

Diener et al., *PLCMOS*, Interspeech 2023,
[arXiv:2305.15127](https://arxiv.org/abs/2305.15127). [Models and
licences](../models.md) gives the pinned URL and SHA-256.

---
[← NISQA](nisqa.md) · [Home](../index.md) · [STOI and ESTOI →](stoi-estoi.md)
