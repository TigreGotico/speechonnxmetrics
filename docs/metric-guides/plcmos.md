# PLCMOS
<!-- agent-hint
covers: what PLCMOS predicts, its range, when to use it, its input limits and its call
source: speechonnxmetrics/mos/plcmos.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/plcmos.md"
see: scoreq.md
-->

PLCMOS predicts the MOS of speech that went through packet loss concealment (PLC),
without a reference. This page tells you where it comes from and when to use it.

## History

A call over a network loses packets, and a PLC algorithm fills the gaps. Microsoft made
PLCMOS to rate the result. The repository of its packet loss concealment challenges
recommends PLCMOS as an aid to development. Diener, Purin, Sootla, Saabas, Aichner and Cutler describe it in *PLCMOS: a
data-driven non-intrusive metric for the evaluation of packet loss concealment
algorithms* (Interspeech 2023). This package uses the v2 model from
[`microsoft/PLC-Challenge`](https://github.com/microsoft/PLC-Challenge), MIT licensed.

## What it measures

PLCMOS gives one score: its estimate of the listener rating of a clip with concealed
losses. The model also takes a "rater embedding", a vector of 64 numbers. The reference
script draws 15 random vectors with the seed 23 and returns the mean of the 15 scores.
This package does the same, so a clip gets the same score on each call. NumPy's global
random state does not change.

## Versions

`plcmos` is `plcmos_v2`, the model that this page describes. `plcmos_v2_val`, `plcmos_v1`,
`plcmos_v1_intrusive` and `plcmos_v0` are the other models of the repository. The last two need
a reference. Scores of two versions are not comparable.
[Model versions](../metrics.md#model-versions) lists them.

## Range and direction

The range is 1 to 5, and higher is better. `plcmos` returns a float. The native rate is
16 kHz mono, and the package resamples the input. The reference script accepts only
16 kHz, so it gives no score to compare for resampled audio.

## Input length

- A v2 model needs 7 frames. Audio shorter than 1281 samples at 16 kHz (80 ms) raises
  `ValueError`. The reference script also fails on such audio.
- The model scores the whole clip in one pass, with no windows. `plc_mos.py` sets a limit of
  768 frames for the v1 model with a reference and none for v0, v1 without a reference and v2.
  Its check never fires, and the v1 graph reads only the first 768 frames. So
  `plcmos_v1_intrusive` raises `ValueError` for a clip or a reference above 196352 samples at
  16 kHz (12.272 s).
- The versions with a reference score digital silence, and the others refuse it.
- Memory grows with the length. On a CPU, a process that scored a
  60 s clip reached about 0.5 GB, and one that scored a 300 s clip reached about 1.3 GB.

## When to use it

- Use it to compare PLC algorithms, or codecs and networks that conceal lost packets.
- Do not use it as a general quality metric. Its training data is mainly speech with
  concealed packet loss: about 431,000 votes. The authors added 16,800 votes of DNSMOS
  training data, so that the model also handles degradations that PLC does not cause
  (section 2.6 and table 1 of the paper). For noise suppression, use DNSMOS or SIGMOS.
- Compare systems on the same speech material with losses at the same positions. The
  position of a loss moves the score. The table gives the scores of `demo/source.wav`
  with 20 ms packets set to zero and no concealment. The packets have the numbers 0, 1,
  2 and so on. The intact clip scores 4.83.

| Lost | Score for each number of the first lost packet |
| :--- | :--- |
| 1 packet in 20 | 0: 4.53, 1: 4.46, 10: 3.55, 19: 4.62 |
| 1 packet in 10 | 0: 2.66, 1: 3.21, 5: 3.48, 9: 2.91 |
| 1 packet in 5 | 0: 1.70, 1: 1.91, 2: 1.75, 4: 1.72 |

## In this library

The call downloads the model on the first run, so this page shows it without output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["plcmos"])
```

For a 16 kHz file of 16-bit or 24-bit PCM, the score is equal to the score of
Microsoft's `plc_mos.py` with the same NumPy and ONNX Runtime. The example clips of
that repository give 4.497762 (clean), 4.123963 (good PLC) and 2.740758 (poor PLC).

The `speechmos` package holds the same model file. It does not seed the generator, so
its score for a clip changes from one call to the next.

## Further reading

Diener et al., *PLCMOS*, Interspeech 2023,
[arXiv:2305.15127](https://arxiv.org/abs/2305.15127). [Models and
licences](../models.md) gives the pinned URL and SHA-256.

---
[← NISQA](nisqa.md) · [Home](../index.md) · [SCOREQ →](scoreq.md)
