# SCOREQ
<!-- agent-hint
covers: what SCOREQ predicts, its four metrics, their range, licence, download size and call
source: speechonnxmetrics/mos/scoreq.py, test/fixtures/generate_scoreq_fixture.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/scoreq.md"
see: nisqa.md
-->

SCOREQ rates speech quality with or without a clean reference. This page tells you where
it comes from, what the library exposes and when to use it.

## History

SCOREQ stands for Speech Contrastive Regression for Quality Assessment (Ragano,
Skoglund and Hines, NeurIPS 2024). A wav2vec 2.0 encoder learns, with a contrastive
loss, to place clips of similar listener ratings near each other. The authors publish
ONNX files on Zenodo and the `scoreq` package on PyPI.

## What it measures

| Metric | Training domain | Reference | Output |
| :--- | :--- | :--- | :--- |
| `scoreq` | natural speech | none | MOS, higher is better |
| `scoreq_synthetic` | synthetic speech | none | MOS, higher is better |
| `scoreq_ref` | natural speech | any clean speech | distance, lower is better |
| `scoreq_ref_synthetic` | synthetic speech | any clean speech | distance, lower is better |

Upstream trains the natural-speech models on NISQA TRAIN SIM and the synthetic-speech
models on the VoiceMOS 2022 train set. The files of the natural domain have `telephone`
in their names.

## Range and direction

The no-reference score is a MOS on the scale of the training ratings, 1 to 5. It is the
output of a linear layer, which does not clip it, so the registry gives no range.

The reference score is the Euclidean distance between two embeddings of 768 values and
length 1. The range is 0 to 2, and 0 means that the two embeddings are equal. The
reference does not have to hold the same words or the same speaker, so it can have
another length and another sample rate. The metric compares the two embeddings and does
not align the signals.

The native rate is 16 kHz mono, and the package resamples each input. It does not
normalise the waveform. It zero-pads each input to a multiple of 320 samples, and to 640
samples at least.

The no-reference metrics raise `SilentAudioError` for digital silence. The reference
metrics accept it, as the `scoreq` package does, and
return a distance that says nothing about quality. On the test clips, a silent clip or a
silent reference gives 1.0 to 1.3.

## Difference from the `scoreq` package

On 16 kHz input the scores equal those of `scoreq` 1.0.1 within 1e-5. For another rate,
this library uses its kaiser resampler and upstream uses the default resampler of
torchaudio, so the scores differ. The difference is largest below 16 kHz. At 8 kHz,
`scoreq` on five speech clips differed by 0.02 to 0.15 between upstream and this library.
The largest case was 2.76 upstream and 2.61 here. `scoreq` fails on 320 samples or fewer. This library
pads such a clip.

## When to use it

- For natural speech, give `scoreq_ref` the clean original of the clip when you have it.
  Upstream recommends this. When you do not have it, use other clean speech. Upstream
  evaluated no other kind of reference.
- Use the synthetic-speech models for TTS and voice conversion output.
- Do not use it for commercial work. Its weights are CC BY-NC 4.0 (NonCommercial). The
  code is MIT.
- Do not compare a distance with a MOS. They have different scales and directions.

## Length of the input

Upstream trained the models on segments of up to 4 s and evaluated them on segments of up
to 15 s. Upstream recommends that you trim a longer recording to 10 to 15 s, because a
long input can also use all the memory. The package does not trim.

## In this library

Each metric downloads its own file of 378 MB from Zenodo on the first call. The four
files use 1.5 GB. The package checks each file against a pinned SHA-256. The call
downloads the model, so this page shows it without output:

```python
import speechonnxmetrics as s

clip = "test/fixtures/audio/demo/bicodec__aria.wav"
clean = "test/fixtures/audio/demo/reference_sonia.wav"
s.score(clip, ["scoreq", "scoreq_synthetic"])
s.score(clip, ["scoreq_ref", "scoreq_ref_synthetic"], ref=clean)
```

## Further reading

Ragano, Skoglund and Hines, *SCOREQ: Speech Quality Assessment with Contrastive
Regression*, NeurIPS 2024. The code is
[`alessandroragano/scoreq`](https://github.com/alessandroragano/scoreq), and the files
are on [Zenodo](https://zenodo.org/records/15739280).
[Models and licences](../models.md) gives the checksums and the licence terms.

---
[← PLCMOS](plcmos.md) · [Home](../index.md) · [STOI and ESTOI →](stoi-estoi.md)
