# UTMOST
<!-- agent-hint
covers: what UTMOST predicts, its range, its licence, when to use it and its call
source: speechonnxmetrics/mos/utmost.py, speechonnxmetrics/_dsp/resample.py, test/fixtures/generate_utmos_resample_fixture.py, conversion/export_utmost.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/utmost.md"
see: nisqa.md
-->

UTMOST predicts a quality MOS for emotional and expressive speech without a reference.
This page tells you where it comes from, what the library exposes and when to use it.

## History

UTMOST comes from `sarulab-speech`, the group behind UTMOS22. The paper is *UTMOST: A
Multi-Task Model for Assessing Emotional Speech Synthesis* (Park, Kim, Park, Kawamatsu,
Nakata, Saito, Fukayama and Nam, arXiv:2612.00824). The model is a fine-tuned
WavLM-Large that uses the frozen UTMOS22 score as a side feature. It learns from
listener ratings of natural and emotional TTS speech.

## What it measures

Upstream, one model predicts a quality MOS (qMOS), an emotion-similarity MOS (eMOS),
valence, arousal, dominance and a perceived emotion category. This library exposes only
qMOS. qMOS does not read the requested emotion, so the metric takes no emotion
argument. The graph averages the prediction over the model's 64 listener embeddings.

## Range and direction

The range is 1 to 5, and higher is better. `utmost` returns a float. The native rate
is 16 kHz mono, and the package resamples the input. The graph scores the central 8 s
of longer audio, as upstream does, and the whole clip when it is shorter. The package
zero-pads audio of fewer than 400 samples up to 400.

For another rate than 16 kHz, the package resamples as upstream does, with the default
arguments of `torchaudio.functional.resample` (a Hann window). The resampler changes the
score. On 7 clips, the package default `kaiser_resample` in its place moves the score by
up to 0.047 at 8 kHz, and by at most 0.014 at 22 kHz and above.

## When to use it

- Use it to rank emotional or expressive TTS systems with a predictor that learned from
  emotional-TTS ratings.
- Do not use it for commercial work. Its weights are CC BY-NC 4.0 (NonCommercial). For
  commercial use, choose UTMOS, DNSMOS or SIGMOS.
- Do not treat it as ground truth. It predicts a listening test, but it is not one.
  The model card covers English speech.
- Expect more compute than UTMOS. It runs a WavLM-Large encoder next to the UTMOS22
  network.

## In this library

The call downloads the model on the first run, so this page shows it without output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["utmost"])
```

## Further reading

Park et al., *UTMOST: A Multi-Task Model for Assessing Emotional Speech Synthesis*,
arXiv:2612.00824. The weights and the model card are `sarulab-speech/UTMOST` on Hugging
Face. [Models and licences](../models.md) gives the export details and the licence
terms.

---
[← DistillMOS](distillmos.md) · [Home](../index.md) · [NISQA →](nisqa.md)
