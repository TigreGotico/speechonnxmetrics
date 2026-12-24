# STOI and ESTOI
<!-- agent-hint
covers: what stoi and estoi measure, their range, when to use them and their call
source: speechonnxmetrics/intrusive/stoi.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/stoi-estoi.md"
see: visqol.md
-->

STOI and ESTOI estimate how intelligible a degraded clip is, compared with a clean
reference. This page covers `stoi` and `estoi`.

## Example

```python
import speechonnxmetrics as s

ref = "test/fixtures/audio/source.wav"
deg = "test/fixtures/audio/facodec_aria.wav"
print(s.score(deg, ["stoi", "estoi"], ref=ref))  # {'stoi': 0.6620030195244008, 'estoi': 0.3994431470718137}
```

## History

Taal, Hendriks, Heusdens and Jensen introduced STOI (Short-Time Objective
Intelligibility) at ICASSP 2010. The full method is in *An Algorithm for Intelligibility
Prediction of Time-Frequency Weighted Noisy Speech* (IEEE TASLP, 2011). Noise reduction
and hearing-aid research needed to predict how well listeners understand processed
speech. Older quality measures did not follow intelligibility well for noise-suppressed
speech. STOI splits the clean and the degraded speech into one-third-octave bands and
correlates their short-time envelopes.

Jensen and Taal introduced ESTOI (Extended STOI) in *An Algorithm for Predicting the
Intelligibility of Speech Masked by Modulated Noise Maskers* (IEEE/ACM TASLP, 2016).
STOI treats each band as independent, and that fails under strongly modulated noise.
ESTOI correlates full spectral envelopes over short segments.

## Range and direction

STOI is about 0 to 1. ESTOI is a correlation from -1 to 1, and is about 0 to 1 in practice. Higher is better for both. The analysis runs at 10 kHz, and the
package resamples the input. Both are intrusive, so pass `ref=`.
For another rate than 10 kHz, the package resamples as `pystoi` does, with the resampler of
Octave. An older release uses `kaiser_resample`, and its values differ. The size depends on
the noise. We measured on 6 clips with white noise at 0.1, 0.3 and 1.0 times the standard
deviation of the clip, added at the target rate or at the native rate. The difference is up to
about 0.004 for STOI and 0.012 for ESTOI at 8 kHz, and about 0.002 and 0.009 at 16 to 48 kHz.
At 10 kHz the values are equal.
`test/test_resample_upstream.py` compares both metrics with `pystoi` at 8 to 48 kHz.
`test/test_intrusive.py` compares both with a committed fixture of `pystoi` outputs.

## When to use it

- Use it for speech enhancement, noise suppression and hearing aids, when the question
  is comprehension. Use ESTOI when the noise is strongly modulated.
- Do not use STOI for quality. A clip can be intelligible and still sound robotic. The
  MOS predictors measure quality.
- It needs a clean reference aligned in time, so it does not apply to TTS without one.

## Further reading

Taal, Hendriks, Heusdens, Jensen (ICASSP 2010, IEEE TASLP 2011). Jensen and Taal
(IEEE/ACM TASLP 2016).

---
[← Audiobox-Aesthetics](audiobox-aesthetics.md) · [Home](../index.md) · [ViSQOL →](visqol.md)
