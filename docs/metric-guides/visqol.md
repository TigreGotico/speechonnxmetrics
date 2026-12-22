# ViSQOL
<!-- agent-hint
covers: what visqol_speech and visqol_audio measure, their range, mappings, limits, speed and parity with google/visqol
source: speechonnxmetrics/intrusive/visqol.py, speechonnxmetrics/_dsp/gammatone.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/visqol.md"
see: si_sdr-sdr-snr.md
-->

ViSQOL (Virtual Speech Quality Objective Listener) compares a degraded clip with a clean
reference and predicts a mean opinion score. `visqol_speech` is for speech and
`visqol_audio` is for music and general audio.

## Example

```python
import speechonnxmetrics as s

ref = "test/fixtures/audio/source.wav"
deg = "test/fixtures/audio/bicodec_aria.wav"
print(round(s.score(deg, ["visqol_speech"], ref=ref)["visqol_speech"], 3))  # 2.447
print(round(s.score(ref, ["visqol_speech"], ref=ref)["visqol_speech"], 3))  # 4.542
```

The second line scores the reference against itself. The default mapping does not give 5
to identical speech.

## History

Hines, Skoglund, Kokaram and Harte described ViSQOL in *ViSQOL: an objective speech
quality model* (EURASIP JASMP, 2015). *ViSQOL v3: An Open Source Production Ready
Objective Speech and Audio Metric* (Chinen et al., QoMEX 2020) presents the open source
library of Google, `google/visqol`. This package has a numpy port of its version 3.3.3.

## How it works

1. The degraded signal is aligned to the reference and gets the same level.
2. A gammatone filterbank makes a spectrogram of each signal, with 21 bands in speech
   mode and 32 bands in audio mode.
3. The reference is cut into patches: 0.4 s in speech mode, 0.6 s in audio mode. Speech
   mode keeps only the patches with voice activity.
4. For each patch, a search over 60 patches on each side finds the most similar degraded
   patch. The two are then aligned again to the sample.
5. NSIM, the neurogram similarity index, compares each pair in each band.
6. A mapping changes the band similarities into a score.

Speech mode has two mappings. `"lattice"` is the default of ViSQOL 3.3. `"exponential"`
is an older fit that reads only the mean similarity and gives 5 to identical signals. Call
the function to select one:

```python
from speechonnxmetrics.intrusive import visqol_speech

print(round(visqol_speech(deg, 0, ref=ref, mapping="exponential"), 3))  # 3.745
```

The two mappings give different scores for the same clip. Do not compare a score of one
mapping with a score of the other. Audio mode has one mapping, a support vector regression.

## Range and direction

The scores are 1 to 5 and higher is better. Identical clips get at most about 4.73 in audio
mode, and about 4.4 to 4.5 with the lattice mapping. A clip with a mean similarity below
0.15 gets 1. Both metrics are intrusive, so pass `ref=`.

## When to use it

- Use it for codecs, vocoders and transmission, when you have the original clip.
- Use `visqol_audio` for music. It reads the full band up to 24 kHz.
- It tolerates a constant delay, a level difference and small timing shifts. SI-SDR does
  not.
- Do not use it for TTS without a recording of the same take. Two takes of one sentence
  are not a degraded pair.

## Limits

- **Sample rate.** The package resamples both clips to 16 kHz for speech and 48 kHz for
  audio. The upstream program does not resample. On the 48 kHz speech pair of the upstream
  conformance test, the score at 16 kHz is 3.321, and upstream gives 3.313 at 48 kHz. The resampler also
  attenuates the band just below 8 kHz: a round trip from 16 kHz to 48 kHz and back moved
  the test clips by up to 0.06. Compare scores only between clips of one source rate.
- **Short clips.** The reference must be at least 0.64 s in speech mode and 0.96 s in audio
  mode. Upstream refuses the same lengths. A shorter reference raises
  `IntrusiveMetricError`. Upstream recommends 3 to 10 s with little silence.
- **Low bit rates.** Upstream trained audio mode on codecs of 24 kbps and above. A lower rate
  can give a poor prediction.
- **Different lengths.** The clips are not cut to the same length. A difference above 1 s
  gives a warning, and a ratio above 2 raises `IntrusiveMetricError`.
- **Long delays.** A delay above half of the reference counts as no delay.
- **Silence.** A silent reference raises `IntrusiveMetricError`, where upstream gives a
  score. A silent degraded clip gets 1.

## Parity

`test/test_visqol.py` compares the port with a committed fixture. The unmodified C++ code
of `google/visqol` made it from 35 signal pairs, 20 in speech mode and 15 in audio mode.
The band features agree to 2e-11, and the exponential and audio scores to 3e-13. The lattice
scores agree to 8e-5: TensorFlow Lite adds 4096 terms in single precision, and this package
uses double precision.

## Speed

One second of audio takes about 0.07 s of processor time in speech mode and 0.26 s in audio
mode, on one core of a loaded laptop.

## Further reading

Hines, Skoglund, Kokaram, Harte (EURASIP JASMP 2015). Chinen, Lim, Skoglund, Gureev,
O'Gorman, Hines (QoMEX 2020). The model files are in the package under the Apache License
2.0, see [Models and licences](../models.md).

---
[← STOI and ESTOI](stoi-estoi.md) · [Home](../index.md) · [SI-SDR, SDR and SNR →](si_sdr-sdr-snr.md)
