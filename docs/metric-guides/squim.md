# SQUIM objective
<!-- agent-hint
covers: what SQUIM objective estimates, its ranges, its memory use, when to use it and its call
source: speechonnxmetrics/mos/squim.py, conversion/export_squim_objective.py, test/fixtures/generate_squim_objective_fixture.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/squim.md"
see: stoi-estoi.md
-->

SQUIM objective estimates STOI, PESQ and SI-SDR for a clip without its clean signal. This
page tells you where it comes from and when to use it.

## History

Kumar, Tan, Ni, Manocha, Zhang, Henderson and Xu describe it in *TorchAudio-SQUIM:
Reference-less Speech Quality and Intelligibility Measures in TorchAudio* (ICASSP 2023). The
intrusive measures need the clean signal, which a recording from the field does not have.
The model learned them from clean speech of the DNS Challenge 2020 that the authors mixed
with noise. This package runs `torchaudio.pipelines.SQUIM_OBJECTIVE`.

## What it measures

`squim_objective` returns a dict.

| key | estimate of | range |
|---|---|---|
| `stoi` | [STOI](stoi-estoi.md), intelligibility | 0 to 1 |
| `pesq` | wideband PESQ (ITU-T P.862.2), quality | about 1 to 4.6 |
| `si_sdr` | [SI-SDR](si_sdr-sdr-snr.md), signal fidelity | dB, with no limit |

Higher is better for each. These are estimates: they are not the value that the intrusive
measure gives.

## Length, sample rate and memory

The model reads the whole clip. A clip below 64 samples at 16 kHz is rejected. The native
rate is 16 kHz mono. For another rate, the package resamples as torchaudio does, with the
default arguments of `torchaudio.functional.resample`.

The model compares all parts of a clip with each other, so its memory grows with the square
of the length. The table gives the peak memory of a process that scores one clip on a CPU.

| clip length | peak memory |
|---|---|
| 5 s | 0.4 GiB |
| 10 s | 1.0 GiB |
| 20 s | 3.5 GiB |

Cut a long recording into parts and score each part.

## When to use it

- Use it to sort recordings of speech in noise by quality, when you have no clean signal.
- Do not expect good estimates for synthetic speech or for other damage than additive noise
  and the enhancement of it: the training data is not of that kind.
- Use the intrusive metrics when you have the clean signal.

## In this library

The call downloads the model on the first run, so this page shows it without output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["squim_objective"])
```

## Further reading

Kumar et al., [*TorchAudio-SQUIM*](https://arxiv.org/abs/2304.01448), ICASSP 2023.
[Models and licences](../models.md) gives the export details.

---
[← SIGMOS](sigmos.md) · [Home](../index.md) · [UTMOST →](utmost.md)
