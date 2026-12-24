# DNSMOS Pro
<!-- agent-hint
covers: what DNSMOS Pro predicts, its three models, the 10 s option, other sample rates and its call
source: speechonnxmetrics/mos/dnsmos_pro.py, conversion/export_dnsmos_pro.py, test/fixtures/generate_dnsmos_pro_fixture.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/dnsmos-pro.md"
see: dnsmos.md
-->

DNSMOS Pro predicts the MOS of a clip without a reference, as a mean and a variance. This
page tells you where it comes from and when to use it.

## History

Cumlin, Liang, Ungureanu, Reddy, Schüldt and Chatterjee describe it in *DNSMOS Pro: A
Reduced-Size DNN for Probabilistic MOS of Speech* (Interspeech 2024). It takes the design
of DNSMOS, removes most of the parameters, and predicts the spread of the listener ratings
together with their mean. The authors release
[three models](https://github.com/fcumlin/DNSMOSPro), each trained on one dataset.

## What it measures

| metric | training data | content of the training data |
|---|---|---|
| `dnsmos_pro`, `dnsmos_pro_nisqa` | NISQA simulated | speech with simulated noise, low-pass filtering and codec artifacts |
| `dnsmos_pro_bvcc` | BVCC (VoiceMOS Challenge 2022) | synthetic speech of TTS and voice conversion systems |
| `dnsmos_pro_vcc2018` | VCC2018 | converted speech of voice conversion systems |

`dnsmos_pro` is the NISQA model, which the inference example of the authors loads.

## Range and direction

Each metric returns a dict. `mos` is the mean on the 1 to 5 scale, and higher is better.
The model computes `mos` as twice its output plus 3 and nothing limits it, so a value can
lie outside 1 to 5. `var` is the variance of the predicted MOS. A large `var` means that
the model expects the ratings to differ.

Do not compare the numbers of two versions: their listeners and their data differ.

## Length

The model reads the whole clip and keeps the largest value of each feature over time. A
clip below 320 samples at 16 kHz is rejected.

The authors train and evaluate with each clip repeated or cut to its first 10 s, and the
published figures use that rule. Their inference example scores the whole clip, and that
is the default here. `crop_10s=True` gives the rule of the paper. The cut always starts at
the first sample, so the score is deterministic.

```python
from speechonnxmetrics.mos import DNSMOSPro

paper = DNSMOSPro(version="bvcc", crop_10s=True)
```

## Other sample rates

The native rate is 16 kHz mono. At 16 kHz the scores agree with the code of the authors. For
other rates they differ from it by up to 0.16 MOS, because the resampler is not the same.
Their data code resamples with `librosa` and `soxr_hq`. This package has no `soxr`. It uses
`kaiser_best_022_resample`, the resampler of `resampy` 0.2.2, which of its five resamplers
comes closest.

The table gives the largest difference from the score with `soxr_hq`. It is from two clips of
2 s, with and without added noise, and the three models.

| clip rate | largest difference of `mos`, clean | with noise | largest difference of `var` |
|---|---|---|---|
| 8 kHz | 0.04 | 0.09 | 0.031 |
| 22.05 kHz | 0.15 | 0.09 | 0.032 |
| 24 kHz | 0.16 | 0.10 | 0.029 |
| 48 kHz | 0.12 | 0.08 | 0.034 |

The model is sensitive to the resampling filter near 8 kHz. To compare with published
figures, give it 16 kHz audio that `soxr_hq` made.

Scores of 8 kHz material depend on differences that you cannot hear. The likely cause is the
front end: it takes the logarithm of each spectral magnitude, and the band above 4 kHz of such
material is almost empty. Do not compare these scores with scores from other tools. Compare
only clips that have one source rate.

## When to use it

- Use it when you need a fast estimate on a small device: each model has 74 thousand
  parameters.
- Use `var` to find clips on which the model is not sure.
- Choose the version whose training data is like your audio.
- Do not treat it as ground truth. See the golden rule in [Concepts](../concepts.md).

## In this library

The call downloads the model on the first run, so this page shows it without output:

```python
import speechonnxmetrics as s

s.score("test/fixtures/audio/source.wav", ["dnsmos_pro", "dnsmos_pro_bvcc"])
```

## Further reading

Cumlin et al., [*DNSMOS Pro*](https://www.isca-archive.org/interspeech_2024/cumlin24_interspeech.html),
Interspeech 2024. [Models and licences](../models.md) gives the export details.

---
[← DNSMOS](dnsmos.md) · [Home](../index.md) · [SIGMOS →](sigmos.md)
