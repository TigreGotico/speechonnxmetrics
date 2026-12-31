# Metrics reference
<!-- agent-hint
covers: each metric family, its range, direction, sample rate, reference need and paper
source: speechonnxmetrics/registry.py, speechonnxmetrics/mos/, speechonnxmetrics/intrusive/, speechonnxmetrics/asr/, speechonnxmetrics/speaker/
generated: no
verify: python -m pytest -q test/test_docs.py -k "docs/metrics.md"
see: lect-fidelity.md
-->

This page is the lookup table for each metric, grouped by family. The
[metric guides](metric-guides/README.md) explain the history and use of each metric.
`speechonnxmetrics.list_metrics()` prints the registered set. The ranges and
directions in the tables match the registry (`RegistryEntry.range` and
`RegistryEntry.higher_is_better`). Each entry also has the licence of its model in
`license`, and `commercial_use` says whether that licence permits commercial use. See
[models.md](models.md#licence-at-a-glance).

`score()` and `score_batch()` dispatch only `kind="audio"` metrics. `kind="text"`
metrics (WER/CER/MER/WIL/WIP) compare strings and are called from
`speechonnxmetrics.asr` directly.

## No-reference MOS

Guides: [utmos](metric-guides/utmos.md) · [dnsmos + dnsmos_p808](metric-guides/dnsmos.md) · [sigmos](metric-guides/sigmos.md) · [utmost](metric-guides/utmost.md) · [nisqa](metric-guides/nisqa.md) · [plcmos](metric-guides/plcmos.md) · [audiobox_aesthetics](metric-guides/audiobox-aesthetics.md).

Neural predictors of listener ratings. No reference signal is needed, except for `plcmos_v0` and
`plcmos_v1_intrusive`. Each downloads an
ONNX model on first call (`requires_download=True`) and caches it. All but `audiobox_aesthetics` use the 1-5 MOS
scale, and higher is better. The package does not clamp a score, so a model that does not
limit its output can give a value outside this scale.
[NISQA](metric-guides/nisqa.md#range-and-direction) and the P.835 scores of
[DNSMOS](metric-guides/dnsmos.md#range-and-direction) do so on some clips, and this is not a
program error. `range` in the registry is the nominal scale, not a limit to validate a score
with. It is 1 to 5 for each MOS metric of this section except `dnsmos_two_model`, which has
`None`: no range is given.

The base class converts the audio to the native rate of the model, with two exceptions: NISQA
takes each rate as it is, and `dnsmos_p808_speechmos` refuses another rate than 16 kHz.

| metric | native rate | output | notes |
|---|---|---|---|
| `utmos` | 16 kHz mono | float | UTMOS22 naturalness MOS. Affine rescale baked into the exported graph |
| `utmost` | 16 kHz mono | float | UTMOST quality MOS (qMOS) for emotional TTS. WavLM-Large. Centre-cropped to 8 s inside the graph |
| `dnsmos` | 16 kHz | dict `sig`, `bak`, `ovrl` | P.835 triplet. Per-dimension polynomial rescale applied client-side. A score can be below 1 |
| `dnsmos_personalized` | 16 kHz | dict `sig`, `bak`, `ovrl` | P.835 for personalized noise suppression. A score can be below 1 |
| `dnsmos_two_model` | 16 kHz | dict `sig`, `bak`, `ovrl` | P.835 of the first release. Raises `ValueError` for a clip under 2 s. A score can be below 1 |
| `dnsmos_p808` | 16 kHz | float | P.808 single crowdsourced-listening MOS |
| `dnsmos_p808_speechmos` | 16 kHz only | float | P.808 as the `speechmos` package computes it |
| `sigmos` | 48 kHz | dict `col`, `disc`, `loud`, `noise`, `reverb`, `sig`, `ovrl` | P.804 seven-dimension prediction |
| `nisqa` | rate-adaptive | dict `mos`, `noi`, `dis`, `col`, `loud` | never resamples. Derives mel hop/window from the file's own rate |
| `plcmos` | 16 kHz mono | float | PLCMOS v2 MOS for packet loss concealment. Mean over 15 fixed rater embeddings |
| `audiobox_aesthetics` | 16 kHz mono | dict `ce`, `cu`, `pc`, `pq` | enjoyment, usefulness, complexity and production quality, nominally 1-10. Not a MOS. A higher `pc` is more complex, not better |

### Model versions

NISQA and PLCMOS publish more than one model. Each model has the name `<metric>_<version>`, and
`NISQA(version=...)` and `PLCMOS(version=...)` select the same models. The name without a suffix
is the default: `nisqa` is `nisqa_dim`, and `plcmos` is `plcmos_v2`. **The numbers of two
versions are not comparable.** Report the name with each score, and compare systems with one name.
For the DNSMOS versions, see [Which DNSMOS](#which-dnsmos).

| name | reference | output | what it is for |
|---|---|---|---|
| `nisqa_dim` | no | dict `mos`, `noi`, `dis`, `col`, `loud` | quality of transmitted speech, with the cause of a low score |
| `nisqa_mos_only` | no | float | quality of transmitted speech as one number. Upstream gives it for transfer learning |
| `nisqa_tts` | no | float | naturalness of synthetic speech, from a voice conversion or text-to-speech system |
| `plcmos_v0` | yes | float | first, alpha PLCMOS model, to repeat results that used it |
| `plcmos_v1` | no | float | v1 model, to repeat results that used it |
| `plcmos_v1_intrusive` | yes | float | v1 model that also reads the clean signal |
| `plcmos_v2_val` | no | float | v2 model trained with the v2 test set held out, the one to evaluate on that set |
| `plcmos_v2` | no | float | final v2 model, trained on all the data |

By default, `plc_mos.py` adds the v1 score without a reference to the v1 score with one and
halves the sum, and it halves the v0 score. `plcmos_v1_intrusive` and `plcmos_v0` give the
score of the model alone, as `run(..., combined=False)` does. The versions with a reference
score digital silence, and the others refuse it.

Upstream's default setting, `ms_max_segments`, refuses a clip above about 52 s for `nisqa_dim`
and `nisqa_mos_only` and above 60 s for `nisqa_tts`. This package scores such a clip, and the
score equals that of upstream with the setting raised. The clips of the
[NISQA Corpus](https://github.com/gabrielmittag/NISQA/wiki/NISQA-Corpus), part of the training
data of NISQA v2, are 6 to 12 s long. A score of a long clip is outside what the model saw.

`plcmos_v1_intrusive` reads at most 768 frames. It raises `ValueError` for a clip or a reference
above 196352 samples at 16 kHz (12.272 s).

Long-audio handling differs per model. DNSMOS averages 9.01 s windows at a 1 s hop, and
loses some of them as its script does: see [Long clips](#long-clips). `dnsmos_two_model` averages
9 s windows and loses none.
SIGMOS, UTMOS and PLCMOS score the whole utterance in one pass, and `plcmos_v1_intrusive` refuses
more than 12.272 s. NISQA pools 15-frame mel
patches inside the graph and rejects audio shorter than 15 mel frames rather than padding
it. The v2 PLCMOS models reject audio shorter than 1281 samples at 16 kHz. Audiobox-Aesthetics cuts 10 s
windows without overlap, pads the last one behind a mask, and weights each window by its
real samples.

### Which DNSMOS

| purpose | metric |
| :--- | :--- |
| Report overall quality, or you are not sure | `dnsmos`, and read `dnsmos.ovrl` |
| Report one P.808 score | `dnsmos_p808` |
| Noise suppression that must keep one target speaker | `dnsmos_personalized` |
| Compare with a result of the [`speechmos`](https://pypi.org/project/speechmos/) package (`ovrl_mos`, `p808_mos`) | `dnsmos` or `dnsmos_personalized` for P.835, `dnsmos_p808_speechmos` for P.808 |
| Compare with a result of Microsoft's `dnsmos_local.py` | the next table |

Microsoft published two scripts with the name `dnsmos_local.py`, and their values differ. On
`demo/source.wav` of the test clips, OVRL is 4.30 with the first one and 3.48 with the second.
Look at the model files that the script loads, or at the columns of its CSV file:

| model files | columns | commits of DNS-Challenge | metric |
| :--- | :--- | :--- | :--- |
| `sig.onnx` and `bak_ovr.onnx` | `SIG`, `BAK`, `OVR` | `79c4190`, from 27 February 2022 | `dnsmos_two_model` |
| `sig_bak_ovr.onnx` | `SIG`, `BAK`, `OVRL`, and `P808_MOS` from `84f2039` of 16 December 2022 | `82f1b17` and later, from 24 May 2022 | `dnsmos`, or `dnsmos_personalized` for a run with `-p`. For `P808_MOS`, see below |

**The column `P808_MOS`** depends on the `librosa` release that ran the script. With 0.8.1 it is
`dnsmos_p808`. With 0.9.1 or later it is `dnsmos_p808_speechmos`, which takes 16 kHz clips only.
Convert a clip at another rate with the same `librosa` release first. On `demo/source.wav`, a
16 kHz clip, the two values are 4.315 and 4.247. DNS-Challenge pins 0.8.1 from commit
`71eb90d`, of 12 January 2023. Before it, `requirements.txt` names no release, so an install
can have either value. The result of 0.9.0 and of releases before 0.8.1 is not measured. The
other columns do not depend on the release for 16 kHz clips.

When a paper does not identify the script, do not compare your numbers with its numbers. When it
does not give the `librosa` release, do not compare `P808_MOS`. In both cases, score its clips
again with one metric. The values of two versions are not comparable, so report the metric name
with each number.

**`speechmos` and the sample rate.** `speechmos` refuses an array at another rate than 16 kHz, and
`dnsmos_p808_speechmos` raises `ValueError` for it. `speechmos` loads a file with
`librosa.load(path, sr=16000)`, whose resampler depends on the `librosa` release. In 0.10 or
later it is `soxr_hq`, which this package does not have. To compare with a `speechmos` result for
files at another rate, load each file with that call and the same `librosa` release. Then score
the array with `sr=16000`, for `dnsmos` too.

**The first script.** `dnsmos_two_model` computes what the first script computes with `librosa`
0.8.1. The first script pins no `librosa` and does not resample. This package resamples another
rate as it does for `dnsmos`.

The classes `DNSMOS` and `DNSMOSP808` of `speechonnxmetrics.mos` take the same choice:
`DNSMOS(version="personalized")`, `DNSMOS(version="two_model")` and
`DNSMOSP808(version="speechmos")`. `DNSMOS(personalized=True)` is the personalized version too.

```python
from speechonnxmetrics.mos import DNSMOS, DNSMOSP808

print(DNSMOS(version="personalized").name)  # dnsmos_personalized
print(DNSMOSP808(version="speechmos").name)  # dnsmos_p808_speechmos
```

`all_windows=True`, for [long clips](#long-clips), goes with each version. It changes nothing for
`dnsmos_two_model`, whose 9 s windows lose none.

**Licence:** `utmos`, the DNSMOS metrics, `sigmos` and each `plcmos` version are MIT. `audiobox_aesthetics` is
CC BY 4.0, with attribution to Meta. **The weights of each `nisqa` version are
CC BY-NC-SA 4.0 and `utmost` weights are CC BY-NC 4.0 (both NonCommercial)**: the weights
forbid commercial use. See [models.md](models.md).

**Parity:** `test/test_mos.py` compares `dnsmos`, `dnsmos_personalized`, `dnsmos_p808`, `sigmos`,
`utmos` and `nisqa` with their reference implementations. `test/test_mos_resample.py` does it for
`dnsmos_two_model` and `dnsmos_p808_speechmos`. The tolerances are 1e-5 for the DNSMOS metrics except
`dnsmos_personalized`, 1e-4 for `utmos` and `nisqa`, and 5e-4 for `sigmos` and `dnsmos_personalized`. `onnxruntime` rounds the
personalized model in another way when it uses 16 threads or more, and the script does the same. On 104 windows of 23 clips, the largest change from one thread to 16 was 3.5e-4
for one window and 1.9e-4 for the score of a clip. `test/test_nisqa_versions.py` compares each NISQA
version with upstream NISQA to 1e-4. `test/test_plcmos.py` compares each PLCMOS version with
Microsoft's `plc_mos.py` to 1e-4. `test/test_utmos_resample.py` compares `utmos` and `utmost`
with their torch models on clips at 8, 22.05 and 48 kHz to 1e-4.
`test/test_audiobox_aesthetics.py` compares `audiobox_aesthetics` with Meta's package to 5e-5,
at rates from 8 to 48 kHz. These tests download the models and carry the `models` mark.

`plcmos` and the `wav2vec2_espeak` recogniser have a reference that takes one rate only. This
package resamples a clip at another rate, so no reference value exists for it. For
`visqol_speech` and `visqol_audio`, upstream recommends one rate for each mode and does not
resample. This package resamples a clip at another rate.

### DNSMOS and SIGMOS: the reference and older values

The reference of `dnsmos`, `dnsmos_personalized` and `dnsmos_p808` is the second
`dnsmos_local.py` of microsoft/DNS-Challenge with `librosa` 0.8.1, the version that it pins. The reference of `sigmos` is `sigmos.py` of
microsoft/SIG-Challenge. The package computes what these scripts compute:

- A DNSMOS input at another rate than 16 kHz goes through `kaiser_best` of `resampy` 0.4.3,
  which an install of `librosa` 0.8.1 takes.
- A SIGMOS input at another rate than 48 kHz goes through the FFT method of `librosa`.
- The P.808 features are those of `librosa` 0.8.1: reflect padding, and FFT bins on an even
  grid up to 8 kHz. These are most likely the features of the model training.

#### Memory

Each DNSMOS model runs one window at a time, as its script does, so the memory of the model run
does not grow with the clip. On a clip of 60 s on one CPU thread, the process peaks at about
0.3 GB for `dnsmos`, 0.5 GB for `dnsmos_two_model` and 0.2 GB for `dnsmos_p808`. An older
release runs all windows in one batch: 4 GB or more for `dnsmos`, and 0.9 GB to 1.3 GB for
`dnsmos_p808`.

#### Long clips

This section applies to each DNSMOS metric except `dnsmos_two_model`, which loses no window.

By default, DNSMOS does not score seconds 15 to 24 of a long clip, because the script of
Microsoft loses these windows. Its float expressions make the windows that start at 7 s to
23 s one sample short, and it skips them. It does the same at 119 s to 122 s. A clip of less
than 34 s has no later window, so nothing after second 15 counts.

The script repeats a clip that is shorter than a window until it covers one. So a clip of 8.5
to 9 s, 4.25 to 4.504 s, 2.125 to 2.252 s or 1.063 to 1.126 s loses windows too, and so on for
each half. Such lengths are common in TTS evaluation. The `speechmos` package does the same.

The script also counts whole seconds. A clip whose length is not a whole number of seconds can
lose its last window: of the 2 windows of a 10.5 s clip, the script scores 1.
`all_windows=True` scores both.

To score each full window, pass `all_windows=True` to `DNSMOS` or `DNSMOSP808`, for each
version of them. These
values are not the values of the script.

#### Older releases and other implementations

A score from an older release can differ for three causes. It resamples with
`kaiser_resample`, it makes other P.808 features, and it scores the windows that the script
loses. The third cause applies to clips of 17 s or more, and to the short clips that repeat to
that length: see [Long clips](#long-clips). A score from the `speechmos` package can differ
too. With `librosa` 0.9.1 or later it makes other P.808 features (the frequency grid is the same
in 0.9.1, 0.10.2 and 1.0.1). With `librosa` 0.10 or later it also resamples a file with `soxr_hq`.
`librosa` 0.9.1 resamples with `kaiser_best`. The column `speechmos` of the table is with
`librosa` 1.0.1.

A score from the script with `resampy` 0.2.2, which has another filter, can also differ.
`DNSMOS(resampy="0.2.2")` and `DNSMOSP808(resampy="0.2.2")` compute that score.

The table gives the largest difference that we measured on 6 clips, converted to each rate.
On these clips, the script scores each window that an older release scores.

| metric | clip rate | from an older release | from `speechmos` | from `resampy` 0.2.2 |
| :--- | :--- | ---: | ---: | ---: |
| `dnsmos_p808` | 16 kHz | 0.068 | 0.068 | 0 |
| `dnsmos_p808` | 8, 10, 22.05, 48 kHz | 0.19 | 0.19 | 0.11 |
| `dnsmos` | 16 kHz | 0 | 0 | 0 |
| `dnsmos` | 8, 10, 22.05, 48 kHz | 0.037 | 0.087 | 0.076 |
| `dnsmos_personalized` | 8, 10, 22.05, 48 kHz | 0.10 | 0.13 | 0.095 |
| `sigmos` | 16 kHz | 1.26 | not in `speechmos` | not used |
| `sigmos` | 8, 10, 22.05 kHz | 0.95 | not in `speechmos` | not used |
| `sigmos` | 48 kHz | 0 | not in `speechmos` | not used |

Lost windows change more than the table shows. On a synthetic clip of 25.5 s at 16 kHz, the
difference from an older release is 0.36 for `dnsmos`, 0.15 for the personalized model and
0.10 for `dnsmos_p808`. At 48 kHz it is 0.55 for `dnsmos`.

Do not compare a DNSMOS or SIGMOS value with a value from an older release without a new run.

**SIGMOS is sensitive to very small changes.** Noise of 1e-7 on the 48 kHz audio, less than
one step of 16-bit audio, moves a score by up to 0.05. Do not read a smaller difference
between two `sigmos` values as a difference in quality. The values of this package and of
`sigmos.py` agree within 1e-4 on the 6 clips, with `float64` input, as `soundfile` gives it
and as the example of `sigmos.py` passes it. With `float32` input, `sigmos.py` itself gives
values that differ by up to 0.07, and they change with the `scipy` version.

**Memory and time for long clips.** The FFT method takes the whole clip at once. For a clip
of 10 minutes on one CPU core, the resample to 48 kHz takes 2.6 s and 0.7 GB from 16 kHz,
and 14 s and 4.4 GB from 44.1 kHz. Cut a long recording into parts before you score it.

Papers:

- DNSMOS: Reddy, Gopal, Cutler, *DNSMOS: A Non-Intrusive Perceptual Objective Speech
  Quality Metric to Evaluate Noise Suppressors*, ICASSP 2021, and *DNSMOS P.835*, ICASSP
  2022.
- SIGMOS: Ristea, Saabas, Cutler et al., *ICASSP 2024 Speech Signal Improvement Challenge*.
- UTMOS: Saeki, Xin, Nakata, Koshinaka, Takamichi, *UTMOS: UTokyo-SaruLab System for
  VoiceMOS Challenge 2022*, Interspeech 2022.
- UTMOST: Park, Kim, Park, Kawamatsu, Nakata, Saito, Fukayama, Nam, *UTMOST: A
  Multi-Task Model for Assessing Emotional Speech Synthesis*, arXiv:2612.00824.
- PLCMOS: Diener, Purin, Sootla, Saabas, Aichner, Cutler, *PLCMOS: a data-driven
  non-intrusive metric for the evaluation of packet loss concealment algorithms*,
  Interspeech 2023.
- Audiobox-Aesthetics: Tjandra, Wu, Guo, Hoffman, Ellis, Vyas, Shi, Chen, Le, Zacharov,
  Wood, Lee, Hsu, *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for
  Speech, Music, and Sound*, arXiv:2502.05139.
- NISQA: Mittag, Naderi, Chehadi, Möller, *NISQA: A Deep CNN-Self-Attention Model for
  Multidimensional Speech Quality Prediction with Crowdsourced Datasets*, Interspeech 2021.
- NISQA-TTS: Mittag, Möller, *Deep Learning Based Assessment of Synthetic Speech
  Naturalness*, Interspeech 2020.

## SCOREQ

Guide: [scoreq](metric-guides/scoreq.md).

Each metric downloads an ONNX file of 378 MB from Zenodo on the first call. The native
rate is 16 kHz mono.

| metric | range | ↑better | reference | output |
|---|---|---|---|---|
| `scoreq` | unbounded, MOS scale 1-5 | yes | none | MOS, natural speech |
| `scoreq_synthetic` | unbounded, MOS scale 1-5 | yes | none | MOS, synthetic speech |
| `scoreq_ref` | 0-2 | no | any clean speech | embedding distance, natural speech |
| `scoreq_ref_synthetic` | 0-2 | no | any clean speech | embedding distance, synthetic speech |

**Licence:** the SCOREQ weights are CC BY-NC 4.0 (NonCommercial). The code is MIT.

**Parity:** `test/test_scoreq.py` compares the four metrics with `scoreq` 1.0.1 on clips
at 8, 10, 16, 22.05, 44.1 and 48 kHz, to 1e-5. These tests carry the `models` mark.

Paper: Ragano, Skoglund, Hines, *SCOREQ: Speech Quality Assessment with Contrastive
Regression*, NeurIPS 2024.

## Intrusive (reference-based)

Guides: [stoi + estoi](metric-guides/stoi-estoi.md) · [visqol](metric-guides/visqol.md) · [si_sdr + sdr + snr](metric-guides/si_sdr-sdr-snr.md) · [mcd](metric-guides/mcd.md) · [log_f0_rmse + vuv_error](metric-guides/pitch.md) · [lsd + msd + mel_l1](metric-guides/spectral.md).

Pure-numpy signal metrics that compare a degraded signal against a clean reference. No
download is needed. Each requires `ref=` (`intrusive=True`). Calling without a reference
raises. Signature: `metric(deg, sr, *, ref, ref_sr=None)`. Length- and rate-matching
policy is shared in `speechonnxmetrics.intrusive._common`. Unscorable inputs raise
`IntrusiveMetricError`.

| metric | range | ↑better | measures |
|---|---|---|---|
| `stoi` | 0-1 | yes | short-time objective intelligibility (analysis resampled to 10 kHz) |
| `estoi` | -1 to 1, about 0 to 1 in practice | yes | extended STOI, correlation over spectral envelopes |
| `visqol_speech` | 1-5 | yes | ViSQOL speech quality MOS (resampled to 16 kHz) |
| `visqol_audio` | 1-5 | yes | ViSQOL audio quality MOS (resampled to 48 kHz) |
| `si_sdr` | dB | yes | scale-invariant signal-to-distortion ratio |
| `sdr` | dB | yes | signal-to-distortion ratio |
| `snr` | dB | yes | signal-to-noise ratio |
| `mcd` | dB | no | mel-cepstral distortion |
| `log_f0_rmse` | unbounded | no | RMSE of log-F0 (pitch-contour error) |
| `vuv_error` | 0-1 | no | voiced/unvoiced decision error rate |
| `lsd` | dB | no | log-spectral distance |
| `msd` | dB | no | mel-spectral distortion |
| `mel_l1` | unbounded | no | L1 distance on log-mel spectrograms |

**Parity:** `test/test_resample_upstream.py` compares `stoi` and `estoi` with `pystoi` at 8,
16, 22.05, 44.1 and 48 kHz. `test/test_intrusive.py` compares `stoi` and `estoi` with a committed
fixture of `pystoi` outputs, to 1e-4 and 3e-4. `test/test_visqol.py` compares the ViSQOL
metrics with a committed fixture of `google/visqol` outputs, to 1e-8, and to 1e-4 for the
lattice mapping of `visqol_speech`.

Papers:

- STOI/ESTOI: Taal et al., *An Algorithm for Intelligibility Prediction of Time-Frequency
  Weighted Noisy Speech*, IEEE TASLP 2011, and Jensen & Taal, *An Algorithm for
  Predicting the Intelligibility of Speech Masked by Modulated Noise Maskers*, IEEE/ACM
  TASLP 2016.
- ViSQOL: Hines, Skoglund, Kokaram, Harte, *ViSQOL: an objective speech quality model*,
  EURASIP JASMP 2015, and Chinen, Lim, Skoglund, Gureev, O'Gorman, Hines, *ViSQOL v3: An
  Open Source Production Ready Objective Speech and Audio Metric*, QoMEX 2020.
- SI-SDR: Le Roux et al., *SDR - Half-Baked or Well Done?*, ICASSP 2019.
- MCD: Kubichek, *Mel-Cepstral Distance Measure for Objective Speech Quality
  Assessment*, IEEE PACRIM 1993.

## ASR-based text metrics

Guide: [wer + cer + mer + wil + wip](metric-guides/wer-family.md).

Pure-numpy string comparisons. `kind="text"`, so not dispatched by `score()`. Signature:
`metric(reference, hypothesis, normalizer=None)`, accepting a single string or a list of
strings (corpus). Normalization is opt-in: scoring never normalizes on its own. An empty
reference raises `EmptyReferenceError`.

| metric | range | ↑better | measures |
|---|---|---|---|
| `wer` | ≥0 | no | word error rate = (S+D+I)/N |
| `cer` | ≥0 | no | character error rate |
| `mer` | 0-1 | no | match error rate |
| `wil` | 0-1 | no | word information lost |
| `wip` | 0-1 | yes | word information preserved |

`compute()` returns an `AsrMetrics` dataclass with the raw counts (hits, substitutions,
deletions, insertions, ref/hyp length) and all five rates in one pass. `align()` returns
the edit operations.

Normalizer presets (`speechonnxmetrics.asr`): `BASIC` (lowercase, NFC composition and collapse whitespace),
`STRICT` (normalization of curly apostrophes inside a word, lowercase, contraction expansion, diacritic and punctuation stripping; it removes no words),
`STRICT_EN` (`STRICT` plus removal of the English fillers um, uh, er, ah, hmm, mhm, uhh and umm), and
`LEGACY`. **LEGACY** reproduces the `re.sub(r"[^a-z' ]", " ", text.lower()).split()`
tokenizer from older call sites and is provided only so migrating them stays
value-preserving. It discards every non-ASCII character (accented Latin, Arabic, and
others), so do not use it in other code. Build your own with the `Normalizer` chain and
the exported step functions (`lowercase`, `strip_punctuation`, `remove_diacritics`, and
others).

## Speaker similarity and verification

Guides: [speaker_similarity](metric-guides/speaker-similarity.md) · [eer + min_dcf](metric-guides/eer-min_dcf.md).

`speechonnxmetrics.speaker` (not in the `score()` registry):

- `speaker_similarity(deg, sr, *, ref, ref_sr=None, model=None)`: cosine similarity
  between speaker embeddings, backed by `speakeronnx`. Needs the `speaker` extra.
  `SpeakerSimilarity` is the reusable form with a lazily-loaded embedder.
- `eer(scores, labels)`: equal error rate over verification scores. Labels are 1 for
  genuine, 0 for impostor pairs. Pure numpy.
- `min_dcf(scores, labels, p_target=0.01)`: minimum normalized detection cost (NIST SRE
  convention, c_miss = c_fa = 1). Pure numpy.
- `equal_error_threshold(scores, labels)`: score threshold where FAR is about equal to FRR.

The three verification metrics are numpy code and need no extra. Only
`speaker_similarity` and `SpeakerSimilarity` need the `speaker` extra.

```python
from speechonnxmetrics.speaker import eer, equal_error_threshold, min_dcf

scores = [0.9, 0.8, 0.4, 0.3, 0.6, 0.2]
labels = [1, 1, 1, 0, 0, 0]
print(eer(scores, labels))  # 0.33333333333333337
print(min_dcf(scores, labels))  # 0.33333333333333337
print(equal_error_threshold(scores, labels))  # 0.6
```

## F0 contour of TTSDS2

`speechonnxmetrics._dsp.world.ttsds_f0(audio)` is the pitch feature of
[TTSDS2](https://github.com/ttsds/ttsds) (commit `8ce85ad`). It takes a 1-D mono array at
22,050 Hz and gives a float32 F0 contour in Hz. The feature of a clip is the mean of the
contour. The function is a part for a TTSDS2 score. It is not a registered metric.

The chain is that of upstream: DIO and StoneMask of
[WORLD](https://github.com/mmorise/World) with a hop of 256 samples and an F0 range of
71 to 800 Hz, the first 1000 frames only, and linear interpolation over unvoiced frames.
A clip with no voiced frame gives 1e-6. The function does no resampling and no level
change. Upstream loads each clip with `librosa` at 22,050 Hz before this step.

The port is numpy only. `test/test_world.py` compares it with `pyworld` 0.3.5 and with
the `PitchMeasure` class of TTSDS2. The voiced frames are the same, and the F0 values
agree to 1e-6 Hz. WORLD is Copyright (c) 2010 M. Morise, under a modified BSD licence
(`speechonnxmetrics/data/world_LICENSE.txt`).

## Metrics the package does not give

- **PESQ.** The ITU-T P.862 licence terms do not suit an open package on PyPI. Use a
  PESQ package under your own licence review.
- **UTMOSv2.** Its published score is a mean over five folds and five random 3 s
  crops. An export of one fold and one crop is a different estimator.

---
[← CLI](cli.md) · [Home](index.md) · [Lect fidelity →](lect-fidelity.md)
