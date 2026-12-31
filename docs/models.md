# Models and licences
<!-- agent-hint
covers: each ONNX model the package downloads, where it comes from, its pin, licence and post-processing
source: speechonnxmetrics/mos/, speechonnxmetrics/lect_fidelity/backends.py, conversion/
generated: no
verify: python -m pytest -q test/test_docs.py -k "docs/models.md"
see: metric-guides/README.md
-->

This page lists each ONNX model that the package downloads, and its licence. PLCMOS comes from a
URL of its upstream repository and the SCOREQ files come from Zenodo. These go into
`$XDG_DATA_HOME/speechonnxmetrics/url`. Each other model lives in its own Hugging Face repo under
the `OpenVoiceOS-Model-Exports` org, except the Arabic phone aligner (`TigreGotico`) and
Audiobox-Aesthetics (`jenyasn`, a third party), and goes into
`$XDG_DATA_HOME/speechonnxmetrics/hf`. The package fetches a model on first use. Constructing a
metric downloads nothing. The session, and therefore the download, is created lazily on the first
call.

Every `ModelEntry` is pinned to an immutable commit SHA (`revision=`), not a branch, or to
the SHA-256 of the file at its URL (`sha256=`), so an upstream update can never silently
change scores already in use.
Bumping a pin is a deliberate, reviewed code change in its own commit. Each `OnnxMetric`
instance exposes its exact provenance through the `.model_info` property (`repo_id`,
`filename` and `revision`, or `url` and `sha256`), so downstream evaluators can record which judge weights
produced each score.

## Licence at a glance

Licences differ per model, so check this before selecting metrics.

Each registry entry has `license`, `commercial_use` and `license_url`. `license_url` is the
page on which the publisher of the model states the licence. `commercial_use` is `yes`,
`no` or `unknown`, and `list_metrics` filters on it:

```python
import speechonnxmetrics as s

print([e.name for e in s.list_metrics(commercial_use="no")])  # ['nisqa', 'nisqa_dim', 'nisqa_mos_only', 'nisqa_tts', 'scoreq', 'scoreq_ref', 'scoreq_ref_synthetic', 'scoreq_synthetic', 'utmost']
print(s.get("utmos").license)  # MIT
```

These values are the licence of the weights that the metric downloads. The licence of a base
model or of training data is not part of these values.

This matters for `utmos`. Its weights were
[trained on the VoiceMOS 2022 main track](https://github.com/sarulab-speech/UTMOS22/blob/2d6d612cdf5bc610fde1a1b913c2d6c6fac8e063/README.md)
(BVCC). The SCOREQ authors trained their synthetic-speech models on the same data. Their
[README](https://github.com/alessandroragano/scoreq/blob/878039ea4a3c785849bceddb826e9b88963448a4/README.md#license)
says that it includes Blizzard Challenge samples restricted to non-commercial use, and that
their weights, first labelled CC BY 4.0, are CC BY-NC 4.0. The UTMOS authors make no such
statement.

| licence | metrics | what it means for you |
|---|---|---|
| **MIT** | `dnsmos`, `dnsmos_p808`, `dnsmos_pro` and its versions, `sigmos`, `utmos`, `plcmos` and each `plcmos_<version>` | Commercial use, redistribution and modification all permitted. Keep the attribution. |
| **CC BY 4.0** | `audiobox_aesthetics` | Commercial use, redistribution and modification permitted. **Attribution is required**: see [Audiobox-Aesthetics](#audiobox-aesthetics). |
| **CC BY-NC-SA 4.0, NonCommercial** | `nisqa` and each `nisqa_<version>` | **Commercial use is forbidden.** ShareAlike also applies: derivatives must carry the same licence. Only the NISQA *weights* are NC. Its code is MIT. |
| **CC BY-NC 4.0, NonCommercial** | `utmost`; `LectIdentifier` with `arabic_aligner` | **Commercial use is forbidden.** Attribution is required. The UTMOST weights are NC. The WavLM and UTMOS22 weights that they build on are MIT. The weights of the Arabic phone aligner are NC. |
| **CC BY-NC 4.0, NonCommercial** | `scoreq`, `scoreq_synthetic`, `scoreq_ref`, `scoreq_ref_synthetic` | **Commercial use is forbidden.** Attribution is required. Only the SCOREQ *weights* are NC. Its code is MIT. |
| **Apache-2.0** | `lect_fidelity` with `wav2vec2_espeak` | Commercial use permitted. |
| **GPL-3.0** | `lect_fidelity` with `allosaurus`, the default backend | Commercial use permitted. Distribution of the weights, or of a work that includes them, carries the GPL obligations. |

The package itself is Apache-2.0. Only NISQA, UTMOST, SCOREQ and the Arabic phone
aligner carry NonCommercial terms.
This package makes no choice for you. It exposes the
metric and states the terms, and selecting it is the downstream user's call.

## No-reference MOS predictors

| metric | HF repo | file | pinned revision | licence | upstream source | rate | output |
|---|---|---|---|---|---|---|---|
| `dnsmos` | `OpenVoiceOS-Model-Exports/dnsmos-onnx` | `sig_bak_ovr.onnx` | `27691a53aa069b27be6ac957013d43b3c442da9d` | MIT | [`microsoft/DNS-Challenge`](https://github.com/microsoft/DNS-Challenge) `DNSMOS/` | 16 kHz | `sig`, `bak`, `ovrl`: ITU-T P.835 speech quality, background intrusiveness and overall quality, each 1-5 |
| `dnsmos` (`personalized=True`) | `OpenVoiceOS-Model-Exports/dnsmos-onnx` | `personalized/pdnsmos_sig_bak_ovr.onnx` | `27691a53aa069b27be6ac957013d43b3c442da9d` | MIT | same, personalized-noise-suppression track | 16 kHz | as above, with the personalized score-fitting polynomials |
| `dnsmos_p808` | `OpenVoiceOS-Model-Exports/dnsmos-onnx` | `model_v8.onnx` | `27691a53aa069b27be6ac957013d43b3c442da9d` | MIT | same | 16 kHz | single ITU-T P.808 crowdsourced-listening MOS, 1-5 |
| `dnsmos_pro`, `dnsmos_pro_nisqa`, `dnsmos_pro_bvcc`, `dnsmos_pro_vcc2018` | `OpenVoiceOS-Model-Exports/dnsmos-pro-onnx` | `dnsmos_pro_nisqa.onnx`, `dnsmos_pro_bvcc.onnx`, `dnsmos_pro_vcc2018.onnx` | `8b70fb97355acb4dc1f08e6b4a6cc7fd62eaf10f` | MIT | exported here from [`fcumlin/DNSMOSPro`](https://github.com/fcumlin/DNSMOSPro) at `72f0fa4f71a41e70f12718be214665b1bf4fcbec` | 16 kHz | `mos` (mean, not clamped) and `var` |
| `sigmos` | `OpenVoiceOS-Model-Exports/sigmos-onnx` | `model-sigmos_1697718653_41d092e8-epo-200.onnx` | `33ccd4fca5b8ffe03828530753f0b35769b8e880` | MIT | [`microsoft/SIG-Challenge`](https://github.com/microsoft/SIG-Challenge) `ICASSP2024/sigmos/` | 48 kHz | ITU-T P.804 dimensions `col`, `disc`, `loud`, `noise`, `reverb`, `sig`, `ovrl`, each 1-5 |
| `utmos` | `OpenVoiceOS-Model-Exports/utmos-onnx` | `utmos22_strong.onnx` | `ff41b8f440cb12ecda18261f9ff7326d058275ce` | MIT | exported here from [`tarepan/SpeechMOS`](https://github.com/tarepan/SpeechMOS) `utmos22_strong`, itself a port of [`sarulab-speech/UTMOS22`](https://github.com/sarulab-speech/UTMOS22) | 16 kHz | single naturalness MOS, 1-5 |
| `utmost` | `OpenVoiceOS-Model-Exports/utmost-onnx` | `utmost.onnx` (`utmost.fp16.onnx` beside it) | `0fb5d7e3328531ff8f06c3b7f1963974fcb24840` | **weights CC BY-NC 4.0 (NonCommercial)** | exported here from [`sarulab-speech/UTMOST`](https://huggingface.co/sarulab-speech/UTMOST) weights at `b2c77d39a40a7ff097b2cd722c2be910d69cc818` with the [code](https://github.com/sarulab-speech/UTMOST) at `9b2a9da32c32a5727eb0d35fccb26f53a9cb72dd` (paper: [arXiv:2612.00824](https://arxiv.org/abs/2612.00824)) | 16 kHz | single quality MOS (qMOS), 1-5 |
| `nisqa` | `OpenVoiceOS-Model-Exports/nisqa-onnx` | `nisqa.onnx` | `3de0221b7bb4919dc2ba9a891da7fba76b06e573` | code MIT, **weights CC BY-NC-SA 4.0 (NonCommercial)** | exported here from [`gabrielmittag/NISQA`](https://github.com/gabrielmittag/NISQA) `weights/nisqa.tar` (NISQAv2) | native, any rate | `mos`, `noi`, `dis`, `col`, `loud`, each on a nominal 1-5 scale. [Values can fall outside it](metric-guides/nisqa.md#range-and-direction) |
| `nisqa_mos_only` | `OpenVoiceOS-Model-Exports/nisqa-onnx` | `nisqa_mos_only.onnx` | `46881d09ef38a7cb0a62738181603c1e912681a8` | code MIT, **weights CC BY-NC-SA 4.0 (NonCommercial)** | exported here from [`gabrielmittag/NISQA`](https://github.com/gabrielmittag/NISQA) `weights/nisqa_mos_only.tar` | native, any rate | one quality MOS |
| `nisqa_tts` | `OpenVoiceOS-Model-Exports/nisqa-onnx` | `nisqa_tts.onnx` | `46881d09ef38a7cb0a62738181603c1e912681a8` | code MIT, **weights CC BY-NC-SA 4.0 (NonCommercial)** | exported here from [`gabrielmittag/NISQA`](https://github.com/gabrielmittag/NISQA) `weights/nisqa_tts.tar` | native, any rate | one naturalness score for synthetic speech |
| `plcmos` | none: URL | [`plcmos_v2.onnx`](https://raw.githubusercontent.com/microsoft/PLC-Challenge/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/plcmos_v2.onnx) | SHA-256 `c0ad3fc64ef9682b4749c0e96636b41c73b4b30bd123b9348feea06a96895286` | MIT | [`microsoft/PLC-Challenge`](https://github.com/microsoft/PLC-Challenge) `PLCMOS/` | 16 kHz | single MOS for packet loss concealment, 1-5 |
| `plcmos_v2_val` | none: URL | [`plcmos_v2_val.onnx`](https://raw.githubusercontent.com/microsoft/PLC-Challenge/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/plcmos_v2_val.onnx) | SHA-256 `f8c39410fac44789dc0a197cf807b19ec87eb16e45aa2abeaaad4138a26564f1` | MIT | [`microsoft/PLC-Challenge`](https://github.com/microsoft/PLC-Challenge) `PLCMOS/` | 16 kHz | as `plcmos`, with the v2 test set held out of the training |
| `plcmos_v1` | none: URL | [`plcmos_v1_nonintrusive.onnx`](https://raw.githubusercontent.com/microsoft/PLC-Challenge/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/plcmos_v1_nonintrusive.onnx) | SHA-256 `9aca9f5ddd998f0a304cc063b6620832c37cf65627c242accffb8dc38acb8c79` | MIT | [`microsoft/PLC-Challenge`](https://github.com/microsoft/PLC-Challenge) `PLCMOS/` | 16 kHz | v1 MOS |
| `plcmos_v1_intrusive` | none: URL | [`plcmos_v1_intrusive.onnx`](https://raw.githubusercontent.com/microsoft/PLC-Challenge/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/plcmos_v1_intrusive.onnx) | SHA-256 `748d2c08694d46aff31668c00c5182b0338d5441edafb1092cb8ecdfd71d286e` | MIT | [`microsoft/PLC-Challenge`](https://github.com/microsoft/PLC-Challenge) `PLCMOS/` | 16 kHz | v1 MOS with a reference |
| `plcmos_v0` | none: URL | [`plcmos_v0.onnx`](https://raw.githubusercontent.com/microsoft/PLC-Challenge/5b7a2ac2a2cde86f9ad1957985f33fe4a5803a3d/PLCMOS/models/plcmos_v0.onnx) | SHA-256 `34ca776550b1ef611eca849463ad9de52e4f27b2a26632969ae44b7530d8f934` | MIT | [`microsoft/PLC-Challenge`](https://github.com/microsoft/PLC-Challenge) `PLCMOS/` | 16 kHz | v0 (alpha) MOS with a reference |
| `audiobox_aesthetics` | `jenyasn/audiobox-aesthetics-onnx` | `audiobox-aesthetics.onnx` | `ef5cfe4f19a7c77987fc855b75a3b9017731e4db` | CC BY 4.0 | [`facebook/audiobox-aesthetics`](https://huggingface.co/facebook/audiobox-aesthetics), exported by a third party | 16 kHz | `ce`, `cu`, `pc`, `pq`, each on a nominal 1-10 scale. Not a MOS |

NISQA and UTMOST live in their own HF repos because their weights are NonCommercial. UTMOST predicts several outputs upstream (emotion
similarity, valence, arousal, dominance, emotion category). The exported graph keeps only
the quality MOS, which does not depend on a requested emotion. The graph centre-crops to
8 s, as upstream does. Its output order is `mos`, `noi`, `dis`, `col`, `loud`, taken from
`NISQA_lib.py`. The upstream `NISQA_DIM` class docstring lists coloration before
discontinuity and is wrong.

NISQA is also the only rate-adaptive metric. It never resamples, and derives its 10 ms
mel hop and 20 ms window from the file's own sample rate, as the reference does.

Unused DNSMOS sub-models are mirrored for completeness but are not wired to a metric:
`sig.onnx` and `bak_ovr.onnx` are the older two-model P.835 split that
`sig_bak_ovr.onnx` supersedes.

### Defining papers

* DNSMOS: C. K. A. Reddy, V. Gopal, R. Cutler, *DNSMOS: A Non-Intrusive Perceptual
  Objective Speech Quality Metric to Evaluate Noise Suppressors*, ICASSP 2021, and
  *DNSMOS P.835*, ICASSP 2022.
* DNSMOS Pro: F. Cumlin, X. Liang, V. Ungureanu, C. K. A. Reddy, C. Schüldt, S. Chatterjee,
  *DNSMOS Pro: A Reduced-Size DNN for Probabilistic MOS of Speech*, Interspeech 2024.
* SIGMOS: N.-C. Ristea, A. Saabas, R. Cutler et al., *ICASSP 2024 Speech Signal
  Improvement Challenge*.
* UTMOS: T. Saeki, D. Xin, W. Nakata, T. Koshinaka, S. Takamichi, *UTMOS:
  UTokyo-SaruLab System for VoiceMOS Challenge 2022*, Interspeech 2022.
* PLCMOS: L. Diener, M. Purin, S. Sootla, A. Saabas, R. Aichner, R. Cutler, *PLCMOS: a
  data-driven non-intrusive metric for the evaluation of packet loss concealment
  algorithms*, Interspeech 2023.
* Audiobox-Aesthetics: A. Tjandra, Y.-C. Wu, B. Guo et al., *Meta Audiobox Aesthetics:
  Unified Automatic Quality Assessment for Speech, Music, and Sound*, arXiv:2502.05139.
* NISQA: G. Mittag, B. Naderi, A. Chehadi, S. Möller, *NISQA: A Deep CNN-Self-Attention
  Model for Multidimensional Speech Quality Prediction with Crowdsourced Datasets*,
  Interspeech 2021.

## Score post-processing

DNSMOS is the only metric with client-side post-processing. The network emits scores on
an uncalibrated internal scale, and a per-dimension polynomial maps them onto MOS.
Omitting it yields plausible-looking but wrong numbers. SIGMOS and UTMOS need none.
UTMOS carries its affine rescale inside the exported graph.

Long audio is handled per model. DNSMOS scores 9.01 s windows at a 1 s hop and averages,
tiling audio shorter than one window. It loses some windows as its script does: see
[Long clips](metrics.md#long-clips). SIGMOS, UTMOS and PLCMOS score the whole utterance
in one pass, and `plcmos_v1_intrusive` refuses more than 12.272 s. Audiobox-Aesthetics scores
10 s windows without overlap and averages them by their real samples. NISQA segments its mel
spectrogram into 15-frame patches at a 4-frame hop (`nisqa_tts`: 1 frame) and
pools them inside the graph, so audio shorter than 15 mel frames is rejected rather
than padded.

## Audiobox-Aesthetics

Attribution: "Audiobox-Aesthetics" by Meta: Andros Tjandra, Yi-Chiao Wu, Baishan Guo, John
Hoffman, Brian Ellis, Apoorv Vyas, Bowen Shi, Sanyuan Chen, Matt Le, Nick Zacharov,
Carleigh Wood, Ann Lee and Wei-Ning Hsu. The
[code](https://github.com/facebookresearch/audiobox-aesthetics) and the
[weights](https://huggingface.co/facebook/audiobox-aesthetics) are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Parts of the code come from
[WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) (Microsoft, MIT).

The change to the original is a conversion to ONNX. The Hugging Face user `jenyasn`
published it under the same licence, with the export script. Neither Meta nor this project
made the file. The weights in the file are equal to
the weights that Meta published, and the scores agree with Meta's package
([measured agreement](metric-guides/audiobox-aesthetics.md#agreement-with-metas-package)). The file has the
SHA-256 `ff86086d28f9a3a259c4cd26c39f0b069e20582ba5e8c4e072de0a8e54e7a3cf`.

## SCOREQ

The authors publish these files in [Zenodo record 15739280](https://zenodo.org/records/15739280),
with **weights CC BY-NC 4.0 (NonCommercial)**. The code of
[`alessandroragano/scoreq`](https://github.com/alessandroragano/scoreq) is MIT. Each file
is 378 MB, 1.5 GB for the four. The input is 16 kHz mono.

| metric | file | pinned SHA-256 | output |
|---|---|---|---|
| `scoreq` | [`adapt_nr_telephone.onnx`](https://zenodo.org/records/15739280/files/adapt_nr_telephone.onnx) | `d493ba8acfe37d0aa0acceb85a41f22405fc4b9a5101359a6363d919307300b4` | MOS |
| `scoreq_synthetic` | [`adapt_nr_synthetic.onnx`](https://zenodo.org/records/15739280/files/adapt_nr_synthetic.onnx) | `4be95ad8e3bd9091dcf3bfbbfa747216e53db8db44b1caade5125c99383c02e0` | MOS |
| `scoreq_ref` | [`fixed_nmr_telephone.onnx`](https://zenodo.org/records/15739280/files/fixed_nmr_telephone.onnx) | `899c9959bf48b38d99fdd5227b31182ca9d8253b14b61edd2725eca779a55b49` | 768-value embedding |
| `scoreq_ref_synthetic` | [`fixed_nmr_synthetic.onnx`](https://zenodo.org/records/15739280/files/fixed_nmr_synthetic.onnx) | `39cb2151cfda6212550361da4a6739f17b7dc01e03576345b97483617611ea90` | 768-value embedding |

## Phone recognisers for lect fidelity

`speechonnxmetrics.lect_fidelity` reads realised phones with one of three CTC phone
recognisers. `allosaurus` and `wav2vec2_espeak` are exported here, because neither has an
ONNX release upstream. `arabic_aligner` is the phone head of an aligner for Arabic, and
`LectIdentifier` uses it.

| backend | HF repo | file | pinned revision | licence | upstream source | rate | output |
|---|---|---|---|---|---|---|---|
| `allosaurus` | `OpenVoiceOS-Model-Exports/allosaurus-onnx` | `allosaurus_uni2005.onnx` | `1234e2ef6ee47275cd865e5836a974ecb98bcf6f` | **GPL-3.0**, code and weights | [`xinjli/allosaurus`](https://github.com/xinjli/allosaurus) release `uni2005` | 8 kHz | 229 universal phones plus blank |
| `wav2vec2_espeak` | `OpenVoiceOS-Model-Exports/wav2vec2-xlsr-53-espeak-cv-ft-onnx` | `wav2vec2_xlsr53_espeak_cv_ft.onnx` | `b07c09a08486c38f4c736cb1735e030f40e37bb7` | Apache-2.0 | [`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) at `2c733782da5604684829819a5eb744c193fe9398` | 16 kHz | 392 espeak-ng symbols including the blank |
| `arabic_aligner` | `TigreGotico/arabic-phone-aligner` | `onnx/model.onnx` | `6d866ff011dbbef65a2387639040fb25bb0b6b2d` | **CC BY-NC 4.0 (NonCommercial)** | phone head of an aligner for Arabic, published in ONNX | 16 kHz | 50 phones of Arabic plus blank |

`allosaurus` is the default backend. Its weights are GPL-3.0: using them is permitted,
and distributing them, or a work that includes them, carries the GPL's obligations.

The Allosaurus graph holds only the acoustic model, a five-layer bidirectional LSTM. Its
MFCC frontend runs in numpy: 40 Kaldi MFCCs with a povey window, utterance mean and
variance normalisation, and three stacked frames at a stride of three. The input is
resampled to 8 kHz with this package's kaiser resampler and stored as 16-bit PCM, as
Allosaurus reads a WAV file. The phones of Allosaurus are sensitive to that 16-bit step.
`test/fixtures/allosaurus_reference.json` stores the phones of Allosaurus itself for the
test clips, and a parity test compares the pipeline with them. With dithering off, a
test checks without the model that the numpy frontend matches the stored output of the
Allosaurus feature model to 1e-3.

The wav2vec2 graph takes the waveform normalised to zero mean and unit variance and
returns CTC logits; its greedy decoding equals the torch model's on every test clip. The model
takes 16 kHz, and this package resamples a clip at another rate.
It cannot judge Brazilian Portuguese: its Portuguese training labels come from the
European espeak-ng voice, so it writes European phones for Brazilian speech; see
[Lect fidelity](lect-fidelity.md#results-on-real-speech).

Each backend's units are read as IPA in `speechonnxmetrics/lect_fidelity/notation.py`.
ASCII mnemonics go through scriptconv's Kirshenbaum table; units that spell an affricate
without its tie bar, or use a non-IPA code point, are respelled by rows also proposed to
scriptconv; units with no exact IPA counterpart, such as tone numbers and r-coloured
vowels, are mapped by named metric decisions or dropped. A golden map in the tests
covers every unit of the `allosaurus` and `wav2vec2_espeak` inventories. The
`arabic_aligner` symbols are IPA, and the backend maps the three symbols of `arbtok`
that the model does not have ([lect groups of Arabic](lect-fidelity.md#lect-groups-of-arabic)).

## Models deliberately absent

UTMOSv2 is not offered, for a technical reason rather than a licensing one: its published
score is an average over five folds times five random 3 s crops, so any single-fold
single-crop export would be a different estimator rather than an approximation of the
published numbers.

## Model files inside the package

ViSQOL needs no ONNX graph and no download. Its two model files are in
`speechonnxmetrics/data/`, with the content that
[`google/visqol`](https://github.com/google/visqol) has at commit
`a1598b143e73441b19d7ca054f55cd8f920565bf`. Their licence is Apache-2.0, and
`visqol_NOTICE.txt` and `visqol_LICENSE.txt` in the same folder hold the attribution and the
full licence text.

| metric | file | size | content |
|---|---|---|---|
| `visqol_speech` | `visqol_speech_lattice.npz` | 564 KB | TensorFlow Lattice ensemble |
| `visqol_audio` | `visqol_audio_svr.txt.gz` | 52 KB | libsvm support vector regression |

## Ported WORLD code

`speechonnxmetrics/_dsp/world.py` is a numpy port of DIO and StoneMask from
[`mmorise/World`](https://github.com/mmorise/World). It downloads nothing. WORLD is
Copyright (c) 2010 M. Morise, under a modified BSD licence. The full text is in
`speechonnxmetrics/data/world_LICENSE.txt`. The
[F0 contour of TTSDS2](metrics.md#f0-contour-of-ttsds2) uses it.

## Reproducing the UTMOS export

`conversion/export_utmos.py` regenerates `utmos22_strong.onnx` from the torch.hub
checkpoint. DNSMOS and SIGMOS are shipped as ONNX upstream and are mirrored verbatim.
NISQA was exported from its PyTorch checkpoint at opset 17.
`conversion/export_nisqa.py` regenerates `nisqa_mos_only.onnx` and `nisqa_tts.onnx` from their
checkpoints, and checks both against the torch model.
`conversion/export_utmost.py` regenerates `utmost.onnx` and `utmost.fp16.onnx` from the
upstream UTMOST code and weights, and checks both against the torch model.
`conversion/export_dnsmos_pro.py` regenerates the three DNSMOS Pro graphs. The repository of
the authors states the MIT licence and gives no separate statement for the weights. The
BVCC data includes samples restricted to non-commercial use, as
[above](#licence-at-a-glance) for UTMOS.
`conversion/export_allosaurus.py` and `conversion/export_wav2vec2_espeak.py` regenerate
the two phone recognisers and write the reference outputs the tests compare against.

---
[← Lect fidelity](lect-fidelity.md) · [Home](index.md) · [Metric guides →](metric-guides/README.md)
