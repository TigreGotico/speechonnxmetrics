# Metric guides
<!-- agent-hint
covers: one teaching page for each metric or family, and the order to read them
source: docs/metric-guides/
generated: no
verify: python -m pytest -q test/test_docs.py -k "metric-guides/README.md"
see: utmos.md
-->

Each guide covers one metric or one family of metrics: where it comes from, what it
measures, its range and direction, when to use it, and the call in this library. The
[metrics reference](../metrics.md) is the short lookup table. Read
[Concepts](../concepts.md) and [Choosing metrics](../choosing.md) first.

| Family | Guide | What you get there |
| :--- | :--- | :--- |
| No-reference MOS | [UTMOS](utmos.md) | Naturalness MOS for synthesized speech |
| No-reference MOS | [UTMOSv2](utmosv2.md) | A later naturalness MOS, with a fast setting and the setting of the paper |
| No-reference MOS | [DNSMOS](dnsmos.md) | DNSMOS P.835 and P.808, for noise suppression |
| No-reference MOS | [SIGMOS](sigmos.md) | The seven P.804 quality dimensions |
| No-reference MOS | [UTMOST](utmost.md) | Quality MOS for emotional speech, with NonCommercial weights |
| No-reference MOS | [NISQA](nisqa.md) | Overall quality and four dimensions, with NonCommercial weights |
| No-reference MOS | [PLCMOS](plcmos.md) | Quality MOS for packet loss concealment |
| MOS or distance | [SCOREQ](scoreq.md) | Quality with or without a clean reference, with NonCommercial weights |
| No-reference aesthetics | [Audiobox-Aesthetics](audiobox-aesthetics.md) | Enjoyment, usefulness, complexity and production quality, not a MOS |
| Intrusive | [STOI and ESTOI](stoi-estoi.md) | Intelligibility |
| Intrusive | [ViSQOL](visqol.md) | Quality MOS against a reference, for speech and for audio |
| Intrusive | [SI-SDR, SDR and SNR](si_sdr-sdr-snr.md) | Signal fidelity in dB |
| Intrusive | [MCD](mcd.md) | Mel-cepstral distortion for TTS and voice conversion |
| Intrusive | [Pitch](pitch.md) | Log-F0 RMSE and voiced/unvoiced error |
| Intrusive | [Spectral distances](spectral.md) | LSD, MSD and mel-L1 |
| Text | [WER family](wer-family.md) | WER, CER, MER, WIL and WIP |
| Speaker | [Speaker similarity](speaker-similarity.md) | Cosine similarity of speaker embeddings |
| Speaker | [EER and minDCF](eer-min_dcf.md) | Speaker verification metrics |

---
[← Models and licences](../models.md) · [Home](../index.md) · [UTMOS →](utmos.md)
