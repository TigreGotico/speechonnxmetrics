# Choosing metrics
<!-- agent-hint
covers: which metrics to report for each speech task, and when not to use a metric
source: speechonnxmetrics/registry.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "choosing.md"
see: usage.md
-->

Read [concepts.md](concepts.md) first for the intrusive/non-intrusive and
intelligibility/quality/similarity distinctions this page leans on. Here we go straight
to "I am building X, what do I report?" Ranges and exact call shapes are in
[metrics.md](metrics.md). The *why* of each metric is in its
[per-metric guide](metric-guides/).

## Task → metric cheat sheet

| You are evaluating… | Report | Also useful | Needs a reference? |
|---|---|---|---|
| **Text-to-speech (TTS)** naturalness | `utmos` | `utmosv2`, `dnsmos`, `nisqa` | no |
| **Quality, with clean speech but no aligned copy** | `dnsmos`, `utmos` | `scoreq_ref`, `scoreq_ref_synthetic` (NonCommercial weights) | `scoreq_ref` yes, any clean speech |
| **Speech enhancement / denoising** | `dnsmos` (P.835 sig/bak/ovrl), `sigmos` | `nisqa`, `si_sdr` (if clean ref) | SI-SDR yes, MOS no |
| **Voice conversion (VC)** | `speaker_similarity`, `utmos`, `mcd` | `dnsmos` | similarity+MCD yes |
| **Automatic speech recognition (ASR)** | `wer`, `cer` | `mer`, `wil`/`wip` | text reference |
| **Source separation** | `si_sdr` | `sdr`, `stoi` | yes |
| **Expressive speech, music or sound generation** | `audiobox_aesthetics` | `utmos` (speech) | no |
| **Packet loss concealment** | `plcmos` | `stoi` (if clean ref) | STOI yes, MOS no |
| **Speaker verification** | `eer`, `min_dcf` | n/a | scores+labels |
| **Vocoder / neural codec resynthesis** | `visqol_speech`, `mcd`, `stoi` | `si_sdr`, `mel_l1`, `lsd` | yes |
| **Music and general audio codecs** | `visqol_audio` | `si_sdr` | yes |
| **Hearing / intelligibility research** | `stoi`, `estoi` | n/a | yes |

## The reasoning, task by task

### TTS: no aligned reference exists, so predict the listener
A synthesizer produces speech that has no "correct" waveform, so time-aligned intrusive
metrics do not apply. A distance to clean speech with other words does apply: see
[the next section](#clean-speech-at-hand-but-not-the-same-utterance). Use **UTMOS** as the single naturalness number. It was built for exactly this: the
VoiceMOS Challenge on synthesized speech. Add **DNSMOS** and **NISQA** for a
multi-dimensional read when UTMOS alone is ambiguous. Do *not* reach for STOI or MCD unless
you have parallel ground-truth recordings of the same utterances, and even then, MCD needs
them time-aligned.

### Clean speech at hand, but not the same utterance
**SCOREQ** in reference mode measures how far a clip is from clean speech in the space of
an encoder that learned from listener ratings. Its weights are CC BY-NC 4.0
(NonCommercial), so do not use it for commercial work. For commercial work, use `dnsmos`
or `utmos`, which are MIT and take no reference. The SCOREQ reference does not have to
hold the same words. Use `scoreq_ref_synthetic` for TTS and voice conversion output, and
`scoreq_ref` for natural speech. Lower is better. See the
[SCOREQ guide](metric-guides/scoreq.md).

### Enhancement / denoising: separate the voice from the noise
The defining question is "did you remove noise without hurting the voice?", which is
exactly the SIG/BAK/OVRL split. **DNSMOS** (named after the P.835 protocol) is the standard
answer, with **SIGMOS**/**NISQA** giving finer degradation dimensions (coloration, reverb,
discontinuity). If you have the clean signal, which you usually do in a denoising benchmark
because you added the noise, add **SI-SDR** for the signal-fidelity view. Report both: a
denoiser can raise SI-SDR while introducing artifacts that DNSMOS penalizes.

### Voice conversion: the eval triangle
VC has to satisfy three independent goals, so it needs three metrics (see
[concepts.md](concepts.md) on the three axes):

- **`speaker_similarity`**: is it the *target* speaker? (cosine between speaker embeddings)
- **`utmos`**: does it sound natural?
- **`mcd`**: how far did the acoustic realization move from the target? (MCD tolerates the
  loose alignment typical of VC through internal time-warping)

Any one of these alone is gameable. A system can nail the target speaker while sounding
robotic, or sound gorgeous in the wrong voice.

### ASR: the output is text
Audio metrics do not apply. **WER** (word error rate) is the universal default.
**CER** (character error rate) is better for languages without clear word boundaries, for
morphologically rich languages, and when you want partial credit on near-miss words. Use
**MER/WIL/WIP** when you want a bounded [0,1] information-theoretic view (WER is unbounded).
One subtlety matters most: **normalization changes the score**, and this package never
normalizes on its own. You pass a normalizer explicitly. Decide and document your
normalization before comparing systems.

### Source separation: gain-invariant fidelity
**SI-SDR** exists precisely because the older SDR/BSS-Eval was "abused" for single-channel
separation (see the SI-SDR guide). It is scale-invariant, so a system is not rewarded or
punished for the arbitrary gain of its output. That makes it the right choice when comparing
separators.

### Speech, music and sound: aesthetics
**Audiobox-Aesthetics** rates enjoyment, usefulness, complexity and production quality from
1 to 10, and it learned from speech, music and sound. Use it to rank the output of
generators, or to filter a corpus. It is not a MOS, and it measures neither
intelligibility nor similarity. Its complexity score counts the components of a scene, so a
high value is not better. See the [guide](metric-guides/audiobox-aesthetics.md).

### Speaker verification: a detection problem
Here each trial is "same speaker or not?" and you have a score per trial plus a genuine or
impostor label. **EER** (equal error rate) is the single easy-to-read summary. **minDCF**
(from the NIST SRE convention) weights misses and false alarms for an operating point, and is
what the field reports when the application cares more about one error type.

## When NOT to use a metric

- **MCD needs parallel, aligned utterances.** It compares mel-cepstra frame by frame, with
  time-warping, but still the *same content*. Computing MCD between two clips of *different*
  sentences is meaningless. It is great for TTS/VC/vocoder resynthesis where the target
  content is known, and useless for open-ended "how good does this sound".
- **STOI is intelligibility, not quality.** A clip can score high STOI and still sound
  unpleasant or unnatural. Never use STOI as a proxy for "quality". Use a MOS predictor.
- **SI-SDR is alignment- and reference-sensitive.** A few milliseconds of latency between
  degraded and reference tank it even when the audio is perceptually identical. Do not use it
  for TTS (no aligned reference) or when your pipeline introduces variable delay.
- **ViSQOL needs the same take.** It compares a processed clip with its own original. Do not
  use it for TTS or voice conversion, and do not compare speech-mode with audio-mode scores.
  Its score also depends on the level that both clips share, so give all pairs the same
  reference level. See the [ViSQOL guide](metric-guides/visqol.md#limits).
- **WER and CER have no upper bound.** A hypothesis longer than the reference can score above 1.0.
  When you need a bounded, symmetric measure, use MER or WIL.
- **PESQ is deliberately absent.** ITU-T P.862 (PESQ) licensing is incompatible with an
  open, pip-installable package, and the neural MOS predictors here supersede it for most
  uses. If you specifically need PESQ numbers, use a dedicated package under your own licence
  review. See [../README.md](../README.md) ("Not provided (on purpose)").
- **NISQA (CC BY-NC-SA 4.0), UTMOST and SCOREQ (both CC BY-NC 4.0) weights are
  NonCommercial.** Every other metric is safe for commercial use. If yours is commercial,
  drop `nisqa`, `utmost` and the `scoreq` metrics and lean on UTMOS/DNSMOS/SIGMOS. See
  [models.md](models.md). Audiobox-Aesthetics (CC BY 4.0) permits commercial use and requires
  attribution to Meta.

---
[← Concepts](concepts.md) · [Home](index.md) · [Usage →](usage.md)
