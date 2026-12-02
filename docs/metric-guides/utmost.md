# UTMOST — quality MOS for emotional speech synthesis

## History
UTMOST was released by `sarulab-speech`, the group behind UTMOS22, with
*UTMOST: A Multi-Task Model for Assessing Emotional Speech Synthesis* (Park, Kim, Park,
Kawamatsu, Nakata, Saito, Fukayama & Nam, arXiv:2612.00824). It is a fine-tuned WavLM-Large
that uses the frozen UTMOS22 score as a side feature. It is trained on the ratings of the
VoiceMOS Challenge 2026 Track 2: 12,746 utterances of natural and emotional TTS speech
rated by 262 listeners.

## What it measures
Upstream, one model predicts a quality MOS (qMOS), an emotion-similarity MOS (eMOS),
valence, arousal, dominance and a perceived emotion category. This library exposes **only
qMOS**. qMOS does not read the requested emotion, so the metric needs no emotion argument.
The prediction is averaged over the model's 64 listener embeddings, inside the graph.

## Range & direction
1–5, **higher is better** (`utmost`, scalar float). Native rate 16 kHz mono (resampled for
you). The graph scores the central 8 s of longer audio, as upstream does, and the whole
utterance when it is shorter. Audio under 400 samples is zero-padded to 400.

## When to use / when not
- **Use** to rank emotional or expressive TTS systems with a predictor fitted on
  emotional-TTS ratings.
- **Do not** use it commercially: the **weights are CC BY-NC 4.0 (NonCommercial)**. If your
  use is commercial, use UTMOS, DNSMOS or SIGMOS instead.
- **Do not** treat it as ground truth: it predicts a listening test. The model card covers
  English speech.
- It runs a WavLM-Large encoder next to the UTMOS22 network, so it is heavier than UTMOS.

## In this library
```python
import speechonnxmetrics as s
s.score("test/fixtures/audio/source.wav", ["utmost"])
# -> {'utmost': <float, 1-5>}
```

## Further reading
Park et al., *UTMOST…*, arXiv:2612.00824. Weights and model card:
`sarulab-speech/UTMOST` on Hugging Face. Licence caveat: [../models.md](../models.md).
