"""Tutorial 06 — the voice-conversion (VC) eval triangle.

Voice conversion re-speaks source content in a TARGET speaker's voice. It has to satisfy
three INDEPENDENT goals at once, so it needs three metrics — any one alone is gameable:

  1. speaker_similarity -> is it the TARGET speaker? (cosine between speaker embeddings)
  2. utmos              -> does it sound natural?
  3. mcd               -> how far did the acoustics move? (mel-cepstral distortion, dB)

We use the clips in test/fixtures/audio/demo: source.wav (source voice), reference_aria.wav
(the target speaker 'aria'), and two systems' conversions of the source into aria's voice.

    python examples/tutorials/06_voice_conversion.py

First run downloads UTMOS + a speaker-embedding model (needs the 'speaker' extra),
then caches them. If the demo audio is not present, the script explains and exits 0.
"""
import os

import numpy as np

import speechonnxmetrics as s
from speechonnxmetrics._dsp.audio import load_audio
from speechonnxmetrics.speaker import speaker_similarity

DEMO = os.path.join(os.path.dirname(__file__), "..", "..", "test", "fixtures", "audio", "demo")
SOURCE = os.path.join(DEMO, "source.wav")            # source content + source voice
TARGET = os.path.join(DEMO, "reference_aria.wav")    # the target speaker we aim for
SYSTEMS = {                                           # each: source converted to 'aria'
    "bicodec":    os.path.join(DEMO, "bicodec__aria.wav"),
    "chatterbox": os.path.join(DEMO, "chatterbox__aria.wav"),
}

print(__doc__)

if not (os.path.exists(TARGET) and os.path.exists(SOURCE)):
    print(f"Demo audio not found under {DEMO} — skipping (this is fine).")
    raise SystemExit(0)

target_wav, target_sr = load_audio(TARGET)
source_wav, source_sr = load_audio(SOURCE)

print(f"{'system':11}  spk~TARGET  spk~SOURCE   UTMOS   MCD(vs source content)")
print("-" * 66)
for name, path in SYSTEMS.items():
    if not os.path.exists(path):
        print(f"{name:11}  (missing output — skipped)")
        continue
    conv, conv_sr = load_audio(path)

    # 1) Identity: similarity to the TARGET speaker (want HIGH) and to the SOURCE
    #    speaker (want LOWER — a good conversion moves away from the source voice).
    sim_target = speaker_similarity(np.asarray(conv), conv_sr, ref=np.asarray(target_wav), ref_sr=target_sr)
    sim_source = speaker_similarity(np.asarray(conv), conv_sr, ref=np.asarray(source_wav), ref_sr=source_sr)

    # 2) Naturalness (no reference).
    utmos = s.score(np.asarray(conv, dtype=np.float32), ["utmos"], sr=conv_sr)["utmos"]

    # 3) Acoustic distance to the source (same linguistic content). MCD uses internal
    #    time-warping, so loose alignment is fine. In a full VC benchmark you would
    #    measure MCD against a PARALLEL recording of the target speaker saying the same
    #    words; here, distance-to-source content is an illustrative stand-in. MCD values
    #    compare only at one sample rate, so each conversion goes to the source rate.
    conv_mcd, _ = load_audio(path, target_sr=source_sr)
    mcd = s.score(conv_mcd, ["mcd"], ref=source_wav, sr=source_sr)["mcd"]

    print(f"{name:11}  {sim_target:9.3f}  {sim_source:10.3f}   {utmos:5.2f}   {mcd:6.2f} dB")

print()
print("Reading the triangle:")
print("  - spk~TARGET high AND spk~SOURCE lower  => it moved to the target voice. Good.")
print("  - UTMOS says whether that voice sounds natural or robotic.")
print("  - MCD gives the acoustic-distance leg. No single column decides the winner —")
print("    a system can nail the target speaker while sounding bad, or sound great in the")
print("    wrong voice. You need all three axes at once.")
