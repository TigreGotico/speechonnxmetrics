# Lect fidelity
<!-- agent-hint
covers: how lect_fidelity reads one lect against another, its API, its calibration and its measured AUC
source: speechonnxmetrics/lect_fidelity/, speechonnxmetrics/data/lect_calibration.json, evaluation/lect_fidelity/
generated: the AUC table and the figure come from speechonnxmetrics/data/lect_calibration.json through docs/img/plot_lect_auc.py
verify: python -m pytest -q test/test_docs.py -k "lect"
see: models.md
-->

`lect_fidelity` measures how far a clip of known text realises one lect of a language
against another, for example European against Brazilian Portuguese. This page shows
the API, the three steps of the metric and its results on real speech.

The metric is not in the `score()` registry, because it needs the text and the two
lects. It needs the `lect` extra.

## Example

The call downloads the Allosaurus model, so this page shows it without output:

```python
from speechonnxmetrics.lect_fidelity import LectFidelity

scorer = LectFidelity(("pt-PT", "pt-BR"))  # Allosaurus backend, orthography2ipa provider
result = scorer.score("clip.wav", "Os meninos partiram mais cedo.")
if result is not None:
    result.shares                 # percent of sites read as pt-PT, pt-BR or neither
    result.shares_by_level        # the same, with pre-lexical and post-lexical apart
    result.log_likelihood_ratio, result.decision
    for row in result.report():
        row["class"], row["context"], row["expected.pt-PT"], row["expected.pt-BR"], row["realised"], row["reading"]

pooled = scorer.pool([scorer.score(path, text) for path, text in clips_of_one_voice])
pooled.duration, pooled.posterior, pooled.shares
```

`LectFidelity(lects, backend="allosaurus", *, provider="orthography2ipa",
calibration="shipped", restrict_inventory=None)` loads no model. `calibration="shipped"`
takes the table for this provider and backend. `restrict_inventory=None` follows the
calibration.

## How the metric works

```mermaid
flowchart LR
    T[text] --> P[provider: expected phones per lect]
    P --> S[sites: one-segment differences in a documented class]
    A[audio] --> R[backend: realised IPA phones]
    S --> D[readings: nearer lect by feature distance]
    R --> D
    D --> C[shares and log-likelihood ratio]
```

1. **Expected phones.** A provider gives the readings of each word in each lect. The
   default is `orthography2ipa`. `provider="tugaphone"` adds number verbalisation,
   homograph marks and the `tugalex` lexicon, and needs the `lect-tugaphone` extra. A
   provider implements `PhoneProvider.candidates(text, lect)`, so another phonemizer
   can take its place. The candidates of a word are its reading in the sentence, its
   reading alone and the free variants of the spec. Thus an optional process that the
   spec permits counts as a permitted reading, not as a miss.
2. **Sites.** The metric aligns the readings of the two lects. A one-segment difference
   becomes a *site* only in a class of `SITE_CLASSES` in
   `speechonnxmetrics/lect_fidelity/sites.py`: coda s, unstressed e, unstressed o, t and
   d before i, and coda l. The metric excludes and counts three types of difference: a
   difference fused with a neighbouring difference, a site whose candidate sets
   overlap, and a difference outside the classes. Unstressed reduction is pre-lexical.
   Coda s, coda l and affrication are post-lexical. The result reports the two levels
   apart.
3. **Readings.** A phone recogniser writes the audio as IPA phones. `allosaurus` is
   the default backend. The metric reads each site as the lect whose candidates hold the
   nearer phone by phonetic feature distance, or as neither. A deleted segment counts
   only when the recogniser heard the phones around it.

European word-final e of a stressed word can drop only before a word that starts with
a vowel (`sabe o` read `ˈsab u`). A proclitic keeps it (`que o` read `kɨ u`). Before a
consonant or at the end of an utterance the specs keep it, so a missing final e there
reads as neither lect.

A clip returns `None`, with no verdict, in three cases. The constants are in
`speechonnxmetrics/lect_fidelity/scoring.py`:

| Constant | Value | The clip returns `None` when |
| :--- | :--- | :--- |
| `MIN_PHONES` | 4 | it has fewer realised phones |
| `MIN_COVERAGE` | 0.4 | its realised phones are fewer than this share of the expected count |
| `MAX_COVERAGE` | 2.0 | its realised phones are more than this multiple of the expected count, such as a short clip repeated for minutes |

## Calibration

The result of a clip is the shares and a log-likelihood ratio summed over its sites.
The ratio uses the reliability of each site class, measured on real speech of both
lects. The table is `speechonnxmetrics/data/lect_calibration.json`, with one entry for
each provider and backend. Each entry records its corpora, its clip counts and the
package versions of the measurement. `evaluation/lect_fidelity/build_table.py` writes
it from the output of `evaluation/lect_fidelity/evaluate.py`.

The table serves both lect orders. `("pt-BR", "pt-PT")` gives the same verdict as
`("pt-PT", "pt-BR")`, and the log-likelihood ratio favours the lect that you name
first. A class whose readings do not differ between the lects at a z of 1.96
(`USABLE_Z` in `calibration.py`) carries no weight. Unstressed o has no sites, because
the Brazilian spec permits `u` there too.

The pooled result gives a posterior over the lects and the pooled duration. A single
clip gives no posterior, because a clip of a few seconds holds too few sites.

## Results on real speech

The `allosaurus` figures below and the shipped calibration come from the audio of an older
release, which resamples in another way; see [Models](models.md) for the size of the
difference in the phones.

The calibration and the main measurement use one corpus that holds both lects, so the
corpus cannot be what separates them. The corpus is the CLUL corpus "Spoken
Portuguese: Geographical and Social Varieties": sentence clips of interviews recorded
in Portugal and Brazil (`Jarbas/SpokenPortugueseGeographicalSocialVarieties_splits`,
MIT). The split is by recording, so no recording is on both sides.
`evaluation/lect_fidelity/clul-split.json` names the training and held-out recordings.
compare-accents-pt, one paragraph read by each of twenty speakers, is a second test.
The wav2vec2 entries use a subset of clips, named in
`evaluation/lect_fidelity/wav2vec2-clips.json`, because that model runs slower on CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/lect-auc-dark.svg">
  <img alt="Clip AUC on the CLUL held-out recordings: allosaurus with orthography2ipa 0.70, allosaurus with tugaphone 0.68, wav2vec2_espeak with orthography2ipa 0.78, wav2vec2_espeak with tugaphone 0.81." src="img/lect-auc.svg">
</picture>

`img/plot_lect_auc.py` makes this figure from `speechonnxmetrics/data/lect_calibration.json`.

| Backend | Provider | CLUL held-out, clip AUC (95% interval) | compare-accents-pt, clip AUC (95% interval) |
| :--- | :--- | :--- | :--- |
| `allosaurus` | `orthography2ipa` | 0.70 (0.66 to 0.74) | 1.00 (1.00 to 1.00) |
| `allosaurus` | `tugaphone` | 0.68 (0.65 to 0.72) | 1.00 (1.00 to 1.00) |
| `wav2vec2_espeak` | `orthography2ipa` | 0.78 (0.73 to 0.83) | 0.99 (0.93 to 1.00) |
| `wav2vec2_espeak` | `tugaphone` | 0.81 (0.76 to 0.86) | 1.00 (1.00 to 1.00) |

The AUC is that of the clip log-likelihood ratio, with a stratified bootstrap 95%
interval. Decoding is restricted to the union of the phones of the two lects, as in
the shipped calibration. The table holds the results of the package versions in `provenance.packages` of each
entry, which can be older than the floors of the `lect` extra. `evaluate.py` also gives clip accuracy, accuracy for each
recording with its clips pooled, and AUC by duration bin.

One clip of a few seconds holds few sites, and the recogniser often misses the vowel
or the sibilant there. Thus one clip is weak evidence. Pool the clips of one speaker
for a verdict on that speaker.

`wav2vec2_espeak` learned Portuguese from Common Voice clips with labels from the
European voice of espeak-ng. Thus it tends to write European phones for Brazilian
speech. It is not the default.

## Forward sum over alternative readings

`forward_sum` gives the CTC forward sum of the log-probabilities of an acoustic model
over a transcript where some words have more than one reading. Each reading is a
sequence of symbol ids of the model. The words in sequence, with one branch for each
reading, make one CTC graph. One forward pass and one backward pass give:

- `total`: the log of the summed probability over all pairs of a choice of readings
  and a frame labelling that spells it. Two choices that spell the same symbols count
  twice, so `total` can be above 0;
- `masses[i][r]`: the log of the summed probability of the paths through reading `r`
  of word `i`. A reading that does not fit in the frames has a mass of minus infinity
  when another reading of the word fits. Its lects then get an evidence of minus
  infinity at that site.

All the readings of a word get their mass on the same frames, so the masses compare
the readings directly. `site_evidence` takes the reading of each word in each lect. A
*site* is a word whose readings are not all equal. The evidence of a lect at a site is
the mass of its reading minus the log of the mean probability of the distinct
readings there. Lects with the same reading get the same evidence.

```python
import numpy as np
from speechonnxmetrics.lect_fidelity import forward_sum, site_evidence

# 4 frames; symbol 0 is the blank, and all three symbols are equally probable
log_probs = np.log(np.full((4, 3), 1 / 3))
result = forward_sum(log_probs, [[(1,)], [(1,), (2,)]])
print(round(result.total, 4))  # -1.3987
print([round(float(m), 4) for m in result.masses[1]])  # [-2.785, -1.6864]

readings = {"north": [(1,), (1,)], "south": [(1,), (2,)], "east": [(1,), (2,)]}
[site] = site_evidence(log_probs, readings)
print({lect: round(e, 4) for lect, e in site.evidence.items()})  # {'north': -0.6931, 'south': 0.4055, 'east': 0.4055}
```

Of the 81 labellings of the 4 frames, 5 read `1 1` and 15 read `1 2`, because two
equal symbols in sequence need a blank between them. Thus the evidence is
log(5/10) for `north` and log(15/10) for `south` and `east`.

A transcript whose shortest choice of readings needs more frames than the clip has
raises `TooFewFrames`, with the frames needed and the frames of the clip. `min_frames`
gives that count: one frame for each symbol, and one more for each pair of equal
symbols in sequence, also across a word boundary. A blank outside the symbols, NaN in
the log-probabilities, or emissions that give every choice zero probability raise
`ValueError`. `test/test_lect_ctc.py` compares the forward sum with a sum over
every frame labelling on small cases.

## Lect groups of Arabic

`LectIdentifier` tells which group of Arabic lects a clip of known text sounds like:
Egyptian, Levantine, Gulf or Maghrebi. It gives a score for each group, the log-odds of
each pair, the sites that decided the result, and a verdict. It needs the `lect-arabic`
extra, `pip install speechonnxmetrics[lect-arabic]`.

It is not a dialect classifier. It tells Egyptian speech from the other groups, and it
shows which sounds decided. It does not tell Levantine, Gulf and Maghrebi speech apart.

### Example

The call downloads the phone model, so this page shows it without output:

```python
from speechonnxmetrics.lect_fidelity import LectIdentifier

identifier = LectIdentifier()  # arabic_aligner backend, arbtok provider, shipped table
result = identifier.score("clip.wav", "قال الرجل كلام جميل")
result.verdict                     # "Egyptian", "not Egyptian" or None
result.reason                      # why the verdict is None
result.scores                      # a score for each group
result.log_odds["Egyptian", "Gulf"]
result.pairs["Levantine", "Gulf"]  # "not separable"
for site in result.sites:          # the site that moved the scores most comes first
    site.word, site.site_class, site.readings["ar-EG"], site.evidence["Egyptian"]
```

`LectIdentifier(backend=None, *, provider=None, table=None)` loads no model. The
defaults are the `arabic_aligner` backend, the `arbtok` provider and the shipped table. `score_readings(log_probs, words,
readings)` scores log-probabilities that you computed before, with the IPA reading of
each word in each lect of the table.

### How it works

1. **Readings.** The `arbtok` provider composes the text (NFC) and deletes invisible
   format characters, such as the zero width joiner and the direction marks. It changes
   the Arabic presentation forms to letters, and Persian kaf and yeh to the Arabic
   letters. Then it splits the text into words at each character that is not a letter
   or a mark, so punctuation and the zero width space separate words. A letter that is not Arabic, a digit or a
   Latin letter raises `ValueError`: write numbers as words. The provider removes the
   vowel marks of the text and adds the marks of Standard Arabic once. Each lect then reads that one marked sentence. Thus
   all lects read the same words. The table has 14 lects in four groups, and Standard
   Arabic (`ar`), which is in no group.
2. **Symbols.** The backend `arabic_aligner` is the phone head of the aligner
   `TigreGotico/arabic-phone-aligner`, licence CC BY-NC 4.0: commercial use is
   forbidden ([models and licences](models.md)). It gives log-probabilities of 50 phones and the
   blank, one frame for each 20 ms of 16 kHz audio. arbtok writes three symbols that the
   model does not have. The backend maps them to the nearest symbol of the model, only
   where no symbol of the model matches: `ɛː` to `eː`, `ɛ` to `a`, and `e` to `ɪ`. Any
   other unknown symbol raises `ValueError`.
3. **Evidence.** A site is a word whose readings differ between the lects. The
   [forward sum](#forward-sum-over-alternative-readings) gives each lect its evidence
   at each site. The evidence of a group is the mean over its lects.
4. **Site classes.** The class of a site names the sound that makes the difference:
   qaf, kaf, jim, the interdentals tha and dhal, dad and za, vowels only, or another
   consonant (`speechonnxmetrics/lect_fidelity/arabic.py`).
5. **Scores.** The score of a group is the sum over sites of the weight of the site
   class times the group evidence, plus the bias of the group. The table holds one
   weight for each class, shared by the groups, and one bias for each group.

### Verdicts

A pair of groups gets a verdict only when the lower bound of its held-out AUC for one
clip is above 0.60. Otherwise the pair returns `"not separable"`. A group gets a clip
verdict only when all its pairs get one. The code reads this rule from the AUC table in
`speechonnxmetrics/data/lect_identification.json`, and in the shipped table only
Egyptian passes. Thus the verdict of a clip is `"Egyptian"`, `"not Egyptian"` or
`None`. One clip gives an indication, not proof: the [results](#results) give the error
rates.

The clip verdict compares the score of Egyptian minus the best score of the other
groups with a threshold. The threshold gives the best balanced accuracy on the fit part
of the measurement. The pairs use the sign of the log-odds and no threshold. The
threshold of the shipped table is below zero. Thus `result.pairs` can favour another
group while the verdict is `"Egyptian"`: this occurs for 53 of the 790 clips of the
measurement. The opposite cannot occur with the shipped threshold.

With a table where more than one group passes the rule, the verdict is one of the
groups, or `"none of"` and the list of the groups, such as
`"none of Egyptian, Gulf"`. When more than one group is above its threshold, the
verdict is `None`.

A clip returns `None` with the reason in `result.reason` in these cases:

- No word: the text has no word in Arabic script.
- No site: all the lects read every word the same.
- The clip is too short for its text: the full reading of a lect needs more frames
  than the clip has, one for each phone and one more for each pair of equal phones in
  sequence. The evidence of that lect would be minus infinity.

### Results

The measurement uses one corpus that holds all four groups, `UBC-NLP/Casablanca`, with
human transcripts, so the corpus cannot give the answer. The fit part has 401 clips
of 201 speakers and the test part 389 clips of 177 speakers. All of them are scored,
and no speaker is in both parts. The intervals come from 2000 bootstrap draws of
speakers within each group.

| Group | Group | Test AUC for one clip (95% interval) | Verdict |
| :--- | :--- | :--- | :--- |
| Egyptian | Levantine | 0.96 (0.92 to 0.98) | yes |
| Egyptian | Gulf | 0.92 (0.88 to 0.96) | yes |
| Egyptian | Maghrebi | 0.90 (0.86 to 0.95) | yes |
| Levantine | Gulf | 0.51 (0.43 to 0.59) | no: not separable |
| Levantine | Maghrebi | 0.54 (0.46 to 0.62) | no: not separable |
| Gulf | Maghrebi | 0.63 (0.55 to 0.73) | no: not separable |

The mean AUC of the six pairs is 0.74 (0.71 to 0.78).

Egyptian against all the other groups, on the test part: AUC 0.94 (0.91 to 0.96). At
the threshold of the fit part, the sensitivity is 0.84 (0.78 to 0.91) on 100 Egyptian
clips, and the specificity is 0.83 (0.79 to 0.87) on 289 clips of the other groups. In
plain words: about one in six clips that are not Egyptian get the verdict
`"Egyptian"`, and about one in six Egyptian clips get `"not Egyptian"`. Thus the
verdict of one clip is an indication, not proof.

The table records its provenance: the corpus and its revision, the clip and speaker
counts of each part, the package versions and the fit. The scripts that made it are in
`evaluation/lect_identification/`.

### Limits

- It is not a dialect classifier. When only the label matters, a classifier on the
  text is better: on 379 test clips, a character n-gram model of the transcript gets a
  mean AUC of 0.965 over the six pairs, and the sound gets 0.741. This comparison has
  379 clips and not 389, because the laboratory code refused 10 test clips by a frame
  rule that the package does not use.
- It hears the pronunciation, not the origin of the speaker. An Egyptian speaker who
  reads Standard Arabic can get `"not Egyptian"`.
- The Egyptian speech is from Egypt. The Levantine speech is from Jordan and Palestine
  only, the Gulf speech from the United Arab Emirates only, and the Maghrebi speech from
  Algeria, Morocco and Mauritania only. Syrian, Lebanese and Saudi speech is not
  tested.
- The measurement has no speech of Standard Arabic and no Tunisian speech.
- A digit or a Latin letter in the text raises `ValueError`.
- The training data of the model holds about 23 % of the rows of the corpus. Which
  rows is not known, so some clips of the measurement can be in it.

## Add a language pair

1. Document the site classes of the pair, as `SITE_CLASSES` in
   `speechonnxmetrics/lect_fidelity/sites.py` does for Portuguese. The scorer refuses a
   pair without classes.
2. Measure a calibration on real speech of both lects with the scripts in
   `evaluation/lect_fidelity/`.

## Tests

The lect-fidelity tests run without the real models. Two one-layer ONNX graphs with the
shapes of the recognisers run the full path of each backend. A stored output of the
Allosaurus feature model tests the numpy frontend. The Allosaurus parity tests download
its export from the pinned revision. The wav2vec2 parity test runs only when
`SPEECHONNXMETRICS_LECT_MODELS` names a directory that holds
`wav2vec2_xlsr53_espeak_cv_ft.onnx`. The synthesised test clips come from Piper voices
fine-tuned from a voice trained on research-only data, so their terms of
redistribution are not clear. Their manifest records the lineage.

---
[← Metrics reference](metrics.md) · [Home](index.md) · [Models and licences →](models.md)
