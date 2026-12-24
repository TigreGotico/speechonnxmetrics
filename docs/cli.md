# CLI reference
<!-- agent-hint
covers: the speechonnxmetrics command, its score and list subcommands, flags and exit status
source: speechonnxmetrics/cli.py, pyproject.toml [project.scripts]
generated: no
verify: diff <(speechonnxmetrics score --help) <(sed -n '/^\$ speechonnxmetrics score --help/,/^```/p' docs/cli.md | sed '1d;$d')
see: metrics.md
-->

This page shows the `speechonnxmetrics` command. The install adds it as a console
script with the entry point `speechonnxmetrics.cli:main`. You can also run
`python -m speechonnxmetrics.cli`. The command has two subcommands, `score` and
`list`. The examples use the fixture clips in the repository.

```
$ speechonnxmetrics --help
usage: speechonnxmetrics [-h] [--version] {score,list} ...

positional arguments:
  {score,list}
    score       score one or more audio files
    list        list available metrics

options:
  -h, --help    show this help message and exit
  --version     show program's version number and exit
```

## `score`

```
$ speechonnxmetrics score --help
usage: speechonnxmetrics score [-h] [--ref REF] --metrics METRICS [--sr SR]
                               [--json]
                               audio [audio ...]

positional arguments:
  audio              degraded audio file(s) to score

options:
  -h, --help         show this help message and exit
  --ref REF          reference audio file (required for intrusive metrics)
  --metrics METRICS  comma-separated metric names
  --sr SR            sample rate hint for raw input
  --json             emit JSON instead of a table
```

- `--metrics` takes comma-separated audio metric names. Text metrics are not scored here.
- `--ref` is required when any chosen metric is intrusive, and applies to every positional `audio` argument.
- Output is a table by default, one row per file, one column per flattened metric key.
- `--json` emits a `{path: result}` object instead of a table.

- Exit status is `1` on a resolution error, or when any item recorded a per-file `_errors` entry.
- On a partial error, successful rows still print and errors go to stderr.

### Examples

Intrusive metrics with a reference:

```
$ speechonnxmetrics score test/fixtures/audio/facodec_aria.wav \
      --ref test/fixtures/audio/source.wav --metrics stoi,mcd,si_sdr
audio                                 mcd                si_sdr               stoi
test/fixtures/audio/facodec_aria.wav  10.45972843367896  -26.937894650414812  0.6620030195244008
```

JSON output:

```
$ speechonnxmetrics score test/fixtures/audio/facodec_aria.wav \
      --ref test/fixtures/audio/source.wav --metrics stoi --json
{
  "test/fixtures/audio/facodec_aria.wav": {
    "stoi": 0.6620030195244008
  }
}
```

A no-reference MOS metric needs no `--ref`. It downloads its model on the first run:

```
$ speechonnxmetrics score test/fixtures/audio/source.wav --metrics utmos --json
```

## `list`

```
$ speechonnxmetrics list --help
usage: speechonnxmetrics list [-h] [--json]
                              [--commercial-use {yes,no,unknown}]

options:
  -h, --help            show this help message and exit
  --json                emit JSON instead of a table
  --commercial-use {yes,no,unknown}
                        only the metrics whose model licence gives this
                        answer; the licence of a base model or of training
                        data is not part of it
```

```
$ speechonnxmetrics list
name                   kind   intrusive  requires_download  license          commercial_use
audiobox_aesthetics    audio  False      True               CC-BY-4.0        yes           
cer                    text   True       False              no model         yes           
dnsmos                 audio  False      True               MIT              yes           
dnsmos_p808            audio  False      True               MIT              yes           
dnsmos_p808_speechmos  audio  False      True               MIT              yes           
dnsmos_personalized    audio  False      True               MIT              yes           
dnsmos_two_model       audio  False      True               MIT              yes           
estoi                  audio  True       False              no model         yes           
log_f0_rmse            audio  True       False              no model         yes           
lsd                    audio  True       False              no model         yes           
mcd                    audio  True       False              no model         yes           
mel_l1                 audio  True       False              no model         yes           
mer                    text   True       False              no model         yes           
msd                    audio  True       False              no model         yes           
nisqa                  audio  False      True               CC-BY-NC-SA-4.0  no            
nisqa_dim              audio  False      True               CC-BY-NC-SA-4.0  no            
nisqa_mos_only         audio  False      True               CC-BY-NC-SA-4.0  no            
nisqa_tts              audio  False      True               CC-BY-NC-SA-4.0  no            
plcmos                 audio  False      True               MIT              yes           
plcmos_v0              audio  True       True               MIT              yes           
plcmos_v1              audio  False      True               MIT              yes           
plcmos_v1_intrusive    audio  True       True               MIT              yes           
plcmos_v2              audio  False      True               MIT              yes           
plcmos_v2_val          audio  False      True               MIT              yes           
scoreq                 audio  False      True               CC-BY-NC-4.0     no            
scoreq_ref             audio  True       True               CC-BY-NC-4.0     no            
scoreq_ref_synthetic   audio  True       True               CC-BY-NC-4.0     no            
scoreq_synthetic       audio  False      True               CC-BY-NC-4.0     no            
sdr                    audio  True       False              no model         yes           
si_sdr                 audio  True       False              no model         yes           
sigmos                 audio  False      True               MIT              yes           
snr                    audio  True       False              no model         yes           
stoi                   audio  True       False              no model         yes           
utmos                  audio  False      True               MIT              yes           
utmost                 audio  False      True               CC-BY-NC-4.0     no            
visqol_audio           audio  True       False              Apache-2.0       yes           
visqol_speech          audio  True       False              Apache-2.0       yes           
vuv_error              audio  True       False              no model         yes           
wer                    text   True       False              no model         yes           
wil                    text   True       False              no model         yes           
wip                    text   True       False              no model         yes           
```

`license` is the licence of the model that the metric runs, and `no model` for a metric
that runs none. `commercial_use` is `yes`, `no` or `unknown`. `--commercial-use yes`
lists only the metrics whose model permits commercial use. The licence of a base model or of
training data is not part of these values.

The list holds the metrics of the registry. It does not include
[speaker similarity](metric-guides/speaker-similarity.md), for which you select the model, or
the phone recognisers of [lect fidelity](lect-fidelity.md). The default recogniser,
`allosaurus`, is GPL-3.0, and `arabic_aligner` is CC BY-NC 4.0 (NonCommercial). See
[models.md](models.md#phone-recognisers-for-lect-fidelity).

`--json` emits the same rows as an array of
`{name, kind, intrusive, requires_download, license, commercial_use, license_url}`
objects. `license_url` is the page on which the publisher of the model states the licence.

---
[← Usage](usage.md) · [Home](index.md) · [Metrics reference →](metrics.md)
