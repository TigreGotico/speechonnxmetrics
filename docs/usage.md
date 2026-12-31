# Usage
<!-- agent-hint
covers: score and score_batch, the result shape, text metrics, custom metrics, the model cache and GPU providers
source: speechonnxmetrics/api.py, speechonnxmetrics/registry.py, speechonnxmetrics/base.py, speechonnxmetrics/resolver.py
generated: no
verify: python -m pytest -q test/test_docs.py -k "usage.md"
see: cli.md
-->

This page shows the Python API: how to score one clip or a batch, how to read the
result, and how to add your own metric.

## Example

```python
import speechonnxmetrics as s

ref = "test/fixtures/audio/source.wav"
deg = "test/fixtures/audio/facodec_aria.wav"
print(s.score(deg, ["stoi"], ref=ref))  # {'stoi': 0.6620030195244008}
print(s.score_batch([deg, deg], ["stoi"], refs=[ref, ref]))  # [{'stoi': 0.6620030195244008}, {'stoi': 0.6620030195244008}]
```

## `score` and `score_batch`

```python
score(audio, metrics, ref=None, sr=None, providers=None, ref_sr=None) -> dict[str, Any]
score_batch(audios, metrics, refs=None, sr=None, providers=None, ref_sr=None) -> list[dict[str, Any]]
```

`score` scores one item. `score_batch` scores a list of items. The two differ only in
how they report a failure. See [Failures](#failures).

- `audio`: a path, bytes or a numpy array. `sr` gives the sample rate of a raw array.
- `metrics`: the names of registered audio metrics. The names are not case-sensitive.
  An empty list, a duplicate name or the name of a text metric raises `ValueError`.
- `ref` and `refs`: the reference audio. An intrusive metric needs it. `refs` has the
  same length as `audios`.
- `ref_sr`: the sample rate of a raw reference array. The default is `sr`. Set it when
  the two arrays have different rates. An audio file states its own rate.
- `providers`: the onnxruntime execution providers for this call. See
  [GPU inference](#gpu-inference).

`score_batch` resolves each metric name once. An ONNX metric builds its onnxruntime
session on the first item, and the next items use the same session.

## Failures

`score` raises the exception of the failure, with its type: `AudioLoadError` when the
audio or the reference does not load, `SilentAudioError` when a no-reference metric
gets digital silence, or the exception of the metric. The metrics after the failed one
do not run.

```python
try:
    s.score(b"not audio", ["stoi"], ref=ref)
except s.AudioLoadError:
    print("load failed")  # load failed
```

`score_batch` does not stop at a failure. The value of the failed metric for that item
is `None`, and the error message goes under `_errors`. The other metrics and the other
items are scored:

```python
print(s.score_batch([deg, b"not audio"], ["stoi"], refs=[ref, ref])[1]["stoi"])  # None
```

When an item does not load, each metric of that item is `None` and records the load
error.

## Result shape

The result is a flat dict. A metric that gives one value maps its name to the value. A
metric that gives several values adds a dotted name for each:

| Metric | Keys |
| :--- | :--- |
| `audiobox_aesthetics` | `audiobox_aesthetics.ce`, `audiobox_aesthetics.cu`, `audiobox_aesthetics.pc`, `audiobox_aesthetics.pq` |
| `dnsmos` | `dnsmos.sig`, `dnsmos.bak`, `dnsmos.ovrl` |
| `dnsmos_personalized` | `dnsmos_personalized.sig`, `dnsmos_personalized.bak`, `dnsmos_personalized.ovrl` |
| `dnsmos_two_model` | `dnsmos_two_model.sig`, `dnsmos_two_model.bak`, `dnsmos_two_model.ovrl` |
| `nisqa` | `nisqa.mos`, `nisqa.noi`, `nisqa.dis`, `nisqa.col`, `nisqa.loud` |
| `nisqa_dim` | `nisqa_dim.mos`, `nisqa_dim.noi`, `nisqa_dim.dis`, `nisqa_dim.col`, `nisqa_dim.loud` |
| `sigmos` | `sigmos.col`, `sigmos.disc`, `sigmos.loud`, `sigmos.noise`, `sigmos.reverb`, `sigmos.sig`, `sigmos.ovrl` |

## Text metrics

The registry holds the text metrics, so `list_metrics()` and the CLI show them. But
`score()` runs only audio metrics. Call the text metrics from `speechonnxmetrics.asr`:

```python
from speechonnxmetrics import asr

print(asr.wer("the quick brown fox", "the quick brown box"))  # 0.25
print(asr.cer("the quick brown fox", "the quick brown box"))  # 0.05263157894736842
try:
    s.score(ref, ["wer"])
except ValueError as error:
    print(error)  # metric 'wer' is a text metric — call speechonnxmetrics.asr.wer directly
```

The [metrics reference](metrics.md#asr-based-text-metrics) lists the normalizer presets.

## Add a custom metric

A function or an object with the `Metric` call shape can go in the registry. Then
`score`, `score_batch`, `list_metrics` and the CLI use it:

```python
import numpy as np
from speechonnxmetrics import RegistryEntry, register

def rms_dbfs(deg, sr, *, ref=None, ref_sr=None) -> float:
    x = np.asarray(deg, dtype=np.float64)
    return 20.0 * np.log10(float(np.sqrt(np.mean(x ** 2))) or 1e-12)

register(RegistryEntry(
    name="rms_dbfs", kind="audio", intrusive=False, requires_download=False,
    fn=rms_dbfs, range=None, higher_is_better=True,
    description="Signal RMS level in dBFS",
    license="no model",
))
print(s.score(ref, ["rms_dbfs"])["rms_dbfs"])  # -20.73763214588542
```

The `Metric` protocol in `speechonnxmetrics/base.py`:

```python
name: str
sample_rate: int | None      # native rate, or None when the metric takes any rate
intrusive: bool              # True when the metric needs a reference
range: tuple[float, float] | None
higher_is_better: bool
def __call__(self, deg, sr, *, ref=None, ref_sr=None) -> float | dict[str, float]: ...
```

For an ONNX metric, subclass `OnnxMetric`. Set the class attributes, give a
`ModelEntry`, and write `_frontend` (audio to model input) and `_postprocess` (model
output to score). The base class makes the session on the first call, resamples to
`ModelEntry.sample_rate` and downloads the model. The classes in `speechonnxmetrics/mos/`
are examples, and [`examples/custom_metric.py`](../examples/custom_metric.py) runs one.

The `resampler` field of `ModelEntry` names the function that the base class uses to
reach `sample_rate`. The default is `kaiser_resample`. When the reference implementation
of your metric calls torchaudio's `Resample` or `resample` with its default arguments, set
the Hann preset:

```python
from speechonnxmetrics import ModelEntry
from speechonnxmetrics._dsp.resample import hann_resample

entry = ModelEntry(alias="mine", hf_repo="me/mine", hf_file="mine.onnx",
                   sample_rate=16000, resampler=hann_resample)
```

A preset is a function `(x, orig_sr, new_sr)` on mono float32 audio.
`speechonnxmetrics._dsp.resample.sinc_resample` takes the filter width, the rolloff and
the window, so a new preset is one call of it.
`kaiser_best_resample` is `librosa.resample` of librosa 0.8, and `fft_resample` is
`librosa.resample` with `res_type="fft"`. Take them when your reference implementation
calls one of these.

## Model cache and offline use

The import opens no network connection. A no-reference metric downloads nothing when you make
it. It makes its onnxruntime session, and downloads the model, on its first call.

- The weights go in the Hugging Face cache layout under
  `$XDG_DATA_HOME/speechonnxmetrics/hf`, or `~/.local/share/speechonnxmetrics/hf` when
  `XDG_DATA_HOME` is not set.
- The download goes through `huggingface_hub`, so `HF_HUB_OFFLINE` applies to it. The
  package sets its own cache directory, so `HF_HOME` does not move the weights.
- A repo folder in this cache can be a symlink to another place, for example on another
  disk. `huggingface_hub` 1.32.0 and later keeps files in a shared store, `hf/blobs`, and can
  then leave a link that does not resolve. The package puts a copy of the file that you load
  in its place, so that file takes disk space twice.
- PLCMOS and SCOREQ do not come from Hugging Face. They download from the URL where upstream
  publishes them, into `$XDG_DATA_HOME/speechonnxmetrics/url`. A file whose SHA-256 is not the
  pinned one raises `ChecksumError`. `HF_HUB_OFFLINE` does not apply to these models.
- A download of PLCMOS or SCOREQ has 3 tries. A connection that fails or drops, a timeout or a
  5xx answer (a server error) starts the next try, after 1 s and then 3 s. A 4xx answer, a wrong
  checksum, a certificate that is not trusted or an unknown host name ends the download at once.
- `score` raises the error of the last try, for example `HTTPError`, `URLError` or
  `TimeoutError`. These are subclasses of `OSError`. A failed download leaves no file in the cache.
- The timeout is 60 s without data. When the server does not accept the connection, each IP
  address of the server can take 60 s in each try.
- `score_batch` does not remember a failed download. The clip gets `None` for that metric, the
  error goes in `_errors`, and the batch continues. While the server is down, PLCMOS and each
  SCOREQ metric make the 3 tries again for each clip, with 4 s of pauses each time. Fill the
  cache before a long batch, as the code below shows.
- Each model is pinned to a commit or to a SHA-256. [Models](models.md) lists the repos and revisions.
- The metrics with `requires_download=True` download a model. These are the metrics under
  [No-reference MOS](metrics.md#no-reference-mos), with each version of them, and the four SCOREQ
  metrics. The other metrics of `list_metrics()` never download.
  Each SCOREQ file is 378 MB, and the Audiobox-Aesthetics file is 416 MB. All the models of
  `list_metrics()` together take 4.1 GB.
- Each `OnnxMetric` has `.model_info` with `repo_id`, `filename` and `revision`, or with
  `url` and `sha256`. Record
  it next to a score to name the weights that made it.

To fill the cache before an offline run, call each model once. Take speech at 16 kHz that is 2 s
to 12 s long, because `score` stops at the first metric that refuses the clip, and the models
after it do not download. `dnsmos_p808_speechmos` refuses another rate, `dnsmos_two_model` a clip
under 2 s, and `plcmos_v1_intrusive` a clip above 12.272 s.

```python
downloadable = [e.name for e in s.list_metrics(requires_download=True)]
clip = "test/fixtures/audio/demo/source.wav"  # 16 kHz, 10.7 s
s.score(clip, downloadable, ref=clip)  # some of these metrics need a reference
```

## GPU inference

The ONNX metrics run on `CPUExecutionProvider` by default. To use a GPU, install
`onnxruntime-gpu` with a matching CUDA and cuDNN, then set the providers in one of two
ways:

- Set `SPEECHONNXMETRICS_PROVIDERS` to a comma-separated list, for example
  `CUDAExecutionProvider,CPUExecutionProvider`. Each ONNX session in the process reads
  it. Use it for the CLI and for code that you cannot change.
- Pass `providers=` to `score()`, `score_batch()` or an `OnnxMetric` constructor. It
  has priority over the environment variable. The numpy metrics ignore it.

The package keeps only the providers that `onnxruntime.get_available_providers()`
lists. When the list does not hold `CPUExecutionProvider`, the package adds it at
the end.

A provider that is not available, for example a misspelled name, does not raise an
error. The package drops it and gives a `RuntimeWarning` when it builds the session.
The warning names the dropped provider and the available providers. This applies to
`providers=` and to `SPEECHONNXMETRICS_PROVIDERS`.

---
[← Choosing metrics](choosing.md) · [Home](index.md) · [CLI →](cli.md)
