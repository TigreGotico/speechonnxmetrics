"""Docs check: figure data, measured numbers, code examples and relative links.

A ``python`` block runs when one of its lines is ``print(<expr>)  # <expected>``. The
check compares ``str(<expr>)`` with ``<expected>``, and compares numbers with a
relative tolerance of 1e-6. Blocks of one page run in order in one process, from the
repository root, without the network: the clips that a page downloads from this repository
come from the working tree.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import runpy
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.response import addinfourl

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = [ROOT / "README.md", *sorted(DOCS.rglob("*.md"))]
FIGURES = sorted(p for p in (DOCS / "img").glob("plot_*.py") if p.name != "plot_style.py")
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
CHECK = re.compile(r"^(\s*)print\((.*)\)\s+# (.+)$")
OWN_FILE = re.compile(r"https://raw\.githubusercontent\.com/TigreGotico/speechonnxmetrics/([^/]+)/(.+)")
#: refs whose files the working tree stands for: the branch, and the commit that the README pins
OWN_REFS = ("dev", "4210419")
LINK = re.compile(r"\]\(([^)\s]+)\)|(?:src|srcset)=\"([^\"]+)\"")


def page_id(path: Path) -> str:
    return str(path.relative_to(ROOT))


def same(value, expected) -> bool:
    if isinstance(value, bool) or isinstance(expected, bool):
        return value == expected
    if isinstance(expected, (int, float)) and not isinstance(value, (str, bytes)):
        try:
            return math.isclose(float(value), expected, rel_tol=1e-6, abs_tol=1e-9)
        except TypeError:
            return False
    if isinstance(expected, dict) and isinstance(value, dict):
        return value.keys() == expected.keys() and all(same(value[k], expected[k]) for k in expected)
    if isinstance(expected, (list, tuple)) and isinstance(value, (list, tuple)):
        return len(value) == len(expected) and all(same(v, e) for v, e in zip(value, expected))
    return value == expected


def check(value, expected: str, where: str) -> None:
    if str(value) == expected:
        return
    try:
        literal = ast.literal_eval(expected)
    except (ValueError, SyntaxError):
        literal = None
    assert literal is not None and same(value, literal), f"{where}: printed {value!r}, the page says {expected}"


def runnable_blocks(path: Path) -> list[str]:
    blocks = BLOCK.findall(path.read_text(encoding="utf-8"))
    return [b for b in blocks if any(CHECK.match(line) for line in b.splitlines())]


class OwnFiles(urllib.request.HTTPSHandler):
    """Reads the raw GitHub URLs of this repository from the working tree."""

    def https_open(self, req):
        own = OWN_FILE.fullmatch(req.full_url)
        if own is None:
            raise RuntimeError(f"a docs example must run without the network, and this one opens {req.full_url}")
        ref, name = own.groups()
        if ref not in OWN_REFS:
            raise RuntimeError(f"a docs example names the ref {ref!r}; the working tree stands only for {OWN_REFS}")
        response = addinfourl(open(ROOT / name, "rb"), {}, req.full_url, 200)
        response.msg = "OK"  # urllib reads it on each HTTP response
        return response


def refuse_connection(event: str, args: tuple) -> None:
    if event == "socket.getaddrinfo":
        raise RuntimeError(f"a docs example must run without the network, and this one connects to {args[0]}:{args[1]}")


def go_offline() -> None:
    urllib.request.install_opener(urllib.request.build_opener(OwnFiles))
    sys.addaudithook(refuse_connection)


def program(path: Path) -> str:
    """The page's runnable blocks as one script, each checked print turned into a ``check`` call."""
    lines = [
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r})",
        "from test_docs import check, go_offline",
        "go_offline()",
    ]
    for n, block in enumerate(runnable_blocks(path), 1):
        for i, line in enumerate(block.splitlines(), 1):
            m = CHECK.match(line)
            if m:
                indent, expr, expected = m.groups()
                line = f"{indent}check({expr}, {expected!r}, {f'{page_id(path)} block {n} line {i}'!r})"
            lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize("path", PAGES, ids=page_id)
def test_examples(path: Path) -> None:
    """Each page runs in its own process, so a metric that a page registers stays on that page."""
    if not runnable_blocks(path):
        return
    run = subprocess.run([sys.executable, "-c", program(path)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]


@pytest.mark.parametrize("url", ["https://example.org/clip.wav", "http://example.org/clip.wav"])
def test_an_example_cannot_use_the_network(url: str) -> None:
    code = f"from test_docs import go_offline; go_offline(); import urllib.request; urllib.request.urlopen({url!r})"
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "test", capture_output=True, text=True)
    assert run.returncode == 1
    assert "RuntimeError: a docs example must run without the network" in run.stderr
    assert "example.org" in run.stderr


def test_an_example_cannot_read_another_ref() -> None:
    url = "https://raw.githubusercontent.com/TigreGotico/speechonnxmetrics/deadbeef/README.md"
    code = f"from test_docs import go_offline; go_offline(); import urllib.request; urllib.request.urlopen({url!r})"
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "test", capture_output=True, text=True)
    assert run.returncode == 1, "the working tree was served for the ref deadbeef"
    assert "names the ref 'deadbeef'" in run.stderr


@pytest.mark.parametrize("path", PAGES, ids=page_id)
def test_links(path: Path) -> None:
    text = re.sub(r"```.*?```|<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
    for groups in LINK.findall(text):
        target = (groups[0] or groups[1]).split("#")[0]
        if not target or re.match(r"[a-z]+:", target):
            continue
        assert (path.parent / target).exists(), f"{page_id(path)}: broken link {target}"


@pytest.mark.parametrize("script", FIGURES, ids=lambda p: p.name)
def test_figure_data(script: Path) -> None:
    stem = script.stem.removeprefix("plot_").replace("_", "-")
    data = DOCS / "img" / f"{stem}.json"
    committed = data.read_bytes()
    env = {**os.environ, "DOCS_FIGURES_DATA_ONLY": "1"}
    try:
        subprocess.run([sys.executable, str(script)], check=True, cwd=ROOT, env=env)
        assert data.read_bytes() == committed, f"{data.name} differs from a fresh read: run {script.name}"
    finally:
        data.write_bytes(committed)


def test_lect_auc_table_and_alt_text() -> None:
    page = (DOCS / "lect-fidelity.md").read_text(encoding="utf-8")
    clul, accents = "CLUL spoken varieties held-out recordings", "compare-accents-pt"
    for row in json.loads((DOCS / "img" / "lect-auc.json").read_text(encoding="utf-8")):
        cells = [f"{row[c]['auc']:.2f} ({row[c]['auc_95ci'][0]:.2f} to {row[c]['auc_95ci'][1]:.2f})" for c in (clul, accents)]
        line = f"| `{row['backend']}` | `{row['provider']}` | {cells[0]} | {cells[1]} |"
        assert line in page, f"missing table row: {line}"
        alt = f"{row['backend']} with {row['provider']} {row[clul]['auc']:.2f}"
        assert alt in page, f"missing alt text value: {alt}"


def test_metric_count() -> None:
    import speechonnxmetrics as s

    count = f"{len(s.list_metrics())} metrics"
    for name in ("README.md", "docs/index.md"):
        assert count in (ROOT / name).read_text(encoding="utf-8"), f"{name} does not say {count}"


@pytest.mark.models
def test_the_cache_example_of_the_usage_page_scores_each_downloadable_metric() -> None:
    """A metric that refuses the clip stops the example before the later models download."""
    block, = [b for b in BLOCK.findall((DOCS / "usage.md").read_text(encoding="utf-8")) if "downloadable =" in b]
    code = block.replace("s.score(clip", "scores = s.score(clip") + (
        "missing = [n for n in downloadable if not any(k.split('.')[0] == n for k in scores)]\n"
        "assert downloadable and not missing, missing\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", "import speechonnxmetrics as s\n" + code], cwd=ROOT, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr[-3000:]


def test_examples_have_no_absolute_home_paths() -> None:
    scripts = sorted((ROOT / "examples").rglob("*.py"))
    assert scripts, "no example scripts found"
    hits = [
        f"{page_id(path)}:{n}: {line.strip()}"
        for path in scripts
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "/home/" in line
    ]
    assert not hits, "\n".join(hits)


def test_tutorial_06_mcd_uses_the_source_sample_rate(monkeypatch, capsys) -> None:
    import speechonnxmetrics as s
    from speechonnxmetrics import speaker
    from speechonnxmetrics._dsp.audio import load_audio

    demo = ROOT / "test" / "fixtures" / "audio" / "demo"
    source, sr = load_audio(demo / "source.wav")
    conv, _ = load_audio(demo / "chatterbox__aria.wav", target_sr=sr)
    expected = s.score(conv, ["mcd"], ref=source, sr=sr)["mcd"]
    score = s.score
    # Constants replace the two metrics that download a model.
    monkeypatch.setattr(speaker, "speaker_similarity", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(
        s, "score", lambda audio, metrics, **kw: {"utmos": 0.0} if metrics == ["utmos"] else score(audio, metrics, **kw)
    )
    runpy.run_path(str(ROOT / "examples" / "tutorials" / "06_voice_conversion.py"))
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("chatterbox"))
    assert float(row.split()[-2]) == pytest.approx(expected, abs=0.01)


def test_tutorial_06_measures_every_mcd_at_one_rate(monkeypatch) -> None:
    import speechonnxmetrics as s
    from speechonnxmetrics import speaker
    from speechonnxmetrics.intrusive import cepstral

    rates = []
    score, mel_cepstra = s.score, cepstral._mel_cepstra

    def record_rate(audio, sr, *args):
        rates.append(sr)
        return mel_cepstra(audio, sr, *args)

    # Constants replace the two metrics that download a model.
    monkeypatch.setattr(speaker, "speaker_similarity", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(
        s, "score", lambda audio, metrics, **kw: {"utmos": 0.0} if metrics == ["utmos"] else score(audio, metrics, **kw)
    )
    monkeypatch.setattr(cepstral, "_mel_cepstra", record_rate)
    runpy.run_path(str(ROOT / "examples" / "tutorials" / "06_voice_conversion.py"))
    assert len(rates) == 4  # source and conversion, for two systems
    assert len(set(rates)) == 1, rates
