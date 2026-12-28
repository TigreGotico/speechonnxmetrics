"""The TTSDS2 d-vector against upstream's own code (fixtures/generate_dvector_fixture.py)."""
import pickle
import runpy
import zipfile
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics.resolver import ChecksumError, download_url
from speechonnxmetrics.speaker.dvector import DVECTOR, WEIGHT_SHAPES, DVector, load_weights

FIXTURES = Path(__file__).parent / "fixtures"
GENERATOR = runpy.run_path(str(FIXTURES / "generate_dvector_fixture.py"))
SIGNALS = GENERATOR["signals"]()
EXPECTED = np.load(FIXTURES / "dvector_fixture.npz")


def checkpoint(path: Path, weights: dict, extra: dict | None = None) -> str:
    """A zip in the layout of the pinned checkpoint."""
    with zipfile.ZipFile(path, "w") as archive:
        for key, name in enumerate(WEIGHT_SHAPES):
            archive.writestr(f"model/data/{key}", weights[name].tobytes())
        for member, data in (extra or {}).items():
            archive.writestr(f"model/{member}", data)
    return str(path)


def assert_embeddings(model: DVector, name: str, suffix: str) -> None:
    got, expected = model(SIGNALS[name]), EXPECTED[f"{name}.{suffix}"]
    assert got.dtype == np.float32
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-4)


@pytest.fixture(scope="module")
def random_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("dvector") / "random.pt"
    return DVector(checkpoint(path, GENERATOR["random_weights"](WEIGHT_SHAPES)))


@pytest.mark.parametrize("name", list(SIGNALS))
def test_matches_upstream_with_random_weights(random_model, name):
    assert_embeddings(random_model, name, "random")


@pytest.mark.models
@pytest.mark.parametrize("name", list(SIGNALS))
def test_matches_upstream_with_the_published_weights(name):
    assert_embeddings(DVector(), name, "weights")


def test_window_counts_of_upstream():
    assert [len(EXPECTED[f"{n}.random"]) for n in ("no_window", "one_window", "two_windows")] == [0, 1, 2]


class _Touch:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return Path.touch, (self.path,)


def test_a_hostile_pickle_does_not_run(tmp_path):
    marker = tmp_path / "ran"
    hostile = pickle.dumps(_Touch(marker))
    path = checkpoint(
        tmp_path / "hostile.pt", GENERATOR["random_weights"](WEIGHT_SHAPES),
        {"data.pkl": hostile, "constants.pkl": hostile},
    )
    assert len(load_weights(path)) == 16
    assert not marker.exists()
    pickle.loads(hostile)  # the payload is live
    assert marker.exists()


def test_a_storage_of_another_size_is_refused(tmp_path):
    weights = GENERATOR["random_weights"](WEIGHT_SHAPES)
    weights["linear.bias"] = np.zeros(2, dtype=np.float32)
    with pytest.raises(ValueError, match="linear.bias"):
        load_weights(checkpoint(tmp_path / "short.pt", weights))


def test_a_file_with_another_digest_is_refused(tmp_path):
    source = tmp_path / "dvector.pt"
    source.write_bytes(b"not the pinned file")
    with pytest.raises(ChecksumError):
        download_url(source.as_uri(), str(tmp_path / "cache"), DVECTOR.sha256)


def test_the_licence_of_the_weights_is_unknown():
    assert DVector.model.license == "unknown"
    assert "8ce85ad9e1072a542dc2a6735932a991ebf6e442" in DVector.model.url
