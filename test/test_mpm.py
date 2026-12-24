"""The MPM front end against TTSDS2's own code (fixtures/generate_mpm_fixture.py)."""
import runpy
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp import mpm

FIXTURES = Path(__file__).parent / "fixtures"
GENERATOR = runpy.run_path(str(FIXTURES / "generate_mpm_fixture.py"))
SIGNALS = GENERATOR["signals"]()
EXPECTED = np.load(FIXTURES / "mpm_fixture.npz")


@pytest.mark.parametrize("name", list(SIGNALS))
def test_model_input_matches_upstream(name):
    got = mpm.mpm_input(SIGNALS[name])
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, EXPECTED[f"{name}.input"])


@pytest.mark.parametrize("name", list(SIGNALS))
def test_rms_energy_matches_librosa(name):
    np.testing.assert_array_equal(mpm.rms_energy(SIGNALS[name]), EXPECTED[f"{name}.energy"])


@pytest.mark.parametrize("feature, low, high", [("pitch", 50, 300), ("energy", 0, 0.2)])
def test_bucket_edges_match_torch(feature, low, high):
    np.testing.assert_array_equal(mpm._BINS, EXPECTED["bins"])
    got = mpm.bucket(GENERATOR["edge_values"](), low, high)
    np.testing.assert_array_equal(got, EXPECTED[f"edges.{feature}"])


def test_the_pitch_is_not_shifted_by_its_floor():
    """Upstream divides by the width of the range only."""
    np.testing.assert_array_equal(mpm.bucket([0, 50, 300, 1000], 50, 300), [26, 26, 128, 128])


def test_a_long_clip_is_cut_to_1000_frames():
    assert mpm.mpm_input(np.zeros(13 * 22050, dtype=np.float32)).shape == (1, 3, 1000)


def test_an_empty_clip_gives_one_frame():
    np.testing.assert_array_equal(
        mpm.mpm_input(np.zeros(0, dtype=np.float32)), [[[26], [0], [0]]])
