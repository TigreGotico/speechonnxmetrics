"""WORLD F0 against pyworld and TTSDS2's PitchMeasure (fixtures/generate_world_f0_fixture.py)."""
import runpy
from pathlib import Path

import numpy as np
import pytest

from speechonnxmetrics._dsp.world import dio, stonemask, ttsds_f0

FIXTURES = Path(__file__).parent / "fixtures"
SIGNALS = runpy.run_path(str(FIXTURES / "generate_world_f0_fixture.py"))["signals"]()
EXPECTED = np.load(FIXTURES / "world_f0_fixture.npz")


def assert_same_f0(got, expected):
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got == 0, expected == 0)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", list(SIGNALS))
def test_dio_and_stonemask_match_pyworld(name):
    x, fs = SIGNALS[name]
    f0, times = dio(x, fs, frame_period=256 / 22050 * 1000)
    assert_same_f0(f0, EXPECTED[f"{name}.dio"])
    assert_same_f0(stonemask(x, fs, f0, times), EXPECTED[f"{name}.stonemask"])


@pytest.mark.parametrize("name", [n for n, (_, fs) in SIGNALS.items() if fs == 22050])
def test_ttsds_f0_matches_upstream(name):
    got, expected = ttsds_f0(SIGNALS[name][0]), EXPECTED[f"{name}.ttsds"]
    assert got.dtype == expected.dtype == np.float32
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("samples", [0, 100, 22050])
def test_no_voiced_frame_gives_the_upstream_floor(samples):
    contour = ttsds_f0(np.zeros(samples, dtype=np.float32))
    assert contour.size == int(1000.0 * samples / 22050 / (256 / 22050 * 1000)) + 1
    assert np.all(contour == np.float32(1e-6))


def test_long_clip_is_cut_to_1000_frames():
    assert ttsds_f0(np.zeros(12 * 22050, dtype=np.float32)).size == 1000


@pytest.mark.xfail(strict=True, reason="a 2-D input is not refused")
@pytest.mark.parametrize("shape", [(2, 22050), (22050, 1)])
def test_a_2d_input_is_refused(shape):
    with pytest.raises(ValueError, match="mono"):
        ttsds_f0(np.zeros(shape, dtype=np.float32))
