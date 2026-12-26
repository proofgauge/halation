"""Exercise the complete display transform independently of the LUT exporter."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from halation import cli
from halation.batch import run_batch
from halation.io import load_image, save_image
from halation.lut import (
    CubeLUT,
    apply_lut,
    export_stock_lut,
    identity_lut,
    load_cube,
    write_cube,
)
from halation.pipeline import GradeParams, grade_frame
from halation.stocks import list_stocks

# Isolate only the color transform, overriding the optical defaults on every stock.
NEUTRAL = dict(halation=0, grain=0, weave=0, ca=0, vignette=0)
# R changes fastest on disk. Exchange the red and blue channels.
SWAP = """LUT_3D_SIZE 2
0 0 0
0 0 1
0 1 0
0 1 1
1 0 0
1 0 1
1 1 0
1 1 1
"""


def _chart():
    x = np.linspace(0, 1, 256, dtype=np.float32)
    colors = np.stack([x, np.roll(x, 17), x[::-1]], axis=-1)
    gray = np.repeat(x[:, None], 3, axis=1)
    return np.stack([colors, gray])


def test_identity_lut_preserves_gray_and_color_ramps():
    chart = _chart()
    params = GradeParams("kodak-2383", lut=identity_lut(), **NEUTRAL)
    result = grade_frame(chart, params)
    np.testing.assert_allclose(result, chart, atol=5e-7, rtol=0)
    np.testing.assert_array_equal(np.rint(result * 255), np.rint(chart * 255))


def test_external_cube_cli_swaps_channels_exactly(tmp_path: Path):
    src, dst = tmp_path / "in.png", tmp_path / "out.png"
    save_image(src, _chart())
    cube = tmp_path / "swap.cube"
    cube.write_text(SWAP, encoding="utf-8")
    flags = [flag for name in NEUTRAL for flag in ("--" + name, "0")]
    args = ["grade", "--lut", str(cube), "--in", str(src), "--out", str(dst)]
    assert cli.main(args + flags) == 0
    np.testing.assert_array_equal(load_image(dst), load_image(src)[..., ::-1])


@pytest.mark.parametrize("stock", [s.id for s in list_stocks()])
def test_baked_color_matches_direct_grade_on_grid(tmp_path: Path, stock):
    # Includes high-luminance colors that exercise highlight expansion.
    axis = np.linspace(0, 1, 9, dtype=np.float32)
    src = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(9, -1, 3)
    settings = dict(temp=0.12, exposure=-0.35, tint=0.13, contrast=1.1, saturation=0.91)
    expected = grade_frame(src, GradeParams(stock, **NEUTRAL, **settings))
    path = tmp_path / "look.cube"
    write_cube(path, export_stock_lut(stock, size=9, **settings))
    actual = grade_frame(src, GradeParams(stock, lut_path=str(path), **NEUTRAL))
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)


def test_large_noncontiguous_frame_matches_scipy_interpolation():
    rng = np.random.default_rng(57)
    src = rng.random((257, 545, 3), dtype=np.float32)[:, ::-1]
    table = rng.random((9, 9, 9, 3), dtype=np.float32)
    axis = np.linspace(0, 1, 9)
    reference = RegularGridInterpolator((axis, axis, axis), table)
    actual = apply_lut(src, CubeLUT(9, table))
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, reference(src[..., ::-1]), atol=4e-7, rtol=0)


def test_domain_mapping_clamps_to_declared_bounds(tmp_path: Path):
    src = tmp_path / "custom.cube"
    src.write_text(
        '\ufeffTITLE "Example #1"\nDOMAIN_MIN -1 0 1 # lower\nDOMAIN_MAX 1 0.0000001 3\n' + SWAP,
        encoding="utf-8",
    )
    lut = load_cube(src)
    assert lut.title == "Example #1"
    out = tmp_path / "roundtrip.cube"
    write_cube(out, lut)
    inputs = [[-0.5, 5e-8, 2.5], [-5, 9, 8], [2, -1, 0]]
    expected = [[0.75, 0.5, 0.25], [1, 1, 0], [0, 0, 1]]
    np.testing.assert_allclose(apply_lut(inputs, load_cube(out)), expected, atol=1e-6)


@pytest.mark.parametrize(
    "bad_lut",
    [
        "LUT_3D_SIZE\n",
        "LUT_3D_SIZE 1\n0 0 0\n",
        "DOMAIN_MAX 1 0 1\n" + SWAP,
        "DOMAIN_MIN 0 nan 0\n" + SWAP,
        "LUT_3D_INPUT_RANGE 0\n" + SWAP,
        SWAP.replace("1 1 1", "1 inf 1"),
        SWAP + "1 2\n",
        SWAP + "LUT_3D_SIZE 2\n",
    ],
)
def test_invalid_lut_fails_before_output(tmp_path: Path, bad_lut):
    src, dst = tmp_path / "src.png", tmp_path / "existing.png"
    save_image(src, _chart())
    dst.write_bytes(b"keep")
    path = tmp_path / "bad.cube"
    path.write_text(bad_lut, encoding="utf-8")
    assert cli.main(["grade", "--in", str(src), "--out", str(dst), "--lut", str(path)]) == 1
    assert dst.read_bytes() == b"keep"


def test_video_uses_one_cube_for_all_frames(tmp_path: Path, monkeypatch):
    cube = tmp_path / "swap.cube"
    cube.write_text(SWAP, encoding="utf-8")

    def frames(_src):
        yield _chart()
        # The look at the beginning of the render should apply to both frames.
        cube.write_text("invalid", encoding="utf-8")
        yield _chart()

    writer = MagicMock()

    def open_writer(path, *args, **kwargs):
        path.write_bytes(b"mock video")
        return writer

    monkeypatch.setattr(cli, "probe_video", lambda _: {"has_audio": False, "fps": 24})
    monkeypatch.setattr(cli, "iter_video_frames", frames)
    monkeypatch.setattr(cli, "VideoWriter", open_writer)
    params = GradeParams("kodak-2383", lut_path=str(cube), **NEUTRAL)
    cli.grade_path("input.mp4", tmp_path / "output.mp4", params)
    calls = writer.__enter__.return_value.write.call_args_list
    assert len(calls) == 2
    for call in calls:
        np.testing.assert_allclose(call.args[0], _chart()[..., ::-1], atol=5e-7)
    assert params.lut is None


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_keeps_in_memory_lut(tmp_path: Path, workers):
    src, dst = tmp_path / "in", tmp_path / "out"
    save_image(src / "ramp.png", _chart())
    params = GradeParams("fuji-eterna", lut=identity_lut(2), **NEUTRAL)
    assert run_batch(src, dst, params, workers=workers)["ok"] == 1
    np.testing.assert_array_equal(load_image(dst / "ramp.png"), load_image(src / "ramp.png"))
