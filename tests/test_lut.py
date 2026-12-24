from pathlib import Path

import numpy as np

from halation.cli import main
from halation.lut import (
    apply_lut,
    color_transform_srgb,
    export_stock_lut,
    identity_lut,
    load_cube,
    write_cube,
)
from halation.pipeline import GradeParams, grade_frame


def _chart() -> np.ndarray:
    img = np.zeros((24, 32, 3), dtype=np.float32)
    img[:, :8] = (0.08, 0.08, 0.09)
    img[:, 8:16] = (0.45, 0.32, 0.26)
    img[:, 16:24] = (0.85, 0.80, 0.70)
    img[:, 24:] = (0.95, 0.20, 0.15)
    return img


def test_identity_lut_is_near_identity():
    src = _chart()
    out = apply_lut(src, identity_lut(17))
    assert np.allclose(out, src, atol=1e-5)


def test_cube_write_load_roundtrip(tmp_path: Path):
    lut = export_stock_lut("kodak-2383", size=9, exposure=0.2, temp=0.1, tint=-0.05)
    path = tmp_path / "kodak-2383.cube"
    write_cube(path, lut)
    text = path.read_text(encoding="utf-8")
    assert "LUT_3D_SIZE 9" in text
    assert text.count("\n") >= 9 * 9 * 9
    loaded = load_cube(path)
    assert loaded.size == 9
    assert np.allclose(loaded.table, lut.table, atol=2e-6)
    # Grid points survive a write/load/apply round-trip.
    axis = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    sample = np.stack(np.meshgrid(axis, axis, axis, indexing="ij")[::-1], axis=-1)
    assert np.allclose(apply_lut(sample, loaded), lut.table, atol=2e-5)


def test_exported_lut_matches_stock_on_lattice():
    size = 9
    lut = export_stock_lut("fuji-eterna", size=size)
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    lattice = np.stack([rr, gg, bb], axis=-1)
    direct = color_transform_srgb(lattice, "fuji-eterna")
    via_lut = apply_lut(lattice, lut)
    assert np.allclose(via_lut, direct, atol=1e-5)


def test_trilinear_lut_grade_keeps_spatial_pipeline():
    src = _chart()
    lut = export_stock_lut("cinestill-800t", size=11)
    plain = grade_frame(
        src,
        GradeParams(stock="cinestill-800t", lut=lut, halation=0.0, grain=0.0, weave=0.0, ca=0.0),
    )
    optical = grade_frame(
        src,
        GradeParams(stock="cinestill-800t", lut=lut, halation=1.0, grain=0.4, weave=0.0, ca=0.2),
    )
    assert plain.shape == src.shape
    assert not np.allclose(plain, src, atol=1e-3)
    assert not np.allclose(optical, plain, atol=1e-3)


def test_export_lut_cli(tmp_path: Path):
    out = tmp_path / "eterna.cube"
    code = main(
        [
            "export-lut",
            "--stock",
            "fuji-eterna",
            "--size",
            "5",
            "--out",
            str(out),
            "--exposure",
            "0.25",
            "--temp",
            "-0.1",
        ]
    )
    assert code == 0
    loaded = load_cube(out)
    assert loaded.size == 5
