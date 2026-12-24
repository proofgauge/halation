from pathlib import Path

import numpy as np

from halation.cli import main
from halation.io import load_image, save_image
from halation.pipeline import GradeParams, grade_frame
from halation.preset import load_preset, save_preset


def _frame() -> np.ndarray:
    rng = np.random.default_rng(7)
    img = rng.random((96, 128, 3), dtype=np.float32) * 0.4
    img[20:40, 20:40] = 0.95
    return img.astype(np.float32)


def test_exposure_temp_tint_contrast_saturation_change_grade():
    src = _frame()
    base = grade_frame(src, GradeParams(stock="kodak-2383", weave=0.0, grain=0.0, halation=0.0))
    variants = [
        GradeParams(stock="kodak-2383", weave=0.0, grain=0.0, halation=0.0, exposure=0.8),
        GradeParams(stock="kodak-2383", weave=0.0, grain=0.0, halation=0.0, temp=0.6),
        GradeParams(stock="kodak-2383", weave=0.0, grain=0.0, halation=0.0, tint=-0.5),
        GradeParams(stock="kodak-2383", weave=0.0, grain=0.0, halation=0.0, contrast=1.4),
        GradeParams(stock="kodak-2383", weave=0.0, grain=0.0, halation=0.0, saturation=0.4),
    ]
    for params in variants:
        out = grade_frame(src, params)
        assert not np.allclose(out, base, atol=1e-3)


def test_halation_threshold_radius_and_grain_size():
    src = _frame()
    a = grade_frame(
        src,
        GradeParams(
            stock="cinestill-800t",
            weave=0.0,
            grain=0.0,
            halation=1.0,
            halation_threshold=0.4,
            halation_radius=0.7,
        ),
    )
    b = grade_frame(
        src,
        GradeParams(
            stock="cinestill-800t",
            weave=0.0,
            grain=0.0,
            halation=1.0,
            halation_threshold=0.85,
            halation_radius=1.8,
        ),
    )
    assert not np.allclose(a, b, atol=1e-3)
    g1 = grade_frame(
        src,
        GradeParams(stock="trix-400", weave=0.0, grain=0.8, grain_size=0.6, halation=0.0),
    )
    g2 = grade_frame(
        src,
        GradeParams(stock="trix-400", weave=0.0, grain=0.8, grain_size=1.8, halation=0.0),
    )
    assert not np.allclose(g1, g2, atol=1e-3)


def test_ca_and_vignette_cli(tmp_path: Path):
    src = tmp_path / "in.png"
    out_a = tmp_path / "a.png"
    out_b = tmp_path / "b.png"
    save_image(src, _frame())
    common = ["grade", "--in", str(src), "--stock", "kodak-2383", "--grain", "0", "--weave", "0"]
    assert main(common + ["--out", str(out_a), "--ca", "0", "--vignette", "0"]) == 0
    assert main(common + ["--out", str(out_b), "--ca", "0.8", "--vignette", "0.8"]) == 0
    assert not np.allclose(load_image(out_a), load_image(out_b), atol=1e-3)


def test_preset_json_and_yaml_roundtrip(tmp_path: Path):
    payload = {
        "stock": "fuji-eterna",
        "exposure": 0.3,
        "temp": -0.2,
        "tint": 0.1,
        "contrast": 1.1,
        "saturation": 0.9,
        "halation": 0.4,
        "grain": 0.2,
    }
    json_path = tmp_path / "look.json"
    yaml_path = tmp_path / "look.yaml"
    save_preset(json_path, payload)
    save_preset(yaml_path, payload)
    assert load_preset(json_path)["stock"] == "fuji-eterna"
    assert abs(load_preset(yaml_path)["exposure"] - 0.3) < 1e-6

    src = tmp_path / "in.png"
    out = tmp_path / "out.png"
    save_image(src, _frame())
    code = main(
        [
            "grade",
            "--in",
            str(src),
            "--out",
            str(out),
            "--preset-file",
            str(yaml_path),
            "--weave",
            "0",
        ]
    )
    assert code == 0
    assert load_image(out).shape == _frame().shape
