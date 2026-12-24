from pathlib import Path

import numpy as np

from halation.cli import main
from halation.io import load_image, save_image
from halation.scopes import (
    attach_scopes,
    render_luma_waveform,
    render_rgb_parade,
    render_vectorscope,
)


def _bars() -> np.ndarray:
    img = np.zeros((48, 72, 3), dtype=np.float32)
    img[:, 0:12] = (0.75, 0.75, 0.75)
    img[:, 12:24] = (0.75, 0.75, 0.0)
    img[:, 24:36] = (0.0, 0.75, 0.75)
    img[:, 36:48] = (0.0, 0.75, 0.0)
    img[:, 48:60] = (0.75, 0.0, 0.75)
    img[:, 60:] = (0.75, 0.0, 0.0)
    return img


def test_scope_panels_have_energy():
    src = _bars()
    parade = render_rgb_parade(src)
    wave = render_luma_waveform(src)
    vector = render_vectorscope(src)
    assert parade.ndim == 3 and parade.shape[2] == 3
    assert float(parade.max()) > 0.2
    assert float(wave.max()) > 0.2
    assert float(vector.max()) > 0.1
    attached = attach_scopes(src)
    assert attached.shape[0] >= src.shape[0]
    assert attached.shape[1] > src.shape[1]
    # The stacked panel must keep the vectorscope fully visible.
    assert attached.shape[0] >= 360


def test_grade_scopes_cli(tmp_path: Path):
    src = tmp_path / "in.png"
    out = tmp_path / "scoped.png"
    save_image(src, _bars())
    code = main(
        [
            "grade",
            "--in",
            str(src),
            "--stock",
            "kodak-2383",
            "--out",
            str(out),
            "--scopes",
            "--weave",
            "0",
            "--grain",
            "0",
        ]
    )
    assert code == 0
    scoped = load_image(out)
    assert scoped.shape[1] > 72
    assert scoped.shape[0] >= 48
