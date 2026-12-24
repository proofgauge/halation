import numpy as np

from halation.optics import apply_gate_weave, apply_letterbox, weave_offset


def _ramp() -> np.ndarray:
    h, w = 40, 56
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    img = np.stack([xx, yy, 0.5 * (xx + yy)], axis=-1).astype(np.float32)
    return img


def test_weave_offsets_vary_by_frame():
    a = weave_offset(0, 1.0, seed=9)
    b = weave_offset(5, 1.0, seed=9)
    assert a != (0.0, 0.0)
    assert a != b


def test_weave_shifts_frame_and_zero_is_identity():
    src = _ramp()
    shifted = apply_gate_weave(src, frame_index=4, amount=1.0, seed=9)
    same = apply_gate_weave(src, frame_index=4, amount=0.0, seed=9)
    assert np.allclose(same, src)
    assert not np.allclose(shifted, src)


def test_letterbox_239_adds_cinema_bars_and_keeps_canvas():
    src = np.ones((90, 160, 3), dtype=np.float32)
    out = apply_letterbox(src, 2.39)
    assert out.shape == src.shape
    # 16:9 is taller than 2.39, so cinema letterbox uses top/bottom bars.
    assert float(out[0].mean()) < 1e-6
    assert float(out[-1].mean()) < 1e-6
    assert float(out[45, 80].mean()) > 0.9
    # Active picture height should be close to width / 2.39.
    active = int(np.round(160 / 2.39))
    y0 = (90 - active) // 2
    assert float(out[y0 + 1, 80].mean()) > 0.9
    assert float(out[max(0, y0 - 1), 80].mean()) < 1e-6
