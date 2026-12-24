import numpy as np

from halation.grain import apply_grain
from halation.stocks import get_stock


def test_grain_changes_image_and_is_deterministic():
    src = np.full((64, 64, 3), 0.35, dtype=np.float32)
    stock = get_stock("trix-400")
    a = apply_grain(src, 0.8, stock, frame_index=3, seed=11)
    b = apply_grain(src, 0.8, stock, frame_index=3, seed=11)
    c = apply_grain(src, 0.8, stock, frame_index=4, seed=11)
    assert np.allclose(a, b)
    assert not np.allclose(a, src)
    assert not np.allclose(a, c)


def test_grain_stronger_in_midtones_than_highlights():
    stock = get_stock("kodak-2383")
    mid = np.full((80, 80, 3), 0.40, dtype=np.float32)
    hi = np.full((80, 80, 3), 0.95, dtype=np.float32)
    mid_g = apply_grain(mid, 1.0, stock, frame_index=0, seed=3)
    hi_g = apply_grain(hi, 1.0, stock, frame_index=0, seed=3)
    mid_var = float(np.var(mid_g - mid))
    hi_var = float(np.var(hi_g - hi))
    assert mid_var > hi_var


def test_zero_grain_is_identity():
    src = np.full((16, 16, 3), 0.5, dtype=np.float32)
    out = apply_grain(src, 0.0, get_stock("fuji-eterna"))
    assert np.allclose(out, src)
