import numpy as np

from halation.halation_fx import apply_halation, halation_energy
from halation.stocks import get_stock


def _spot_frame(size: int = 96) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[44:52, 44:52] = 1.0
    return img


def test_halation_adds_energy_around_highlight():
    src = _spot_frame()
    stock = get_stock("cinestill-800t")
    out = apply_halation(src, amount=1.0, stock=stock)
    assert halation_energy(out) > halation_energy(src)
    # A ring pixel outside the core should pick up scatter.
    assert float(out[40, 48].sum()) > float(src[40, 48].sum())


def test_halation_is_red_weighted():
    src = _spot_frame()
    stock = get_stock("cinestill-800t")
    out = apply_halation(src, amount=1.0, stock=stock)
    ring = out[38:42, 46:50]
    assert float(ring[..., 0].mean()) > float(ring[..., 2].mean())


def test_halation_zero_is_identity():
    src = _spot_frame()
    out = apply_halation(src, amount=0.0, stock=get_stock("kodak-2383"))
    assert np.allclose(out, src)
