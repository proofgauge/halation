import numpy as np

from halation.pipeline import GradeParams, grade_frame
from halation.stocks import STOCKS, _print_curve, apply_stock, get_stock, list_stocks


def _chart() -> np.ndarray:
    img = np.zeros((48, 64, 3), dtype=np.float32)
    img[:, :16] = (0.08, 0.08, 0.09)
    img[:, 16:32] = (0.45, 0.32, 0.26)
    img[:, 32:48] = (0.85, 0.80, 0.70)
    img[:, 48:] = (0.95, 0.20, 0.15)
    img[8:20, 8:20] = (1.0, 0.95, 0.85)
    return img


def test_five_stocks_listed():
    ids = [s.id for s in list_stocks()]
    assert ids == [
        "kodak-2383",
        "cinestill-800t",
        "fuji-eterna",
        "trix-400",
        "kodachrome-64",
    ]
    assert len(STOCKS) == 5


def test_each_stock_grades_and_differs():
    src = _chart()
    outputs = {}
    for stock_id in STOCKS:
        out = grade_frame(src, GradeParams(stock=stock_id, weave=0.0, grain=0.0))
        assert out.shape == src.shape
        assert out.min() >= 0.0
        assert out.max() <= 1.0
        outputs[stock_id] = out
    keys = list(outputs)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            assert not np.allclose(outputs[a], outputs[b], atol=1e-3)


def test_trix_is_near_monochrome():
    src = _chart()
    out = apply_stock(src, get_stock("trix-400"))
    # Paper tint is slightly warm, but channels stay close.
    assert float(np.mean(np.abs(out[..., 0] - out[..., 1]))) < 0.05
    assert float(np.mean(np.abs(out[..., 1] - out[..., 2]))) < 0.08


def test_print_curve_preserves_shadow_separation():
    stock = get_stock("kodak-2383")
    xs = np.array([0.0, 0.01, 0.02, 0.05, 0.10, 0.18, 0.40, 1.0, 4.0], dtype=np.float32)
    ys = _print_curve(
        xs,
        contrast=stock.contrast,
        toe=stock.toe,
        shoulder=stock.shoulder,
        gamma=stock.gamma[0],
        black_point=stock.black_point,
    )
    assert np.all(np.diff(ys) >= -1e-6)
    assert float(ys[3]) > float(ys[2]) + 0.005
    assert float(ys[4]) > float(ys[3]) + 0.02
    assert float(ys[0]) < 0.03
    assert float(ys[-1]) > 0.95


def test_unknown_stock_raises():
    try:
        get_stock("no-such-stock")
    except KeyError as exc:
        assert "Unknown stock" in str(exc)
    else:
        raise AssertionError("expected KeyError")
