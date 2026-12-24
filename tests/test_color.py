import numpy as np

from halation.color import linear_to_srgb, luminance, srgb_to_linear


def test_srgb_linear_roundtrip():
    x = np.linspace(0.0, 1.0, 257, dtype=np.float32)
    y = linear_to_srgb(srgb_to_linear(x))
    assert np.allclose(x, y, atol=2e-5)


def test_srgb_known_midgray():
    # sRGB 0.5 is about 0.214 linear.
    lin = float(srgb_to_linear(np.array([0.5], dtype=np.float32))[0])
    assert 0.20 < lin < 0.23


def test_linear_to_srgb_clips_display():
    out = linear_to_srgb(np.array([-0.2, 0.0, 1.4], dtype=np.float32))
    assert out[0] == 0.0
    assert out[1] == 0.0
    assert out[2] == 1.0


def test_luminance_weights():
    rgb = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
    y = luminance(rgb)
    assert np.allclose(y, [[0.2126, 0.7152, 0.0722]], atol=1e-6)
