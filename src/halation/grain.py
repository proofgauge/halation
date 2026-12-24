"""Organic luminance-dependent multi-octave film grain."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from halation.color import luminance
from halation.stocks import Stock


def _resize(noise: np.ndarray, height: int, width: int) -> np.ndarray:
    zh = height / noise.shape[0]
    zw = width / noise.shape[1]
    up = zoom(noise, (zh, zw), order=1)
    out = np.zeros((height, width), dtype=np.float32)
    h = min(height, up.shape[0])
    w = min(width, up.shape[1])
    out[:h, :w] = up[:h, :w]
    if h < height:
        out[h:, :] = out[h - 1 : h, :]
    if w < width:
        out[:, w:] = out[:, w - 1 : w]
    return out


def _octave(
    rng: np.random.Generator,
    height: int,
    width: int,
    scale: int,
    blur: float,
) -> np.ndarray:
    nh = max(2, height // scale)
    nw = max(2, width // scale)
    noise = rng.standard_normal((nh, nw)).astype(np.float32)
    if blur > 0:
        noise = gaussian_filter(noise, blur)
    field = _resize(noise, height, width)
    field -= field.mean()
    std = float(field.std())
    if std > 1e-6:
        field /= std
    return field.astype(np.float32)


def _grain_visibility(luma: np.ndarray) -> np.ndarray:
    """Stronger in shadows/midtones, finer and weaker in highlights."""
    y = np.clip(luma, 0.0, 1.0)
    mid = 4.0 * y * (1.0 - y)
    shadow = (1.0 - y) ** 0.55
    return (0.32 * shadow + 0.68 * mid).astype(np.float32)


def apply_grain(
    image: np.ndarray,
    amount: float,
    stock: Stock,
    frame_index: int = 0,
    seed: int = 2383,
) -> np.ndarray:
    if amount <= 0.0:
        return image

    rgb = np.asarray(image, dtype=np.float32)
    height, width = rgb.shape[:2]
    rng = np.random.default_rng(seed + frame_index * 10007 + 17)

    res_scale = max(0.35, min(height, width) / 720.0)
    size = stock.grain_size * res_scale
    blur_fine = max(0.28, 0.70 * size)
    blur_mid = max(0.42, 1.15 * size)
    blur_coarse = max(0.60, 1.70 * size)

    fine = _octave(rng, height, width, scale=1, blur=blur_fine)
    mid = _octave(rng, height, width, scale=2, blur=blur_mid)
    coarse = _octave(rng, height, width, scale=5, blur=blur_coarse)
    mono = 0.46 * fine + 0.34 * mid + 0.20 * coarse
    mono -= mono.mean()
    std = float(mono.std())
    if std > 1e-6:
        mono /= std

    luma = luminance(np.clip(rgb, 0.0, 1.0))
    vis = _grain_visibility(luma)
    strength = amount * (0.11 if stock.monochrome else 0.070)

    if stock.monochrome or stock.chroma_grain <= 0.0:
        grain = mono
        # Multiplicative density grain plus a little additive silver sparkle.
        mod = 1.0 + strength * vis * grain
        sparkle = 0.35 * strength * vis * grain
        out = rgb * mod[..., None] + sparkle[..., None]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    layers = []
    for layer in range(3):
        layer_rng = np.random.default_rng(seed + frame_index * 10007 + 101 * (layer + 1))
        independent = _octave(layer_rng, height, width, scale=1, blur=blur_fine)
        mixed = (1.0 - stock.chroma_grain) * mono + stock.chroma_grain * independent
        layers.append(mixed)
    chroma = np.stack(layers, axis=-1)
    chroma[..., 2] *= 1.16
    chroma[..., 0] *= 0.94
    mod = 1.0 + strength * vis[..., None] * chroma
    sparkle = 0.28 * strength * vis[..., None] * chroma
    out = rgb * mod + sparkle
    return np.clip(out, 0.0, 1.0).astype(np.float32)
