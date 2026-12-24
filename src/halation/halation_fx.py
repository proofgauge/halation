"""Physically inspired optical halation: red-orange highlight scatter."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from halation.color import luminance, smoothstep
from halation.stocks import Stock


def _scale_sigma(sigma: float, height: int, width: int) -> float:
    return max(0.35, sigma * (min(height, width) / 720.0))


def apply_halation(
    linear: np.ndarray,
    amount: float,
    stock: Stock,
) -> np.ndarray:
    """Scatter highlight energy through a red-weighted multi-scale PSF and add it back.

    Film halation: unabsorbed light reflects from the base and re-exposes the
    red-sensitive emulsion most strongly, producing a warm glow around practicals.
    """
    if amount <= 0.0:
        return linear

    rgb = np.asarray(linear, dtype=np.float32)
    height, width = rgb.shape[:2]
    luma = luminance(np.maximum(rgb, 0.0))

    threshold = stock.halation_threshold
    knee = 0.18
    mask = smoothstep(threshold - knee, threshold + knee, np.clip(luma, 0.0, 4.0) / 1.4)
    # HDR practicals above 1.0 should scatter hard.
    hot = np.clip((luma - threshold) / max(threshold, 1e-3), 0.0, 6.0)

    # Red emulsion sits deepest; weight scatter toward red/orange energy.
    energy = (0.35 * mask + 0.65 * np.clip(hot, 0.0, 1.0)) * (
        0.70 * np.maximum(rgb[..., 0], 0.0) + 0.22 * luma + 0.08 * np.maximum(rgb[..., 1], 0.0)
    )
    energy = np.maximum(energy, 0.0).astype(np.float32)

    radius = stock.halation_radius
    s_core = gaussian_filter(energy, _scale_sigma(1.4 * radius, height, width))
    s_near = gaussian_filter(energy, _scale_sigma(4.2 * radius, height, width))
    s_mid = gaussian_filter(energy, _scale_sigma(11.0 * radius, height, width))
    s_far = gaussian_filter(energy, _scale_sigma(26.0 * radius, height, width))
    # Mixture of Gaussians approximates an exponential scatter PSF.
    scatter = 0.30 * s_core + 0.30 * s_near + 0.24 * s_mid + 0.16 * s_far

    tint = np.asarray(stock.halation_tint, dtype=np.float32)
    halo = scatter[..., None] * tint

    # Additive in linear light (scattered photons), then a light screen term
    # so the glow sits in the highlights without flattening the whole frame.
    added = rgb + amount * 1.85 * halo
    base = np.clip(rgb, 0.0, 1.0)
    glow = np.clip(amount * 0.85 * halo, 0.0, 1.0)
    screen = 1.0 - (1.0 - base) * (1.0 - glow)
    mixed = 0.78 * added + 0.22 * np.maximum(added, screen)
    return mixed.astype(np.float32)


def apply_print_halation(
    graded: np.ndarray,
    source_linear: np.ndarray,
    amount: float,
    stock: Stock,
) -> np.ndarray:
    """Keep the developed red-orange halo visible after the print curve."""
    if amount <= 0.0:
        return graded
    rgb = np.asarray(graded, dtype=np.float32)
    src = np.asarray(source_linear, dtype=np.float32)
    height, width = rgb.shape[:2]
    luma = luminance(np.maximum(src, 0.0))
    hot = smoothstep(stock.halation_threshold * 0.85, stock.halation_threshold + 0.35, luma)
    energy = (hot * np.maximum(luma, 0.0)).astype(np.float32)
    radius = stock.halation_radius
    scatter = (
        0.28 * gaussian_filter(energy, _scale_sigma(2.0 * radius, height, width))
        + 0.34 * gaussian_filter(energy, _scale_sigma(7.0 * radius, height, width))
        + 0.38 * gaussian_filter(energy, _scale_sigma(18.0 * radius, height, width))
    )
    tint = np.asarray(stock.halation_tint, dtype=np.float32)
    halo = scatter[..., None] * tint
    return np.clip(rgb + amount * 0.92 * halo, 0.0, 1.0).astype(np.float32)


def halation_energy(linear: np.ndarray) -> float:
    """Total linear energy, used by tests to confirm scatter adds light."""
    return float(np.sum(np.maximum(linear, 0.0)))
