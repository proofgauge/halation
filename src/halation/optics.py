"""Lens and mechanical artifacts: CA, vignette, anamorphic streak, weave, letterbox."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from halation.color import luminance, smoothstep


def _coords(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    return yy, xx


def sample_channel(channel: np.ndarray, src_y: np.ndarray, src_x: np.ndarray) -> np.ndarray:
    sampled = map_coordinates(
        channel,
        [src_y, src_x],
        order=1,
        mode="reflect",
        prefilter=False,
    )
    return sampled.astype(np.float32)


def apply_chromatic_aberration(linear: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.0:
        return linear
    rgb = np.asarray(linear, dtype=np.float32)
    height, width = rgb.shape[:2]
    yy, xx = _coords(height, width)
    cy = (height - 1) * 0.5
    cx = (width - 1) * 0.5
    # Radial scale: red slightly outward, blue slightly inward.
    k = 0.0065 * amount
    def _shift(scale: float) -> tuple[np.ndarray, np.ndarray]:
        src_x = cx + (xx - cx) * scale
        src_y = cy + (yy - cy) * scale
        return src_y, src_x

    ry, rx = _shift(1.0 + k)
    by, bx = _shift(1.0 - k)
    out = rgb.copy()
    out[..., 0] = sample_channel(rgb[..., 0], ry, rx)
    out[..., 2] = sample_channel(rgb[..., 2], by, bx)
    return out


def apply_vignette(linear: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.0:
        return linear
    rgb = np.asarray(linear, dtype=np.float32)
    height, width = rgb.shape[:2]
    yy, xx = _coords(height, width)
    ny = (yy - (height - 1) * 0.5) / max((height - 1) * 0.5, 1.0)
    nx = (xx - (width - 1) * 0.5) / max((width - 1) * 0.5, 1.0)
    r2 = nx * nx + ny * ny
    # cos^4-inspired falloff, subtle.
    falloff = 1.0 / (1.0 + amount * 0.85 * r2) ** 2
    return (rgb * falloff[..., None]).astype(np.float32)


def apply_anamorphic_streak(linear: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.0:
        return linear
    rgb = np.asarray(linear, dtype=np.float32)
    height, width = rgb.shape[:2]
    luma = luminance(rgb)
    mask = smoothstep(0.70, 0.95, luma)
    energy = (mask * luma).astype(np.float32)
    scale = min(height, width) / 720.0
    streak = gaussian_filter(energy, sigma=(max(0.35, 0.42 * scale), max(12.0, 46.0 * scale)))
    tint = np.array([0.22, 0.48, 1.00], dtype=np.float32)
    return (rgb + amount * 2.05 * streak[..., None] * tint).astype(np.float32)


def weave_offset(frame_index: int, amount: float, seed: int = 2383) -> tuple[float, float]:
    """Smooth mechanical gate jitter in pixels."""
    if amount <= 0.0:
        return 0.0, 0.0
    t = float(frame_index)
    phase = (seed % 1000) * 0.017
    dx = amount * (
        0.85 * math.sin(t * 0.37 + phase)
        + 0.40 * math.sin(t * 0.91 + 1.7)
        + 0.18 * math.sin(t * 1.73 + 0.4)
    )
    dy = amount * (
        0.70 * math.sin(t * 0.29 + phase + 0.8)
        + 0.35 * math.cos(t * 0.77 + 2.1)
        + 0.16 * math.sin(t * 1.41 + 1.1)
    )
    return float(dx), float(dy)


def apply_gate_weave(
    image: np.ndarray,
    frame_index: int,
    amount: float,
    seed: int = 2383,
) -> np.ndarray:
    if amount <= 0.0:
        return image
    dx, dy = weave_offset(frame_index, amount, seed)
    rgb = np.asarray(image, dtype=np.float32)
    height, width = rgb.shape[:2]
    yy, xx = _coords(height, width)
    src_y = yy - dy
    src_x = xx - dx
    out = np.empty_like(rgb)
    for c in range(rgb.shape[2]):
        out[..., c] = sample_channel(rgb[..., c], src_y, src_x)
    return out


def apply_letterbox(image: np.ndarray, aspect: float) -> np.ndarray:
    """Mask to a cinema aspect with black bars, keeping the original canvas size.

    A 16:9 frame with ``aspect=2.39`` receives top and bottom letterbox bars.
    A frame wider than the target receives side pillarbox bars.
    """
    if aspect <= 0.0:
        return image
    rgb = np.asarray(image, dtype=np.float32)
    height, width = rgb.shape[:2]
    current = width / max(height, 1)
    if abs(current - aspect) < 1e-3:
        return rgb
    out = rgb.copy()
    if current < aspect:
        active_h = min(height, max(1, int(round(width / aspect))))
        y0 = (height - active_h) // 2
        out[:y0] = 0.0
        out[y0 + active_h :] = 0.0
        return out
    active_w = min(width, max(1, int(round(height * aspect))))
    x0 = (width - active_w) // 2
    out[:, :x0] = 0.0
    out[:, x0 + active_w :] = 0.0
    return out
