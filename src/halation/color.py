"""sRGB transfer functions and Rec.709 luminance."""

from __future__ import annotations

import numpy as np

# IEC 61966-2-1 sRGB
_SRGB_CUT = 0.04045
_LINEAR_CUT = 0.0031308


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Decode display-referred sRGB (0-1) to linear light."""
    x = np.asarray(srgb, dtype=np.float32)
    return np.where(x <= _SRGB_CUT, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Encode linear light to display-referred sRGB (0-1)."""
    x = np.clip(np.asarray(linear, dtype=np.float32), 0.0, None)
    encoded = np.where(x <= _LINEAR_CUT, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.clip(encoded, 0.0, 1.0).astype(np.float32)


def luminance(linear_rgb: np.ndarray) -> np.ndarray:
    """Rec.709 relative luminance from linear RGB."""
    rgb = np.asarray(linear_rgb, dtype=np.float32)
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def expand_display_highlights(linear: np.ndarray, strength: float = 2.6) -> np.ndarray:
    """Mild inverse tone-map so SDR clipped lamps still scatter like film."""
    luma = luminance(linear)
    knee = smoothstep(0.72, 1.0, luma)
    boost = 1.0 + strength * (knee ** 2)
    return (linear * boost[..., None]).astype(np.float32)
