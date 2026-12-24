"""End-to-end film grade pipeline for a single frame."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from halation.color import expand_display_highlights, linear_to_srgb, srgb_to_linear
from halation.grain import apply_grain
from halation.halation_fx import apply_halation, apply_print_halation
from halation.lut import (
    CubeLUT,
    apply_color_balance,
    apply_contrast_saturation,
    apply_lut,
    load_cube,
)
from halation.optics import (
    apply_anamorphic_streak,
    apply_chromatic_aberration,
    apply_gate_weave,
    apply_letterbox,
    apply_vignette,
)
from halation.stocks import Stock, apply_stock, get_stock


@dataclass
class GradeParams:
    stock: str
    halation: float | None = None
    grain: float | None = None
    weave: float | None = None
    anamorphic: float = 0.0
    aspect: float | None = None
    vignette: float | None = None
    ca: float | None = None
    seed: int = 2383
    frame_index: int = 0
    expand_highlights: bool = True
    exposure: float = 0.0
    temp: float = 0.0
    tint: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    halation_threshold: float | None = None
    halation_radius: float | None = None
    grain_size: float = 1.0
    lut_path: str | None = None
    lut: CubeLUT | None = None


def _clamp01(value: float, name: str) -> float:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be in 0..1, got {value}")
    return value


def resolve_params(params: GradeParams) -> tuple[Stock, dict[str, float]]:
    stock = get_stock(params.stock)
    if params.halation_threshold is not None:
        stock = replace(stock, halation_threshold=float(params.halation_threshold))
    if params.halation_radius is not None:
        if params.halation_radius <= 0.0:
            raise ValueError("halation-radius must be > 0")
        stock = replace(stock, halation_radius=float(params.halation_radius))
    if params.grain_size <= 0.0:
        raise ValueError("grain-size must be > 0")
    stock = replace(stock, grain_size=stock.grain_size * float(params.grain_size))

    resolved = {
        "halation": stock.default_halation if params.halation is None else params.halation,
        "grain": stock.default_grain if params.grain is None else params.grain,
        "weave": stock.default_weave if params.weave is None else params.weave,
        "anamorphic": params.anamorphic,
        "vignette": stock.default_vignette if params.vignette is None else params.vignette,
        "ca": stock.default_ca if params.ca is None else params.ca,
    }
    for key, value in resolved.items():
        _clamp01(float(value), key)
    if params.contrast <= 0.0:
        raise ValueError("contrast must be > 0")
    if params.saturation < 0.0:
        raise ValueError("saturation must be >= 0")
    return stock, resolved


def _resolve_lut(params: GradeParams) -> CubeLUT | None:
    if params.lut is not None:
        return params.lut
    if params.lut_path:
        return load_cube(params.lut_path)
    return None


def _filmic_display(linear: np.ndarray) -> np.ndarray:
    """Compress scene-linear HDR into a display-referred 0-1 signal for LUT apply."""
    x = np.maximum(linear, 0.0)
    mapped = 1.0 - np.exp(-x * 1.15)
    return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def grade_linear(linear: np.ndarray, params: GradeParams) -> np.ndarray:
    """Grade a scene-linear RGB frame and return display-linear 0-1."""
    stock, resolved = resolve_params(params)
    rgb = np.asarray(linear, dtype=np.float32)
    rgb = apply_color_balance(rgb, params.exposure, params.temp, params.tint)

    rgb = apply_chromatic_aberration(rgb, resolved["ca"])
    rgb = apply_vignette(rgb, resolved["vignette"])
    rgb = apply_anamorphic_streak(rgb, resolved["anamorphic"])
    source_linear = rgb
    rgb = apply_halation(rgb, resolved["halation"], stock)

    lut = _resolve_lut(params)
    if lut is None:
        rgb = apply_stock(
            rgb,
            stock,
            contrast_scale=params.contrast,
            saturation_scale=params.saturation,
        )
    else:
        display = _filmic_display(rgb)
        graded_srgb = apply_lut(linear_to_srgb(display), lut)
        rgb = srgb_to_linear(graded_srgb)
        rgb = apply_contrast_saturation(rgb, params.contrast, params.saturation)

    rgb = apply_print_halation(rgb, source_linear, resolved["halation"], stock)
    rgb = apply_grain(
        rgb,
        resolved["grain"],
        stock,
        frame_index=params.frame_index,
        seed=params.seed,
    )
    rgb = apply_gate_weave(rgb, params.frame_index, resolved["weave"], seed=params.seed)
    if params.aspect is not None:
        rgb = apply_letterbox(rgb, params.aspect)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def grade_frame(srgb: np.ndarray, params: GradeParams) -> np.ndarray:
    """Grade a display-referred sRGB frame (0-1) and return sRGB 0-1."""
    linear = srgb_to_linear(np.clip(srgb, 0.0, 1.0))
    if params.expand_highlights:
        linear = expand_display_highlights(linear)
    graded = grade_linear(linear, params)
    return linear_to_srgb(graded)
