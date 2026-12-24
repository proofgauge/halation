"""End-to-end film grade pipeline for a single frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from halation.color import expand_display_highlights, linear_to_srgb, srgb_to_linear
from halation.grain import apply_grain
from halation.halation_fx import apply_halation, apply_print_halation
from halation.optics import (
    apply_anamorphic_streak,
    apply_chromatic_aberration,
    apply_gate_weave,
    apply_letterbox,
    apply_vignette,
)
from halation.stocks import Stock, get_stock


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


def _clamp01(value: float, name: str) -> float:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be in 0..1, got {value}")
    return value


def resolve_params(params: GradeParams) -> tuple[Stock, dict[str, float]]:
    stock = get_stock(params.stock)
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
    return stock, resolved


def grade_linear(linear: np.ndarray, params: GradeParams) -> np.ndarray:
    """Grade a scene-linear RGB frame and return display-linear 0-1."""
    from halation.stocks import apply_stock

    stock, resolved = resolve_params(params)
    rgb = np.asarray(linear, dtype=np.float32)

    rgb = apply_chromatic_aberration(rgb, resolved["ca"])
    rgb = apply_vignette(rgb, resolved["vignette"])
    rgb = apply_anamorphic_streak(rgb, resolved["anamorphic"])
    source_linear = rgb
    rgb = apply_halation(rgb, resolved["halation"], stock)
    rgb = apply_stock(rgb, stock)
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
