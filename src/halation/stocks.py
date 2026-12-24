"""Film-stock color science: print curves, dye matrices, and look defaults."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from halation.color import luminance, smoothstep


@dataclass(frozen=True)
class Stock:
    id: str
    name: str
    description: str
    exposure: float
    white_balance: tuple[float, float, float]
    matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    contrast: float
    toe: float
    shoulder: float
    gamma: tuple[float, float, float]
    saturation: float
    shadow_tint: tuple[float, float, float]
    highlight_tint: tuple[float, float, float]
    black_point: float
    default_halation: float
    default_grain: float
    default_weave: float
    default_vignette: float
    default_ca: float
    halation_threshold: float
    halation_tint: tuple[float, float, float]
    halation_radius: float
    grain_size: float
    chroma_grain: float
    monochrome: bool = False
    paper_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)


STOCKS: dict[str, Stock] = {
    "kodak-2383": Stock(
        id="kodak-2383",
        name="Kodak 2383",
        description=(
            "Classic cinema print: rich teal shadows, warm skin and highlights, S-curve contrast."
        ),
        exposure=1.04,
        white_balance=(1.03, 1.00, 0.96),
        matrix=(
            (1.10, -0.07, -0.03),
            (-0.05, 1.07, -0.02),
            (-0.04, -0.06, 1.12),
        ),
        contrast=1.26,
        toe=0.16,
        shoulder=0.52,
        gamma=(1.03, 1.00, 0.95),
        saturation=1.10,
        shadow_tint=(-0.028, 0.010, 0.034),
        highlight_tint=(0.042, 0.018, -0.028),
        black_point=0.010,
        default_halation=0.48,
        default_grain=0.30,
        default_weave=0.22,
        default_vignette=0.30,
        default_ca=0.16,
        halation_threshold=0.68,
        halation_tint=(1.00, 0.30, 0.07),
        halation_radius=1.05,
        grain_size=1.00,
        chroma_grain=0.32,
    ),
    "cinestill-800t": Stock(
        id="cinestill-800t",
        name="CineStill 800T",
        description=(
            "Tungsten night stock: cool cyan-blue shadows, vivid neon, "
            "and strong red-orange halation."
        ),
        exposure=1.10,
        white_balance=(0.88, 0.98, 1.20),
        matrix=(
            (1.05, -0.03, -0.02),
            (-0.07, 1.09, -0.02),
            (-0.08, -0.03, 1.16),
        ),
        contrast=1.14,
        toe=0.26,
        shoulder=0.64,
        gamma=(0.98, 1.00, 1.05),
        saturation=1.18,
        shadow_tint=(-0.052, 0.002, 0.070),
        highlight_tint=(0.010, 0.002, 0.020),
        black_point=0.012,
        default_halation=1.0,
        default_grain=0.42,
        default_weave=0.28,
        default_vignette=0.34,
        default_ca=0.20,
        halation_threshold=0.52,
        halation_tint=(1.00, 0.18, 0.04),
        halation_radius=1.45,
        grain_size=1.18,
        chroma_grain=0.46,
    ),
    "fuji-eterna": Stock(
        id="fuji-eterna",
        name="Fuji Eterna",
        description="Soft cinema pastel greens, gentle highlight rolloff, and restrained contrast.",
        exposure=1.04,
        white_balance=(0.99, 1.02, 1.00),
        matrix=(
            (0.97, 0.05, -0.02),
            (-0.02, 1.09, -0.03),
            (-0.03, 0.03, 1.01),
        ),
        contrast=1.04,
        toe=0.26,
        shoulder=0.74,
        gamma=(1.03, 0.98, 1.02),
        saturation=0.94,
        shadow_tint=(-0.008, 0.016, 0.010),
        highlight_tint=(0.010, 0.014, -0.006),
        black_point=0.012,
        default_halation=0.32,
        default_grain=0.22,
        default_weave=0.16,
        default_vignette=0.22,
        default_ca=0.10,
        halation_threshold=0.74,
        halation_tint=(1.00, 0.36, 0.11),
        halation_radius=0.92,
        grain_size=0.90,
        chroma_grain=0.26,
    ),
    "trix-400": Stock(
        id="trix-400",
        name="Tri-X 400",
        description="Classic silver-halide high-contrast black and white with rich midtone grain.",
        exposure=1.24,
        white_balance=(1.00, 1.00, 1.00),
        matrix=(
            (0.30, 0.59, 0.11),
            (0.30, 0.59, 0.11),
            (0.30, 0.59, 0.11),
        ),
        contrast=1.30,
        toe=0.12,
        shoulder=0.42,
        gamma=(1.00, 1.00, 1.00),
        saturation=0.0,
        shadow_tint=(0.0, 0.0, 0.0),
        highlight_tint=(0.0, 0.0, 0.0),
        black_point=0.006,
        default_halation=0.20,
        default_grain=0.78,
        default_weave=0.30,
        default_vignette=0.36,
        default_ca=0.03,
        halation_threshold=0.72,
        halation_tint=(1.00, 0.97, 0.92),
        halation_radius=0.88,
        grain_size=1.30,
        chroma_grain=0.0,
        monochrome=True,
        paper_tint=(1.035, 1.00, 0.935),
    ),
    "kodachrome-64": Stock(
        id="kodachrome-64",
        name="Kodachrome 64",
        description="Punchy vintage slide film: warm overall balance, deep reds, and dense blacks.",
        exposure=1.00,
        white_balance=(1.08, 1.00, 0.90),
        matrix=(
            (1.14, -0.08, -0.04),
            (-0.04, 1.06, -0.02),
            (-0.03, -0.06, 1.04),
        ),
        contrast=1.30,
        toe=0.14,
        shoulder=0.48,
        gamma=(0.95, 1.00, 1.05),
        saturation=1.24,
        shadow_tint=(0.012, -0.006, -0.020),
        highlight_tint=(0.050, 0.022, -0.038),
        black_point=0.004,
        default_halation=0.38,
        default_grain=0.26,
        default_weave=0.18,
        default_vignette=0.28,
        default_ca=0.14,
        halation_threshold=0.66,
        halation_tint=(1.00, 0.28, 0.06),
        halation_radius=0.98,
        grain_size=0.80,
        chroma_grain=0.38,
    ),
}


def list_stocks() -> list[Stock]:
    return list(STOCKS.values())


def get_stock(stock_id: str) -> Stock:
    key = stock_id.strip().lower()
    if key not in STOCKS:
        known = ", ".join(STOCKS)
        raise KeyError(f"Unknown stock '{stock_id}'. Available: {known}")
    return STOCKS[key]


def _print_curve(
    x: np.ndarray,
    contrast: float,
    toe: float,
    shoulder: float,
    gamma: float,
    black_point: float,
) -> np.ndarray:
    """Scene-linear to print density with toe, contrast, and highlight shoulder."""
    x = np.maximum(x, 0.0).astype(np.float32)
    # Exponential filmic map keeps HDR practicals finite and shadows ordered.
    gain = 1.15 + 0.55 * contrast
    y = 1.0 - np.exp(-x * gain)
    y = y / (1.0 + shoulder * 0.22 * y)
    y = y / (1.0 / (1.0 + shoulder * 0.22))
    y = np.clip(y, 0.0, 1.0)
    # Endpoint-preserving S-curve: 0 stays 0, 1 stays 1.
    c = max(float(contrast), 0.5)
    yc = np.power(np.clip(y, 1e-6, 1.0), c)
    oc = np.power(np.clip(1.0 - y, 1e-6, 1.0), c)
    y = yc / (yc + oc)
    # Toe: high toe opens shadows, low toe densifies blacks.
    y = y + toe * 0.10 * np.exp(-y * 7.5) * (1.0 - y)
    crush = (1.0 - toe) * 0.55
    shadow = 1.0 - smoothstep(0.0, 0.28, y)
    y = np.power(np.clip(y, 0.0, 1.0), 1.0 + crush * shadow)
    y = np.power(np.clip(y, 0.0, 1.0), gamma)
    y = black_point + (1.0 - black_point) * y
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def apply_stock(
    linear: np.ndarray,
    stock: Stock,
    contrast_scale: float = 1.0,
    saturation_scale: float = 1.0,
) -> np.ndarray:
    """Apply print/slide color science to scene-linear RGB."""
    rgb = np.asarray(linear, dtype=np.float32)
    rgb = rgb * np.asarray(stock.white_balance, dtype=np.float32) * stock.exposure
    contrast = max(0.2, stock.contrast * contrast_scale)
    saturation = max(0.0, stock.saturation * saturation_scale)
    matrix = np.asarray(stock.matrix, dtype=np.float32)
    mixed = np.tensordot(rgb, matrix.T, axes=1)
    rgb = 0.35 * rgb + 0.65 * mixed

    channels = [
        _print_curve(
            rgb[..., c],
            contrast=contrast,
            toe=stock.toe,
            shoulder=stock.shoulder,
            gamma=stock.gamma[c],
            black_point=stock.black_point,
        )
        for c in range(3)
    ]
    rgb = np.stack(channels, axis=-1)

    if stock.monochrome:
        y = luminance(rgb)
        # Extra print contrast for silver gelatin.
        y = np.clip(0.5 + (y - 0.5) * 1.12, 0.0, 1.0)
        paper = np.asarray(stock.paper_tint, dtype=np.float32)
        return np.clip(y[..., None] * paper, 0.0, 1.0).astype(np.float32)

    luma = luminance(rgb)[..., None]
    rgb = luma + saturation * (rgb - luma)

    luma_w = luminance(np.clip(rgb, 0.0, 1.0))
    # Keep split-tone in true shadows/highlights so night midtones stay readable.
    shadow_w = (1.0 - smoothstep(0.012, 0.17, luma_w)) ** 1.35
    highlight_w = smoothstep(0.52, 0.92, luma_w) ** 1.05
    rgb = rgb + shadow_w[..., None] * np.asarray(stock.shadow_tint, dtype=np.float32)
    rgb = rgb + highlight_w[..., None] * np.asarray(stock.highlight_tint, dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)
