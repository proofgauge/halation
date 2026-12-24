"""Synthetic night-street scene for proof renders."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from halation.color import linear_to_srgb, srgb_to_linear


def _aces(linear: np.ndarray) -> np.ndarray:
    x = np.maximum(linear, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0).astype(np.float32)


def _disk(h: int, w: int, cy: float, cx: float, radius: float, power: float = 1.4) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return np.clip(1.0 - r / max(radius, 1e-3), 0.0, 1.0).astype(np.float32) ** power


def _add_light(
    img: np.ndarray,
    cy: float,
    cx: float,
    color: tuple[float, float, float],
    core: float,
    glow: float,
    energy: float,
) -> None:
    h, w = img.shape[:2]
    core_m = _disk(h, w, cy, cx, core, 1.7)
    glow_m = _disk(h, w, cy, cx, glow, 2.6)
    tint = np.asarray(color, dtype=np.float32)
    img += energy * (core_m[..., None] + 0.18 * glow_m[..., None]) * tint


def _illuminate(
    img: np.ndarray,
    cy: float,
    cx: float,
    color: tuple[float, float, float],
    radius: float,
    energy: float,
) -> None:
    falloff = _disk(img.shape[0], img.shape[1], cy, cx, radius, 1.8)
    img += energy * falloff[..., None] * np.asarray(color, dtype=np.float32)


def render_night_street(width: int = 1280, height: int = 720, t: float = 0.0) -> np.ndarray:
    """Display-referred sRGB camera original of the night street."""
    linear = render_night_street_linear(width, height, t)
    return linear_to_srgb(_aces(linear * 1.05))


def _window(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    win_w: int,
    win_h: int,
    fill: tuple[int, int, int],
    mullion: tuple[int, int, int],
) -> None:
    draw.rectangle((x0, y0, x0 + win_w, y0 + win_h), fill=fill)
    draw.rectangle((x0, y0, x0 + win_w, y0 + win_h), outline=mullion)
    draw.line([(x0 + win_w // 2, y0), (x0 + win_w // 2, y0 + win_h)], fill=mullion)
    draw.line([(x0, y0 + win_h // 2), (x0 + win_w, y0 + win_h // 2)], fill=mullion)


def render_night_street_linear(width: int = 1280, height: int = 720, t: float = 0.0) -> np.ndarray:
    h, w = height, width
    canvas = Image.new("RGB", (w, h), (5, 7, 14))
    draw = ImageDraw.Draw(canvas)
    rng = np.random.default_rng(64)

    horizon = int(h * 0.45)
    for y in range(horizon):
        k = y / max(horizon, 1)
        draw.line([(0, y), (w, y)], fill=(int(5 + 12 * k), int(7 + 11 * k), int(16 + 28 * k)))

    # Distant skyline.
    x = 0
    while x < w:
        bw = int(rng.integers(max(14, w // 60), max(34, w // 20)))
        bh = int(rng.integers(int(h * 0.04), int(h * 0.15)))
        shade = int(rng.integers(8, 16))
        draw.rectangle(
            (x, horizon - bh, min(w - 1, x + bw), horizon + 1),
            fill=(shade, shade, shade + 6),
        )
        if bh > h * 0.08:
            for wy in range(horizon - bh + 4, horizon - 4, max(5, h // 80)):
                if rng.random() > 0.45:
                    draw.rectangle((x + 3, wy, x + 6, wy + 3), fill=(90, 70, 40))
        x += bw + int(rng.integers(1, 6))

    # Left brick block and right concrete block, with a recessed alley.
    draw.polygon(
        [
            (0, int(h * 0.14)),
            (int(w * 0.32), int(h * 0.20)),
            (int(w * 0.30), int(h * 0.77)),
            (0, int(h * 0.80)),
        ],
        fill=(52, 36, 30),
    )
    draw.polygon(
        [
            (int(w * 0.68), int(h * 0.16)),
            (w, int(h * 0.10)),
            (w, int(h * 0.80)),
            (int(w * 0.70), int(h * 0.77)),
        ],
        fill=(28, 30, 38),
    )
    draw.rectangle((int(w * 0.39), int(h * 0.24), int(w * 0.59), int(h * 0.73)), fill=(10, 11, 14))
    draw.rectangle(
        (int(w * 0.385), int(h * 0.24), int(w * 0.398), int(h * 0.73)),
        fill=(18, 18, 20),
    )
    draw.rectangle(
        (int(w * 0.582), int(h * 0.24), int(w * 0.595), int(h * 0.73)),
        fill=(16, 16, 18),
    )

    # Brick courses and mortar variation.
    for y in range(int(h * 0.16), int(h * 0.79), max(3, h // 110)):
        draw.line([(0, y), (int(w * 0.31), y + 5)], fill=(42, 28, 24), width=1)
    for i, y in enumerate(range(int(h * 0.17), int(h * 0.78), max(6, h // 70))):
        offset = 8 if i % 2 == 0 else 0
        for x0 in range(offset, int(w * 0.30), max(10, w // 70)):
            draw.line([(x0, y), (x0, y + max(5, h // 80))], fill=(38, 26, 22))

    # Fire escape on the left facade.
    fx = int(w * 0.255)
    for y in range(int(h * 0.28), int(h * 0.70), max(16, h // 22)):
        draw.rectangle((fx, y, fx + int(w * 0.045), y + 3), fill=(22, 20, 20))
        draw.line([(fx + 2, y), (fx + 2, y + max(16, h // 22))], fill=(18, 16, 16), width=2)

    # Road, curb, and wet asphalt.
    draw.polygon([(0, int(h * 0.75)), (w, int(h * 0.75)), (w, h), (0, h)], fill=(16, 16, 18))
    draw.polygon(
        [
            (int(w * 0.29), horizon + 6),
            (int(w * 0.71), horizon + 6),
            (int(w * 0.98), h),
            (int(w * 0.02), h),
        ],
        fill=(12, 13, 15),
    )
    draw.line([(0, int(h * 0.75)), (w, int(h * 0.75))], fill=(36, 34, 32), width=2)
    draw.polygon(
        [(0, int(h * 0.75)), (int(w * 0.29), horizon + 6), (int(w * 0.02), h), (0, h)],
        fill=(22, 21, 20),
    )
    draw.polygon(
        [(w, int(h * 0.75)), (int(w * 0.71), horizon + 6), (int(w * 0.98), h), (w, h)],
        fill=(20, 20, 22),
    )

    flicker = 0.88 + 0.12 * np.sin(t * 6.5)
    win_w, win_h = max(10, w // 48), max(12, h // 32)
    for row, y in enumerate(range(int(h * 0.22), int(h * 0.68), int(h * 0.078))):
        for col, x0 in enumerate(range(int(w * 0.020), int(w * 0.24), int(w * 0.050))):
            if (row * 3 + col) % 5 == 0:
                _window(draw, x0, y, win_w, win_h, (14, 12, 12), (28, 20, 16))
                continue
            warm = int((150 + 18 * ((row + col) % 3)) * flicker)
            fill = (warm, int(warm * 0.58), int(warm * 0.24))
            _window(draw, x0, y, win_w, win_h, fill, (32, 20, 12))
            if (row + col) % 3 == 0:
                draw.rectangle(
                    (x0 + 2, y + win_h // 2, x0 + win_w - 2, y + win_h - 1),
                    fill=(int(warm * 0.45), int(warm * 0.22), int(warm * 0.10)),
                )

    for row, y in enumerate(range(int(h * 0.20), int(h * 0.62), int(h * 0.068))):
        for col, x0 in enumerate(range(int(w * 0.74), int(w * 0.97), int(w * 0.044))):
            cool = 38 + 10 * ((row + col) % 3)
            _window(draw, x0, y, win_w - 2, win_h - 2, (cool, cool + 18, cool + 40), (16, 18, 24))

    # Shop interior and doorway.
    draw.rectangle(
        (int(w * 0.305), int(h * 0.50), int(w * 0.385), int(h * 0.73)),
        fill=(168, 92, 34),
    )
    draw.rectangle(
        (int(w * 0.305), int(h * 0.50), int(w * 0.385), int(h * 0.73)),
        outline=(70, 40, 18),
    )
    draw.rectangle(
        (int(w * 0.318), int(h * 0.545), int(w * 0.348), int(h * 0.73)),
        fill=(92, 48, 18),
    )
    draw.rectangle(
        (int(w * 0.352), int(h * 0.56), int(w * 0.376), int(h * 0.64)),
        fill=(210, 140, 60),
    )

    pulse = 0.62 + 0.38 * (0.5 + 0.5 * np.sin(t * 8.0))
    mag = int(214 * pulse)
    # Magenta neon box with inner tube.
    draw.rectangle(
        (int(w * 0.745), int(h * 0.265), int(w * 0.955), int(h * 0.360)),
        fill=(int(40 * pulse), int(8 * pulse), int(28 * pulse)),
    )
    draw.rectangle(
        (int(w * 0.745), int(h * 0.265), int(w * 0.955), int(h * 0.360)),
        outline=(mag, int(26 * pulse), int(138 * pulse)),
        width=max(3, w // 280),
    )
    draw.rectangle(
        (int(w * 0.768), int(h * 0.292), int(w * 0.932), int(h * 0.334)),
        outline=(mag, int(40 * pulse), int(160 * pulse)),
        width=max(2, w // 420),
    )
    # Cyan neon bar.
    draw.rectangle(
        (int(w * 0.725), int(h * 0.392), int(w * 0.972), int(h * 0.422)),
        fill=(int(10 * pulse), int(70 * pulse), int(86 * pulse)),
    )
    draw.rectangle(
        (int(w * 0.732), int(h * 0.400), int(w * 0.965), int(h * 0.414)),
        fill=(int(18 * pulse), int(198 * pulse), int(220 * pulse)),
    )
    # Amber shop sign.
    draw.rectangle(
        (int(w * 0.03), int(h * 0.318), int(w * 0.235), int(h * 0.352)),
        fill=(90, 42, 12),
    )
    draw.rectangle(
        (int(w * 0.038), int(h * 0.326), int(w * 0.227), int(h * 0.344)),
        fill=(214, 112, 24),
    )

    for cx in (int(w * 0.335), int(w * 0.625)):
        draw.rectangle((cx - 2, int(h * 0.295), cx + 2, int(h * 0.77)), fill=(26, 26, 30))
        draw.polygon(
            [
                (cx - 11, int(h * 0.302)),
                (cx + 11, int(h * 0.302)),
                (cx + 6, int(h * 0.272)),
                (cx - 6, int(h * 0.272)),
            ],
            fill=(188, 158, 104),
        )
        draw.ellipse(
            (cx - 5, int(h * 0.286), cx + 5, int(h * 0.300)),
            fill=(230, 200, 140),
        )

    vanish = (w * 0.50, horizon + 8)
    for lane in (-0.065, 0.065):
        draw.line(
            [vanish, (w * 0.50 + lane * w * 1.7, h)],
            fill=(142, 130, 88),
            width=max(2, w // 420),
        )

    # Parked car silhouette on the right curb.
    car_y = int(h * 0.705)
    draw.rounded_rectangle(
        (int(w * 0.60), car_y, int(w * 0.73), car_y + int(h * 0.055)),
        radius=5,
        fill=(16, 16, 20),
    )
    draw.polygon(
        [
            (int(w * 0.615), car_y),
            (int(w * 0.635), car_y - int(h * 0.032)),
            (int(w * 0.70), car_y - int(h * 0.032)),
            (int(w * 0.72), car_y),
        ],
        fill=(20, 22, 28),
    )

    # Moving car body that carries the headlight.
    hx = w * (0.10 + 0.78 * ((t * 0.45) % 1.0))
    hy = h * 0.81
    car_w = w * 0.085
    draw.rounded_rectangle(
        (hx - car_w * 0.55, hy - h * 0.028, hx + car_w * 0.18, hy + h * 0.022),
        radius=4,
        fill=(14, 14, 18),
    )
    draw.polygon(
        [
            (hx - car_w * 0.42, hy - h * 0.028),
            (hx - car_w * 0.30, hy - h * 0.055),
            (hx - car_w * 0.02, hy - h * 0.055),
            (hx + car_w * 0.08, hy - h * 0.028),
        ],
        fill=(18, 20, 26),
    )

    linear = srgb_to_linear(np.asarray(canvas, dtype=np.float32) / 255.0)

    noise = gaussian_filter(rng.random((h, w)).astype(np.float32), 0.65)
    grit = gaussian_filter(rng.random((h, w)).astype(np.float32), 1.8)
    linear *= (0.88 + 0.16 * noise + 0.08 * grit)[..., None]

    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]

    lamps = (
        (h * 0.292, w * 0.335, (1.00, 0.74, 0.40), 16.0),
        (h * 0.292, w * 0.625, (1.00, 0.72, 0.38), 14.5),
    )
    for cy, cx, col, energy in lamps:
        _add_light(linear, cy, cx, col, 5.8, 34.0, energy)
        _illuminate(linear, cy + h * 0.08, cx, col, min(h, w) * 0.28, 0.10)

    _add_light(linear, h * 0.312, w * 0.85, (1.00, 0.16, 0.70), 16.0, 62.0, 3.6 * pulse)
    _add_light(linear, h * 0.406, w * 0.85, (0.18, 0.88, 1.00), 12.0, 56.0, 3.0 * pulse)
    _add_light(linear, h * 0.336, w * 0.13, (1.00, 0.52, 0.10), 11.0, 46.0, 2.4)
    _illuminate(linear, h * 0.58, w * 0.345, (1.00, 0.62, 0.28), min(h, w) * 0.16, 0.16)

    # Wet-road reflections: vertically stretched light pools.
    road = yy >= h * 0.75
    for cy, cx, col, energy in (
        (h * 0.292, w * 0.335, (1.00, 0.70, 0.36), 1.8),
        (h * 0.292, w * 0.625, (1.00, 0.68, 0.34), 1.6),
        (h * 0.312, w * 0.85, (0.92, 0.16, 0.64), 1.2 * pulse),
        (h * 0.406, w * 0.85, (0.16, 0.70, 0.95), 0.9 * pulse),
    ):
        ry = h * 0.78 + (h * 0.78 - cy) * 0.28
        refl = _disk(h, w, ry, cx, 28.0, 1.3)
        streak = np.exp(-((xx - cx) ** 2) / (2 * (w * 0.018) ** 2))
        fade = np.clip((yy - h * 0.75) / (h * 0.22), 0.0, 1.0) * np.clip(
            1.0 - (yy - h * 0.75) / (h * 0.28), 0.0, 1.0
        )
        linear += (energy * (0.55 * refl + 0.45 * streak) * fade * road)[..., None] * np.asarray(
            col, dtype=np.float32
        )

    _add_light(linear, hy, hx, (1.00, 0.96, 0.88), 6.5, 20.0, 8.5)
    _add_light(linear, hy + h * 0.004, hx + w * 0.018, (1.00, 0.95, 0.86), 4.2, 12.0, 4.5)
    # Wet-lane reflection as a narrow vertical streak, not a second lamp.
    streak = np.exp(-((xx - hx) ** 2) / (2 * (w * 0.010) ** 2))
    below = np.clip((yy - hy) / max(h * 0.04, 1.0), 0.0, 1.0) * np.clip(
        1.0 - (yy - hy) / max(h * 0.18, 1.0), 0.0, 1.0
    )
    linear += (1.35 * streak * below * road)[..., None] * np.array(
        [1.00, 0.94, 0.82], dtype=np.float32
    )

    haze = np.exp(-((yy - horizon) ** 2) / (2 * (h * 0.055) ** 2))
    linear += haze[..., None] * np.array([0.022, 0.020, 0.026], dtype=np.float32)

    alley = (xx > w * 0.40) & (xx < w * 0.58) & (yy > h * 0.38) & (yy < h * 0.70)
    linear[alley] *= 0.42

    # Fine rain streaks, animated per time sample.
    rain_rng = np.random.default_rng(int(t * 48.0) + 11)
    rain = np.zeros((h, w), dtype=np.float32)
    drops = max(40, (w * h) // 9000)
    for _ in range(drops):
        x0 = int(rain_rng.integers(0, w))
        y0 = int(rain_rng.integers(0, h))
        length = int(rain_rng.integers(max(6, h // 70), max(12, h // 28)))
        slant = int(rain_rng.integers(1, 3))
        for k in range(length):
            yy_i = y0 + k
            xx_i = x0 + (k * slant) // 3
            if 0 <= yy_i < h and 0 <= xx_i < w:
                rain[yy_i, xx_i] = 0.18 + 0.10 * rain_rng.random()
    rain = gaussian_filter(rain, 0.35)
    linear += rain[..., None] * np.array([0.10, 0.11, 0.13], dtype=np.float32)

    return np.maximum(linear, 0.0).astype(np.float32)
