"""Broadcast scopes: RGB parade, luma waveform, and vectorscope."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from halation.color import luminance, srgb_to_linear
from halation.compose import _font, from_image, to_image


def _resize_plane(plane: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray(np.clip(plane * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="L")
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _accumulate_waveform(plane: np.ndarray, width: int, height: int) -> np.ndarray:
    src = _resize_plane(plane, width, max(8, plane.shape[0] // 2))
    acc = np.zeros((height, width), dtype=np.float32)
    ys = np.clip(((1.0 - src) * (height - 1)).astype(np.int32), 0, height - 1)
    xs = np.broadcast_to(np.arange(width, dtype=np.int32), src.shape)
    np.add.at(acc, (ys.ravel(), xs.ravel()), 1.0)
    peak = float(acc.max())
    if peak > 0.0:
        acc = np.log1p(acc) / np.log1p(peak)
    return acc


def _colorize_waveform(density: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    rgb = density[..., None] * np.asarray(color, dtype=np.float32)
    glow = np.clip(density * 1.35, 0.0, 1.0)[..., None]
    return np.clip(rgb + glow * 0.18, 0.0, 1.0).astype(np.float32)


def render_rgb_parade(srgb: np.ndarray, width: int = 270, height: int = 160) -> np.ndarray:
    rgb = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    band = max(1, width // 3)
    canvas = np.zeros((height, band * 3, 3), dtype=np.float32)
    colors = ((1.0, 0.22, 0.18), (0.22, 1.0, 0.28), (0.25, 0.45, 1.0))
    for i, color in enumerate(colors):
        dens = _accumulate_waveform(rgb[..., i], band, height)
        canvas[:, i * band : (i + 1) * band] = _colorize_waveform(dens, color)
    return canvas


def render_luma_waveform(srgb: np.ndarray, width: int = 270, height: int = 160) -> np.ndarray:
    linear = srgb_to_linear(np.clip(srgb, 0.0, 1.0))
    luma = np.clip(luminance(linear), 0.0, 1.0)
    dens = _accumulate_waveform(luma, width, height)
    return _colorize_waveform(dens, (0.92, 0.90, 0.78))


def render_vectorscope(srgb: np.ndarray, size: int = 180) -> np.ndarray:
    rgb = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    # Rec.709 YCbCr, scaled so saturated primaries land near the rim.
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    cx = (size - 1) * 0.5
    scale = size * 0.46
    xs = np.clip((cx + cb * scale).astype(np.int32), 0, size - 1)
    ys = np.clip((cx - cr * scale).astype(np.int32), 0, size - 1)
    acc = np.zeros((size, size), dtype=np.float32)
    np.add.at(acc, (ys.ravel(), xs.ravel()), 1.0)
    peak = float(acc.max())
    if peak > 0.0:
        acc = np.log1p(acc) / np.log1p(peak)

    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[..., 0] = acc * 0.95
    canvas[..., 1] = acc * 0.82
    canvas[..., 2] = acc * 0.55

    image = to_image(canvas)
    draw = ImageDraw.Draw(image)
    draw.ellipse((4, 4, size - 5, size - 5), outline=(70, 68, 62))
    draw.ellipse((size * 0.28, size * 0.28, size * 0.72, size * 0.72), outline=(48, 46, 42))
    draw.line([(cx, 6), (cx, size - 7)], fill=(52, 50, 46))
    draw.line([(6, cx), (size - 7, cx)], fill=(52, 50, 46))
    # Skin-tone I-line, about 123 degrees from the +Cb axis.
    angle = np.deg2rad(123.0)
    x1 = cx + np.cos(angle) * size * 0.46
    y1 = cx - np.sin(angle) * size * 0.46
    draw.line([(cx, cx), (x1, y1)], fill=(210, 150, 110), width=1)
    draw.text((8, 6), "VECTOR", font=_font(11, bold=True), fill=(180, 174, 164))
    return from_image(image)


def _label_panel(panel: np.ndarray, title: str) -> np.ndarray:
    image = to_image(panel)
    canvas = Image.new("RGB", (image.size[0], image.size[1] + 18), (10, 10, 12))
    canvas.paste(image, (0, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 2), title, font=_font(12, bold=True), fill=(214, 208, 198))
    return from_image(canvas)


def render_scopes_panel(srgb: np.ndarray, height: int | None = None) -> np.ndarray:
    """RGB parade, luma waveform, and vectorscope stacked for a side panel."""
    width = 286
    wave_h = 110 if height is None else max(90, height // 4)
    parade = _label_panel(render_rgb_parade(srgb, width=width, height=wave_h), "RGB PARADE")
    wave = _label_panel(render_luma_waveform(srgb, width=width, height=wave_h), "LUMA WAVEFORM")
    vector_size = 168 if height is None else min(width, max(140, height // 3))
    vector = render_vectorscope(srgb, size=vector_size)
    vector_img = to_image(vector)
    vec_canvas = Image.new("RGB", (width, vector_img.size[1] + 18), (10, 10, 12))
    x0 = (width - vector_img.size[0]) // 2
    vec_canvas.paste(vector_img, (x0, 18))
    draw = ImageDraw.Draw(vec_canvas)
    draw.text((6, 2), "VECTORSCOPE", font=_font(12, bold=True), fill=(214, 208, 198))
    vector_panel = from_image(vec_canvas)

    panels = [parade, wave, vector_panel]
    total_h = sum(p.shape[0] for p in panels) + 8 * (len(panels) + 1)
    canvas_h = total_h if height is None else max(height, total_h)
    canvas = Image.new("RGB", (width + 16, canvas_h), (8, 8, 10))
    y = 8
    for panel in panels:
        canvas.paste(to_image(panel), (8, y))
        y += panel.shape[0] + 8
    return from_image(canvas)


def render_scopes_strip(srgb: np.ndarray, width: int = 840, height: int = 236) -> np.ndarray:
    """Horizontal RGB parade, luma waveform, and vectorscope for proof sheets."""
    gap = 10
    col_w = (width - gap * 2) // 3
    parade = _label_panel(
        render_rgb_parade(srgb, width=col_w, height=height - 18),
        "RGB PARADE",
    )
    wave = _label_panel(
        render_luma_waveform(srgb, width=col_w, height=height - 18),
        "LUMA WAVEFORM",
    )
    vector = render_vectorscope(srgb, size=min(col_w, height - 18))
    vec_img = to_image(vector)
    vec_canvas = Image.new("RGB", (col_w, height), (10, 10, 12))
    vec_canvas.paste(vec_img, ((col_w - vec_img.size[0]) // 2, 18))
    draw = ImageDraw.Draw(vec_canvas)
    draw.text((6, 2), "VECTORSCOPE", font=_font(12, bold=True), fill=(214, 208, 198))

    canvas = Image.new("RGB", (width, height), (8, 8, 10))
    parade_img = to_image(parade).resize((col_w, height), Image.Resampling.BILINEAR)
    wave_img = to_image(wave).resize((col_w, height), Image.Resampling.BILINEAR)
    canvas.paste(parade_img, (0, 0))
    canvas.paste(wave_img, (col_w + gap, 0))
    canvas.paste(vec_canvas, (2 * (col_w + gap), 0))
    return from_image(canvas)


def attach_scopes(srgb: np.ndarray, source_for_scopes: np.ndarray | None = None) -> np.ndarray:
    """Append a scopes side panel. The picture stays on the left."""
    picture = np.asarray(srgb, dtype=np.float32)
    if source_for_scopes is None:
        probe = picture
    else:
        probe = np.asarray(source_for_scopes, dtype=np.float32)
    panel = render_scopes_panel(probe, height=None)
    height = max(picture.shape[0], panel.shape[0])
    if picture.shape[0] < height:
        padded = np.zeros((height, picture.shape[1], 3), dtype=np.float32)
        padded[: picture.shape[0]] = picture
        picture = padded
    if panel.shape[0] < height:
        padded = np.zeros((height, panel.shape[1], 3), dtype=np.float32)
        padded[: panel.shape[0]] = panel
        panel = padded
    gap = np.full((height, 4, 3), 0.08, dtype=np.float32)
    return np.concatenate([picture, gap, panel], axis=1)
