"""Split-screen, contact sheets, labels, and proof layouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from halation.pipeline import GradeParams, grade_frame
from halation.stocks import list_stocks

_FONT_REG = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
_FONT_BOLD = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = _FONT_BOLD if bold else _FONT_REG
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def to_image(srgb: np.ndarray) -> Image.Image:
    arr = np.clip(np.asarray(srgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def from_image(image: Image.Image) -> np.ndarray:
    return (np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0).astype(np.float32)


def _draw_label(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], size: int = 22) -> None:
    font = _font(size, bold=True)
    x, y = xy
    text_w = int(draw.textlength(text, font=font))
    draw.rectangle((x - 8, y - 4, x + 8 + text_w, y + size + 8), fill=(8, 8, 10))
    draw.text((x, y), text, font=font, fill=(236, 232, 224))


def split_screen(before: np.ndarray, after: np.ndarray, label: str) -> np.ndarray:
    """Side-by-side before/after with a divider and stock label."""
    left = to_image(before)
    right = to_image(after)
    if left.size != right.size:
        right = right.resize(left.size, Image.Resampling.BICUBIC)
    w, h = left.size
    canvas = Image.new("RGB", (w * 2 + 4, h), (10, 10, 12))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (w + 4, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((w, 0, w + 3, h), fill=(232, 220, 196))
    _draw_label(draw, "ORIGINAL", (16, 16), size=max(16, h // 28))
    _draw_label(draw, label.upper(), (w + 20, 16), size=max(16, h // 28))
    return from_image(canvas)


def contact_sheet(frame: np.ndarray, params_base: GradeParams | None = None) -> np.ndarray:
    """Original plus all five stocks on one sheet."""
    stocks = list_stocks()
    panels: list[tuple[str, np.ndarray]] = [("ORIGINAL", frame)]
    for stock in stocks:
        params = GradeParams(
            stock=stock.id,
            halation=None if params_base is None else params_base.halation,
            grain=None if params_base is None else params_base.grain,
            weave=0.0 if params_base is None else params_base.weave,
            anamorphic=0.0 if params_base is None else params_base.anamorphic,
            seed=2383 if params_base is None else params_base.seed,
            frame_index=0,
        )
        panels.append((stock.name.upper(), grade_frame(frame, params)))

    thumb_w = 480
    src = to_image(frame)
    scale = thumb_w / src.size[0]
    thumb_h = max(1, int(round(src.size[1] * scale)))
    cols = 3
    rows = 2
    pad = 18
    label_h = 36
    header = 64
    sheet_w = cols * thumb_w + (cols + 1) * pad
    sheet_h = header + rows * (thumb_h + label_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (12, 12, 14))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (pad, 18),
        "HALATION  ·  CONTACT SHEET",
        font=_font(28, bold=True),
        fill=(236, 232, 224),
    )

    for i, (title, img) in enumerate(panels):
        r, c = divmod(i, cols)
        x = pad + c * (thumb_w + pad)
        y = header + pad + r * (thumb_h + label_h + pad)
        thumb = to_image(img).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y))
        draw.text((x, y + thumb_h + 8), title, font=_font(18, bold=True), fill=(210, 204, 194))
    return from_image(sheet)


def _crop_zoom(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    size: tuple[int, int],
) -> Image.Image:
    crop = to_image(image).crop(box)
    return crop.resize(size, Image.Resampling.NEAREST)


def proof_sheet(
    original: np.ndarray,
    graded: dict[str, np.ndarray],
    halation_box: tuple[int, int, int, int],
    grain_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Original vs five stocks plus zoomed halation and grain crops."""
    order = [
        ("ORIGINAL", original),
        ("KODAK 2383", graded["kodak-2383"]),
        ("CINESTILL 800T", graded["cinestill-800t"]),
        ("FUJI ETERNA", graded["fuji-eterna"]),
        ("TRI-X 400", graded["trix-400"]),
        ("KODACHROME 64", graded["kodachrome-64"]),
    ]
    panel_w, panel_h = 420, 236
    pad = 20
    header = 78
    cols = 3
    rows = 2
    zoom_h = 220
    footer = 56
    sheet_w = cols * panel_w + (cols + 1) * pad
    sheet_h = header + rows * (panel_h + 34) + pad + zoom_h + footer + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (11, 11, 13))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 18), "HALATION", font=_font(34, bold=True), fill=(240, 234, 224))
    draw.text(
        (pad, 54),
        "35mm optical pipeline  ·  original vs print stocks  ·  CPU numpy / scipy",
        font=_font(16),
        fill=(168, 162, 152),
    )

    for i, (title, img) in enumerate(order):
        r, c = divmod(i, cols)
        x = pad + c * (panel_w + pad)
        y = header + r * (panel_h + 34)
        panel = to_image(img).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        sheet.paste(panel, (x, y))
        draw.rectangle((x, y, x + panel_w - 1, y + panel_h - 1), outline=(42, 40, 38))
        draw.text((x, y + panel_h + 8), title, font=_font(16, bold=True), fill=(214, 208, 198))

    zoom_y = header + rows * (panel_h + 34) + 8
    zoom_w = (sheet_w - 5 * pad) // 4
    crops = [
        ("HALATION  ORIGINAL", original, halation_box),
        ("HALATION  800T", graded["cinestill-800t"], halation_box),
        ("GRAIN  ORIGINAL", original, grain_box),
        ("GRAIN  TRI-X", graded["trix-400"], grain_box),
    ]
    for i, (title, img, box) in enumerate(crops):
        x = pad + i * (zoom_w + pad)
        zoom = _crop_zoom(img, box, (zoom_w, zoom_h - 28))
        sheet.paste(zoom, (x, zoom_y))
        draw.rectangle((x, zoom_y, x + zoom_w - 1, zoom_y + zoom_h - 29), outline=(42, 40, 38))
        draw.text((x, zoom_y + zoom_h - 22), title, font=_font(14, bold=True), fill=(196, 188, 176))

    draw.text(
        (pad, sheet_h - 36),
        "Halation: thresholded highlight scatter, red-weighted PSF.  "
        "Grain: multi-octave, luminance-dependent.",
        font=_font(14),
        fill=(150, 146, 138),
    )
    return from_image(sheet)


def v2_proof_sheet(panels: list[tuple[str, np.ndarray]], footer: str) -> np.ndarray:
    """Flexible labeled grid used by the v2 proof render."""
    if not panels:
        raise ValueError("v2 proof sheet needs at least one panel")
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    panel_w, panel_h = 420, 236
    # Keep a trailing incomplete row from leaving a large empty band.
    if len(panels) % cols:
        rows = (len(panels) + cols - 1) // cols
    pad = 18
    header = 78
    label_h = 28
    footer_h = 48
    sheet_w = cols * panel_w + (cols + 1) * pad
    sheet_h = header + rows * (panel_h + label_h + pad) + footer_h
    sheet = Image.new("RGB", (sheet_w, sheet_h), (11, 11, 13))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 16), "HALATION  v2", font=_font(32, bold=True), fill=(240, 234, 224))
    draw.text(
        (pad, 52),
        "Pinnacle Edition  ·  scopes  ·  .cube LUT  ·  optical parameter sweep",
        font=_font(15),
        fill=(168, 162, 152),
    )
    for i, (title, img) in enumerate(panels):
        r, c = divmod(i, cols)
        x = pad + c * (panel_w + pad)
        y = header + r * (panel_h + label_h + pad)
        src_img = to_image(img)
        src_img.thumbnail((panel_w, panel_h), Image.Resampling.LANCZOS)
        thumb = Image.new("RGB", (panel_w, panel_h), (8, 8, 10))
        ox = (panel_w - src_img.size[0]) // 2
        oy = (panel_h - src_img.size[1]) // 2
        thumb.paste(src_img, (ox, oy))
        sheet.paste(thumb, (x, y))
        draw.rectangle((x, y, x + panel_w - 1, y + panel_h - 1), outline=(42, 40, 38))
        draw.text((x, y + panel_h + 6), title, font=_font(14, bold=True), fill=(214, 208, 198))
    draw.text((pad, sheet_h - 32), footer, font=_font(13), fill=(150, 146, 138))
    return from_image(sheet)
