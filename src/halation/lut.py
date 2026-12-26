"""Adobe / DaVinci Resolve .cube 3D LUT import, export, and trilinear apply."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from halation.color import expand_display_highlights, linear_to_srgb, srgb_to_linear
from halation.output import staged_file
from halation.stocks import apply_stock, get_stock


@dataclass
class CubeLUT:
    size: int
    table: np.ndarray
    title: str = "halation"
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError("LUT_3D_SIZE must be at least 2")
        limits = np.asarray([self.domain_min, self.domain_max], dtype=np.float32)
        if limits.shape != (2, 3) or not np.isfinite(limits).all():
            raise ValueError("LUT domain needs three finite bounds per endpoint")
        if np.any(limits[1] <= limits[0]):
            raise ValueError("LUT domain maximum must exceed minimum for every channel")
        table = np.asarray(self.table, dtype=np.float32)
        if table.shape != (self.size, self.size, self.size, 3):
            raise ValueError(
                f"LUT table shape {table.shape} does not match size {self.size}"
            )
        if not np.isfinite(table).all():
            raise ValueError("LUT samples must be finite")
        self.table = table


def _parse_triplet(parts: list[str], label: str) -> tuple[float, float, float]:
    if len(parts) != 3:
        raise ValueError(f"{label} needs three floats")
    return float(parts[0]), float(parts[1]), float(parts[2])


def load_cube(path: str | Path) -> CubeLUT:
    """Load a 3D .cube LUT. Red varies fastest, matching Resolve / Adobe."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"LUT not found: {path}")

    size: int | None = None
    title = path.stem
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    samples: list[tuple[float, float, float]] = []

    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # Titles may contain literal '#' characters.
        if line.split(None, 1)[0].upper() == "TITLE":
            title = line[5:].strip().strip('"') or title
            continue
        fields = line.partition("#")[0].split()
        key, values = fields[0].upper(), fields[1:]
        try:
            if key == "LUT_1D_SIZE":
                raise ValueError("1D LUTs are unsupported, export a 3D .cube")
            if key == "LUT_3D_SIZE":
                if len(values) != 1 or size is not None:
                    raise ValueError("expected one LUT_3D_SIZE with a single integer")
                size = int(values[0])
            elif key == "DOMAIN_MIN":
                domain_min = _parse_triplet(values, key)
            elif key == "DOMAIN_MAX":
                domain_max = _parse_triplet(values, key)
            elif key == "LUT_3D_INPUT_RANGE":
                if len(values) != 2:
                    raise ValueError("LUT_3D_INPUT_RANGE needs two floats")
                domain_min = (float(values[0]),) * 3
                domain_max = (float(values[1]),) * 3
            else:
                samples.append(_parse_triplet(fields, "LUT sample"))
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc

    if size is None:
        raise ValueError(f"{path} is missing LUT_3D_SIZE")
    if size < 2:
        raise ValueError(f"{path}: LUT_3D_SIZE must be at least 2")
    expected = size * size * size
    if len(samples) != expected:
        raise ValueError(f"{path} has {len(samples)} samples, expected {expected}")

    # File order: B outer, G, R fastest. reshape yields table[b, g, r].
    table = np.asarray(samples, dtype=np.float32).reshape(size, size, size, 3)
    return CubeLUT(
        size=size,
        table=table,
        title=title,
        domain_min=domain_min,
        domain_max=domain_max,
    )


def cube_text(lut: CubeLUT) -> str:
    lines = [
        f'TITLE "{lut.title}"',
        f"LUT_3D_SIZE {lut.size}",
        "DOMAIN_MIN {:.9g} {:.9g} {:.9g}".format(*lut.domain_min),
        "DOMAIN_MAX {:.9g} {:.9g} {:.9g}".format(*lut.domain_max),
        "",
    ]
    # Write R fastest, then G, then B.
    for b in range(lut.size):
        for g in range(lut.size):
            for r in range(lut.size):
                rgb = lut.table[b, g, r]
                lines.append(f"{rgb[0]:.6f} {rgb[1]:.6f} {rgb[2]:.6f}")
    return "\n".join(lines) + "\n"


def write_cube(path: str | Path, lut: CubeLUT) -> None:
    with staged_file(path) as candidate:
        candidate.write_text(cube_text(lut), encoding="utf-8")


def apply_lut(srgb: np.ndarray, lut: CubeLUT) -> np.ndarray:
    """Apply a 3D LUT with trilinear interpolation in display-referred sRGB."""
    rgb = np.asarray(srgb, dtype=np.float32)
    if rgb.shape[-1:] != (3,):
        raise ValueError("LUT input needs a final axis of three RGB channels")
    pixels = rgb.reshape(-1, 3)
    out = np.empty_like(pixels)
    dmin = np.asarray(lut.domain_min, dtype=np.float32)
    dmax = np.asarray(lut.domain_max, dtype=np.float32)

    # Keep eight corner gathers and their intermediates off the full frame.
    block = 65536
    for start in range(0, len(pixels), block):
        chunk = pixels[start : start + block]
        if not np.isfinite(chunk).all():
            raise ValueError("LUT input must be finite")
        coords = (np.clip(chunk, dmin, dmax) - dmin) / (dmax - dmin)
        out[start : start + block] = _interpolate(coords * (lut.size - 1), lut)
    return out.reshape(rgb.shape)


def _interpolate(coords: np.ndarray, lut: CubeLUT) -> np.ndarray:
    r = coords[..., 0]
    g = coords[..., 1]
    b = coords[..., 2]
    r0 = np.floor(r).astype(np.int32)
    g0 = np.floor(g).astype(np.int32)
    b0 = np.floor(b).astype(np.int32)
    r1 = np.clip(r0 + 1, 0, lut.size - 1)
    g1 = np.clip(g0 + 1, 0, lut.size - 1)
    b1 = np.clip(b0 + 1, 0, lut.size - 1)
    r0 = np.clip(r0, 0, lut.size - 1)
    g0 = np.clip(g0, 0, lut.size - 1)
    b0 = np.clip(b0, 0, lut.size - 1)

    rd = (r - r0.astype(np.float32))[..., None]
    gd = (g - g0.astype(np.float32))[..., None]
    bd = (b - b0.astype(np.float32))[..., None]

    c000 = lut.table[b0, g0, r0]
    c100 = lut.table[b0, g0, r1]
    c010 = lut.table[b0, g1, r0]
    c110 = lut.table[b0, g1, r1]
    c001 = lut.table[b1, g0, r0]
    c101 = lut.table[b1, g0, r1]
    c011 = lut.table[b1, g1, r0]
    c111 = lut.table[b1, g1, r1]

    c00 = c000 * (1.0 - rd) + c100 * rd
    c10 = c010 * (1.0 - rd) + c110 * rd
    c01 = c001 * (1.0 - rd) + c101 * rd
    c11 = c011 * (1.0 - rd) + c111 * rd
    c0 = c00 * (1.0 - gd) + c10 * gd
    c1 = c01 * (1.0 - gd) + c11 * gd
    out = c0 * (1.0 - bd) + c1 * bd
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def identity_lut(size: int = 17) -> CubeLUT:
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    table = np.stack([rr, gg, bb], axis=-1)
    return CubeLUT(size=size, table=table, title="identity")


def apply_color_balance(
    linear: np.ndarray,
    exposure: float = 0.0,
    temp: float = 0.0,
    tint: float = 0.0,
) -> np.ndarray:
    """Apply EV exposure plus warm/cool and green/magenta balance in linear light."""
    rgb = np.asarray(linear, dtype=np.float32) * np.float32(2.0 ** exposure)
    # Positive temp warms (more red, less blue). Positive tint shifts toward magenta.
    gains = np.array(
        [
            1.0 + 0.28 * temp,
            1.0 - 0.22 * tint,
            1.0 - 0.28 * temp,
        ],
        dtype=np.float32,
    )
    gains = np.maximum(gains, 0.05)
    return (rgb * gains).astype(np.float32)


def apply_contrast_saturation(
    display_linear: np.ndarray,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> np.ndarray:
    from halation.color import luminance

    rgb = np.asarray(display_linear, dtype=np.float32)
    if abs(contrast - 1.0) > 1e-6:
        rgb = 0.18 + (rgb - 0.18) * contrast
    if abs(saturation - 1.0) > 1e-6:
        luma = luminance(np.clip(rgb, 0.0, 1.0))[..., None]
        rgb = luma + saturation * (rgb - luma)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def color_transform_srgb(
    srgb: np.ndarray,
    stock_id: str,
    exposure: float = 0.0,
    temp: float = 0.0,
    tint: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> np.ndarray:
    """Display-referred color transform used to bake a stock into a .cube LUT."""
    stock = get_stock(stock_id)
    linear = srgb_to_linear(np.clip(srgb, 0.0, 1.0))
    linear = expand_display_highlights(linear)
    linear = apply_color_balance(linear, exposure, temp, tint)
    graded = apply_stock(
        linear,
        stock,
        contrast_scale=contrast,
        saturation_scale=saturation,
    )
    return linear_to_srgb(graded)


def export_stock_lut(
    stock_id: str,
    size: int = 33,
    title: str | None = None,
    exposure: float = 0.0,
    temp: float = 0.0,
    tint: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> CubeLUT:
    if size < 2 or size > 65:
        raise ValueError("LUT size must be in 2..65")
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    lattice = np.stack([rr, gg, bb], axis=-1)
    mapped = color_transform_srgb(
        lattice,
        stock_id,
        exposure=exposure,
        temp=temp,
        tint=tint,
        contrast=contrast,
        saturation=saturation,
    )
    stock = get_stock(stock_id)
    lut_title = title or f"halation {stock.id}"
    return CubeLUT(size=size, table=mapped.astype(np.float32), title=lut_title)
