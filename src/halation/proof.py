"""Generate proof sheet and demo video artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from halation.compose import proof_sheet, split_screen, v2_proof_sheet
from halation.io import VideoWriter, save_image
from halation.lut import CubeLUT, export_stock_lut, write_cube
from halation.pipeline import GradeParams, grade_frame
from halation.scene import render_night_street
from halation.scopes import attach_scopes, render_scopes_strip
from halation.stocks import list_stocks


def _grade_all(frame: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for stock in list_stocks():
        params = GradeParams(stock=stock.id, weave=0.0, frame_index=0, seed=2383)
        out[stock.id] = grade_frame(frame, params)
    return out


def write_proof_sheet(path: str | Path, width: int = 1280, height: int = 720) -> None:
    original = render_night_street(width, height, t=0.35)
    graded = _grade_all(original)
    # Lamp core on the left practical, midtone brick for grain.
    halation_box = (int(width * 0.28), int(height * 0.22), int(width * 0.40), int(height * 0.38))
    grain_box = (int(width * 0.03), int(height * 0.40), int(width * 0.16), int(height * 0.58))
    sheet = proof_sheet(original, graded, halation_box, grain_box)
    save_image(path, sheet)


def write_demo_video(
    path: str | Path,
    width: int = 960,
    height: int = 540,
    frames: int = 72,
    fps: float = 24.0,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Split doubles width and adds a 4px divider.
    out_w = width * 2 + 4
    out_h = height
    with VideoWriter(path, out_w, out_h, fps, audio_source=None) as writer:
        for i in range(frames):
            t = i / fps
            original = render_night_street(width, height, t=t)
            graded = grade_frame(
                original,
                GradeParams(
                    stock="cinestill-800t",
                    weave=0.35,
                    anamorphic=0.25,
                    frame_index=i,
                    seed=2383,
                ),
            )
            split = split_screen(original, graded, "CineStill 800T")
            writer.write(split)


def _custom_warm_lut(size: int = 17) -> CubeLUT:
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(axis, axis, axis, indexing="ij")
    r = np.clip(rr * 1.08 + 0.04, 0.0, 1.0)
    g = np.clip(gg * 0.98, 0.0, 1.0)
    b = np.clip(bb * 0.86, 0.0, 1.0)
    table = np.stack([r, g, b], axis=-1).astype(np.float32)
    return CubeLUT(size=size, table=table, title="halation warm print")


def write_v2_proof_sheet(path: str | Path, width: int = 960, height: int = 540) -> None:
    original = render_night_street(width, height, t=0.35)
    base = GradeParams(
        stock="kodak-2383",
        weave=0.0,
        grain=0.22,
        frame_index=0,
        seed=2383,
    )
    graded = grade_frame(original, base)
    scopes = attach_scopes(graded, source_for_scopes=graded)
    scopes_panel = render_scopes_strip(graded, width=840, height=236)

    lut = _custom_warm_lut()
    lut_path = Path("/tmp/halation-v2-warm.cube")
    write_cube(lut_path, lut)
    lut_grade = grade_frame(
        original,
        GradeParams(
            stock="kodak-2383",
            lut_path=str(lut_path),
            halation=0.85,
            grain=0.28,
            weave=0.0,
            exposure=0.15,
            temp=0.12,
        ),
    )

    sweep = []
    for amount in (0.15, 0.55, 1.0):
        sweep.append(
            grade_frame(
                original,
                GradeParams(
                    stock="cinestill-800t",
                    halation=amount,
                    grain=0.2,
                    weave=0.0,
                    halation_radius=1.1 + amount,
                ),
            )
        )

    cool = grade_frame(
        original,
        GradeParams(
            stock="fuji-eterna",
            weave=0.0,
            exposure=-0.35,
            temp=-0.35,
            tint=0.18,
            contrast=1.15,
            saturation=0.85,
            vignette=0.45,
            ca=0.35,
        ),
    )
    warm = grade_frame(
        original,
        GradeParams(
            stock="kodachrome-64",
            weave=0.0,
            exposure=0.4,
            temp=0.4,
            tint=-0.12,
            contrast=1.2,
            saturation=1.25,
            grain_size=1.4,
        ),
    )
    exported = export_stock_lut("kodak-2383", size=17, exposure=0.1, temp=0.08)
    export_path = Path("/tmp/halation-v2-2383.cube")
    write_cube(export_path, exported)
    baked = grade_frame(
        original,
        GradeParams(
            stock="kodak-2383",
            lut_path=str(export_path),
            halation=0.5,
            grain=0.2,
            weave=0.0,
        ),
    )

    panels = [
        ("ORIGINAL", original),
        ("KODAK 2383 + SCOPES", scopes),
        ("RGB PARADE / WAVEFORM / VECTOR", scopes_panel),
        ("CUSTOM .CUBE + HALATION", lut_grade),
        ("HALATION 0.15", sweep[0]),
        ("HALATION 0.55", sweep[1]),
        ("HALATION 1.00", sweep[2]),
        ("COOL ET / TINT / CA", cool),
        ("WARM EXPOSURE / GRAIN SIZE", warm),
        ("EXPORTED 2383 .CUBE", baked),
    ]
    sheet = v2_proof_sheet(
        panels,
        "Scopes: RGB parade, luma waveform, vectorscope.  "
        "LUT path keeps optical halation, grain, and lens artifacts.",
    )
    save_image(path, sheet)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render halation proof artifacts")
    parser.add_argument("--sheet", default="/opt/cursor/artifacts/halation-proof-sheet.png")
    parser.add_argument("--demo", default="/opt/cursor/artifacts/halation-demo.mp4")
    parser.add_argument("--v2-sheet", default="/opt/cursor/artifacts/halation-v2-proof-sheet.png")
    parser.add_argument("--skip-v1", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_v1:
        write_proof_sheet(args.sheet)
        write_demo_video(args.demo)
        print(f"wrote {args.sheet}")
        print(f"wrote {args.demo}")
    write_v2_proof_sheet(args.v2_sheet)
    print(f"wrote {args.v2_sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
