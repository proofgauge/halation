"""Generate proof sheet and demo video artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from halation.compose import proof_sheet, split_screen
from halation.io import VideoWriter, save_image
from halation.pipeline import GradeParams, grade_frame
from halation.scene import render_night_street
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render halation proof artifacts")
    parser.add_argument("--sheet", default="/opt/cursor/artifacts/halation-proof-sheet.png")
    parser.add_argument("--demo", default="/opt/cursor/artifacts/halation-demo.mp4")
    args = parser.parse_args(argv)
    write_proof_sheet(args.sheet)
    write_demo_video(args.demo)
    print(f"wrote {args.sheet}")
    print(f"wrote {args.demo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
