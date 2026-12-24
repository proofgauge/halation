"""Command-line interface for halation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from halation.compose import contact_sheet, split_screen
from halation.io import (
    VideoWriter,
    is_image,
    is_video,
    iter_video_frames,
    load_image,
    probe_video,
    save_image,
)
from halation.pipeline import GradeParams, grade_frame
from halation.stocks import get_stock, list_stocks


def _unit_interval(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0 or parsed > 1.0:
        raise argparse.ArgumentTypeError("must be in 0..1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="halation",
        description="CPU 35mm film emulation and cinema color grading",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    grade = sub.add_parser("grade", help="Grade a still or video with a film stock")
    grade.add_argument("--in", dest="input", required=True, help="Input image or video")
    grade.add_argument("--stock", required=True, help="Film stock id")
    grade.add_argument("--out", required=True, help="Output path")
    grade.add_argument("--halation", type=_unit_interval, default=None)
    grade.add_argument("--grain", type=_unit_interval, default=None)
    grade.add_argument("--weave", type=_unit_interval, default=None)
    grade.add_argument("--anamorphic", type=_unit_interval, default=0.0)
    grade.add_argument("--aspect", type=float, default=None, help="Letterbox aspect, e.g. 2.39")
    grade.add_argument("--split", action="store_true", help="Write a before/after split-screen")
    grade.add_argument("--seed", type=int, default=2383)

    sheet = sub.add_parser("contact-sheet", help="Render all stocks on one frame")
    sheet.add_argument("--in", dest="input", required=True)
    sheet.add_argument("--out", required=True)

    sub.add_parser("stocks", help="List film stocks and color-science notes")
    return parser


def _params_from_args(args: argparse.Namespace, frame_index: int = 0) -> GradeParams:
    get_stock(args.stock)
    return GradeParams(
        stock=args.stock,
        halation=args.halation,
        grain=args.grain,
        weave=args.weave,
        anamorphic=args.anamorphic,
        aspect=args.aspect,
        seed=args.seed,
        frame_index=frame_index,
    )


def _load_preview_frame(path: str):
    if is_image(path):
        return load_image(path)
    if is_video(path):
        frames = iter_video_frames(path)
        first = next(frames, None)
        if first is None:
            raise RuntimeError(f"No frames decoded from {path}")
        # Prefer a later frame when the clip is long enough.
        chosen = first
        for i, frame in enumerate(frames, start=1):
            chosen = frame
            if i >= 12:
                break
        return chosen
    raise ValueError(f"Unsupported input type: {path}")


def cmd_stocks() -> int:
    for stock in list_stocks():
        print(f"{stock.id:16}  {stock.name}")
        print(f"{'':16}  {stock.description}")
    return 0


def cmd_contact_sheet(args: argparse.Namespace) -> int:
    frame = _load_preview_frame(args.input)
    sheet = contact_sheet(frame)
    save_image(args.out, sheet)
    print(f"wrote {args.out}")
    return 0


def _grade_image(args: argparse.Namespace) -> int:
    src = load_image(args.input)
    params = _params_from_args(args, frame_index=0)
    # Stills: keep weave at the requested amount but a single frame has no temporal jitter.
    graded = grade_frame(src, params)
    out = split_screen(src, graded, get_stock(args.stock).name) if args.split else graded
    save_image(args.out, out)
    print(f"wrote {args.out}")
    return 0


def _grade_video(args: argparse.Namespace) -> int:
    meta = probe_video(args.input)
    # Probe output size from the first graded frame.
    frames = iter_video_frames(args.input)
    first = next(frames, None)
    if first is None:
        raise RuntimeError(f"No frames decoded from {args.input}")

    def process(frame, index: int):
        params = _params_from_args(args, frame_index=index)
        graded = grade_frame(frame, params)
        if args.split:
            return split_screen(frame, graded, get_stock(args.stock).name)
        return graded

    first_out = process(first, 0)
    height, width = first_out.shape[:2]
    audio = args.input if meta["has_audio"] else None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with VideoWriter(args.out, width, height, meta["fps"], audio_source=audio) as writer:
        writer.write(first_out)
        for index, frame in enumerate(frames, start=1):
            writer.write(process(frame, index))
    print(f"wrote {args.out}")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    if is_image(args.input):
        return _grade_image(args)
    if is_video(args.input):
        return _grade_video(args)
    raise ValueError(f"Unsupported input type: {args.input}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "stocks":
            return cmd_stocks()
        if args.command == "contact-sheet":
            return cmd_contact_sheet(args)
        if args.command == "grade":
            return cmd_grade(args)
        parser.error(f"unknown command {args.command}")
        return 2
    except (KeyError, ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"halation: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
