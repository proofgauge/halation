"""Command-line interface for halation."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from halation.batch import run_batch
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
from halation.lut import export_stock_lut, load_cube, write_cube
from halation.pipeline import GradeParams, grade_frame
from halation.preset import load_preset, save_preset
from halation.scopes import attach_scopes
from halation.stocks import get_stock, list_stocks


def _unit_interval(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0 or parsed > 1.0:
        raise argparse.ArgumentTypeError("must be in 0..1")
    return parsed


def _positive(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def add_look_arguments(parser: argparse.ArgumentParser, stock_required: bool = True) -> None:
    parser.add_argument("--stock", required=stock_required, help="Film stock id")
    parser.add_argument("--halation", type=_unit_interval, default=None)
    parser.add_argument("--grain", type=_unit_interval, default=None)
    parser.add_argument("--weave", type=_unit_interval, default=None)
    parser.add_argument("--anamorphic", type=_unit_interval, default=None)
    parser.add_argument("--aspect", type=float, default=None, help="Letterbox aspect, e.g. 2.39")
    parser.add_argument("--exposure", type=float, default=None, help="Exposure in EV stops")
    parser.add_argument("--temp", type=float, default=None, help="Warm/cool balance, +warm")
    parser.add_argument("--tint", type=float, default=None, help="Green/magenta, +magenta")
    parser.add_argument("--contrast", type=_positive, default=None)
    parser.add_argument("--saturation", type=float, default=None)
    parser.add_argument("--halation-threshold", type=float, default=None)
    parser.add_argument("--halation-radius", type=_positive, default=None)
    parser.add_argument("--grain-size", type=_positive, default=None)
    parser.add_argument("--ca", type=_unit_interval, default=None, help="Chromatic aberration")
    parser.add_argument("--vignette", type=_unit_interval, default=None)
    parser.add_argument("--lut", default=None, help="External .cube 3D LUT")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--preset-file", default=None, help="Load JSON/YAML grade preset")
    parser.add_argument("--save-preset", default=None, help="Write the resolved preset")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="halation",
        description="CPU 35mm film emulation and cinema color grading",
    )
    parser.add_argument("--version", action="version", version="halation 2.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    grade = sub.add_parser("grade", help="Grade a still or video with a film stock")
    grade.add_argument("--in", dest="input", required=True, help="Input image or video")
    grade.add_argument("--out", required=True, help="Output path")
    add_look_arguments(grade, stock_required=False)
    grade.add_argument("--split", action="store_true", help="Write a before/after split-screen")
    grade.add_argument(
        "--scopes",
        action="store_true",
        help="Append RGB parade, waveform, vectorscope",
    )

    sheet = sub.add_parser("contact-sheet", help="Render all stocks on one frame")
    sheet.add_argument("--in", dest="input", required=True)
    sheet.add_argument("--out", required=True)
    sheet.add_argument("--scopes", action="store_true")

    export = sub.add_parser("export-lut", help="Export a stock look as a .cube 3D LUT")
    export.add_argument("--stock", required=True)
    export.add_argument("--size", type=int, default=33)
    export.add_argument("--out", required=True)
    export.add_argument("--exposure", type=float, default=0.0)
    export.add_argument("--temp", type=float, default=0.0)
    export.add_argument("--tint", type=float, default=0.0)
    export.add_argument("--contrast", type=_positive, default=1.0)
    export.add_argument("--saturation", type=float, default=1.0)
    export.add_argument("--title", default=None)

    batch = sub.add_parser("batch", help="Grade a folder of stills and videos in parallel")
    batch.add_argument("--in-dir", required=True)
    batch.add_argument("--out-dir", required=True)
    add_look_arguments(batch, stock_required=False)
    batch.add_argument("--workers", type=int, default=None)
    batch.add_argument("--split", action="store_true")
    batch.add_argument("--scopes", action="store_true")

    studio = sub.add_parser("studio", help="Open the local color-grading studio")
    studio.add_argument("--host", default="127.0.0.1")
    studio.add_argument("--port", type=int, default=8766)
    studio.add_argument("--no-open", action="store_true", help="Do not open a browser")

    sub.add_parser("stocks", help="List film stocks and color-science notes")
    return parser


def _preset_defaults() -> dict:
    return {
        "stock": None,
        "halation": None,
        "grain": None,
        "weave": None,
        "anamorphic": 0.0,
        "aspect": None,
        "exposure": 0.0,
        "temp": 0.0,
        "tint": 0.0,
        "contrast": 1.0,
        "saturation": 1.0,
        "halation_threshold": None,
        "halation_radius": None,
        "grain_size": 1.0,
        "ca": None,
        "vignette": None,
        "lut": None,
        "seed": 2383,
        "split": False,
        "scopes": False,
    }


def resolve_look(args: argparse.Namespace) -> tuple[GradeParams, dict]:
    merged = _preset_defaults()
    if getattr(args, "preset_file", None):
        merged.update(load_preset(args.preset_file))

    cli_map = {
        "stock": getattr(args, "stock", None),
        "halation": getattr(args, "halation", None),
        "grain": getattr(args, "grain", None),
        "weave": getattr(args, "weave", None),
        "anamorphic": getattr(args, "anamorphic", None),
        "aspect": getattr(args, "aspect", None),
        "exposure": getattr(args, "exposure", None),
        "temp": getattr(args, "temp", None),
        "tint": getattr(args, "tint", None),
        "contrast": getattr(args, "contrast", None),
        "saturation": getattr(args, "saturation", None),
        "halation_threshold": getattr(args, "halation_threshold", None),
        "halation_radius": getattr(args, "halation_radius", None),
        "grain_size": getattr(args, "grain_size", None),
        "ca": getattr(args, "ca", None),
        "vignette": getattr(args, "vignette", None),
        "lut": getattr(args, "lut", None),
        "seed": getattr(args, "seed", None),
    }
    for key, value in cli_map.items():
        if value is not None:
            merged[key] = value

    if getattr(args, "split", False):
        merged["split"] = True
    if getattr(args, "scopes", False):
        merged["scopes"] = True

    if not merged.get("stock") and not merged.get("lut"):
        raise ValueError("provide --stock, --lut, or a preset with one of those")
    if not merged.get("stock"):
        merged["stock"] = "kodak-2383"
    get_stock(str(merged["stock"]))

    params = GradeParams(
        stock=str(merged["stock"]),
        halation=merged.get("halation"),
        grain=merged.get("grain"),
        weave=merged.get("weave"),
        anamorphic=float(merged.get("anamorphic") or 0.0),
        aspect=merged.get("aspect"),
        vignette=merged.get("vignette"),
        ca=merged.get("ca"),
        seed=int(merged.get("seed") or 2383),
        exposure=float(merged.get("exposure") or 0.0),
        temp=float(merged.get("temp") or 0.0),
        tint=float(merged.get("tint") or 0.0),
        contrast=float(merged.get("contrast") or 1.0),
        saturation=float(
            merged["saturation"] if merged.get("saturation") is not None else 1.0
        ),
        halation_threshold=merged.get("halation_threshold"),
        halation_radius=merged.get("halation_radius"),
        grain_size=float(merged.get("grain_size") or 1.0),
        lut_path=merged.get("lut"),
    )
    return params, merged


def _params_from_args(args: argparse.Namespace, frame_index: int = 0) -> GradeParams:
    params, _ = resolve_look(args)
    params.frame_index = frame_index
    return params


def _load_preview_frame(path: str):
    if is_image(path):
        return load_image(path)
    if is_video(path):
        frames = iter_video_frames(path)
        first = next(frames, None)
        if first is None:
            raise RuntimeError(f"No frames decoded from {path}")
        chosen = first
        for i, frame in enumerate(frames, start=1):
            chosen = frame
            if i >= 12:
                break
        return chosen
    raise ValueError(f"Unsupported input type: {path}")


def _label_for(params: GradeParams) -> str:
    if params.lut_path:
        return Path(params.lut_path).stem
    return get_stock(params.stock).name


def _decorate(src, graded, params: GradeParams, split: bool, scopes: bool):
    out = split_screen(src, graded, _label_for(params)) if split else graded
    if scopes:
        probe = graded if not split else graded
        out = attach_scopes(out, source_for_scopes=probe)
    return out


def grade_path(
    src: str | Path,
    dst: str | Path,
    params: GradeParams,
    split: bool = False,
    scopes: bool = False,
) -> None:
    src = str(src)
    dst = str(dst)
    if is_image(src):
        frame = load_image(src)
        graded = grade_frame(frame, params)
        save_image(dst, _decorate(frame, graded, params, split, scopes))
        return
    if is_video(src):
        _grade_video_path(src, dst, params, split, scopes)
        return
    raise ValueError(f"Unsupported input type: {src}")


def cmd_stocks() -> int:
    for stock in list_stocks():
        print(f"{stock.id:16}  {stock.name}")
        print(f"{'':16}  {stock.description}")
    return 0


def cmd_contact_sheet(args: argparse.Namespace) -> int:
    frame = _load_preview_frame(args.input)
    sheet = contact_sheet(frame)
    if args.scopes:
        sheet = attach_scopes(sheet, source_for_scopes=frame)
    save_image(args.out, sheet)
    print(f"wrote {args.out}")
    return 0


def cmd_export_lut(args: argparse.Namespace) -> int:
    lut = export_stock_lut(
        args.stock,
        size=args.size,
        title=args.title,
        exposure=args.exposure,
        temp=args.temp,
        tint=args.tint,
        contrast=args.contrast,
        saturation=args.saturation,
    )
    write_cube(args.out, lut)
    print(f"wrote {args.out}")
    return 0


def _grade_image(args: argparse.Namespace) -> int:
    src = load_image(args.input)
    params, merged = resolve_look(args)
    graded = grade_frame(src, params)
    out = _decorate(src, graded, params, bool(merged.get("split")), bool(merged.get("scopes")))
    save_image(args.out, out)
    if args.save_preset:
        save_preset(args.save_preset, merged)
    print(f"wrote {args.out}")
    return 0


def _grade_video_path(
    src: str,
    dst: str,
    params: GradeParams,
    split: bool,
    scopes: bool,
) -> None:
    # Resolve one look for the whole clip even if the file changes during grading.
    if params.lut is None and params.lut_path:
        params = replace(params, lut=load_cube(params.lut_path))
    meta = probe_video(src)
    frames = iter_video_frames(src)
    first = next(frames, None)
    if first is None:
        raise RuntimeError(f"No frames decoded from {src}")

    def process(frame, index: int):
        params.frame_index = index
        graded = grade_frame(frame, params)
        return _decorate(frame, graded, params, split, scopes)

    first_out = process(first, 0)
    height, width = first_out.shape[:2]
    audio = src if meta["has_audio"] else None
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with VideoWriter(dst, width, height, meta["fps"], audio_source=audio) as writer:
        writer.write(first_out)
        for index, frame in enumerate(frames, start=1):
            writer.write(process(frame, index))


def _grade_video(args: argparse.Namespace) -> int:
    params, merged = resolve_look(args)
    _grade_video_path(
        args.input,
        args.out,
        params,
        bool(merged.get("split")),
        bool(merged.get("scopes")),
    )
    if args.save_preset:
        save_preset(args.save_preset, merged)
    print(f"wrote {args.out}")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    if is_image(args.input):
        return _grade_image(args)
    if is_video(args.input):
        return _grade_video(args)
    raise ValueError(f"Unsupported input type: {args.input}")


def cmd_studio(args: argparse.Namespace) -> int:
    from halation.studio import serve_studio

    return serve_studio(host=args.host, port=args.port, open_browser=not args.no_open)


def cmd_batch(args: argparse.Namespace) -> int:
    params, merged = resolve_look(args)
    if args.save_preset:
        save_preset(args.save_preset, merged)
    summary = run_batch(
        args.in_dir,
        args.out_dir,
        params,
        workers=args.workers,
        split=bool(merged.get("split")),
        scopes=bool(merged.get("scopes")),
    )
    return 0 if summary["failed"] == 0 else 1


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
        if args.command == "export-lut":
            return cmd_export_lut(args)
        if args.command == "batch":
            return cmd_batch(args)
        if args.command == "studio":
            return cmd_studio(args)
        parser.error(f"unknown command {args.command}")
        return 2
    except (KeyError, ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"halation: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
