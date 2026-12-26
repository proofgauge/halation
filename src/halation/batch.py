"""Parallel folder grading for stills and video."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from halation.io import is_image, is_video
from halation.output import validate_targets
from halation.pipeline import GradeParams


def list_media(folder: str | Path) -> list[Path]:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Input folder not found: {root}")
    files = [
        path
        for path in sorted(root.iterdir())
        if path.is_file() and (is_image(path) or is_video(path))
    ]
    return files


def _grade_one(job: dict) -> tuple[str, str, str | None]:
    from halation.cli import grade_path

    src = job["src"]
    dst = job["dst"]
    try:
        # Keep in-memory LUTs and give each video its own frame counter.
        params = replace(job["params"])
        grade_path(
            src,
            dst,
            params,
            split=job["split"],
            scopes=job["scopes"],
        )
        return src, dst, None
    except Exception as exc:  # noqa: BLE001 - batch must keep going and report
        return src, dst, str(exc)


def run_batch(
    in_dir: str | Path,
    out_dir: str | Path,
    params: GradeParams,
    workers: int | None = None,
    split: bool = False,
    scopes: bool = False,
    *,
    preset_file: str | Path | None = None,
    save_preset_path: str | Path | None = None,
) -> dict:
    files = list_media(in_dir)
    if not files:
        raise RuntimeError(f"No images or videos found in {in_dir}")
    out_root = Path(out_dir)

    worker_count = workers if workers is not None else max(1, min(4, os.cpu_count() or 1))
    if worker_count < 1:
        raise ValueError("workers must be >= 1")

    jobs = []
    for src in files:
        suffix = ".mp4" if is_video(src) else src.suffix.lower()
        dst = out_root / f"{src.stem}{suffix}"
        jobs.append(
            {
                "src": str(src),
                "dst": str(dst),
                "params": params,
                "split": split,
                "scopes": scopes,
            }
        )

    validate_targets(
        [*files, params.lut_path, preset_file],
        [save_preset_path, *(job["dst"] for job in jobs)],
    )
    out_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ok = 0
    failed: list[tuple[str, str]] = []
    if worker_count == 1:
        results = [_grade_one(job) for job in jobs]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(_grade_one, job) for job in jobs]
            for future in as_completed(futures):
                results.append(future.result())

    for src, dst, error in results:
        if error is None:
            ok += 1
            print(f"graded {Path(src).name} -> {dst}")
        else:
            failed.append((src, error))
            print(f"failed {Path(src).name}: {error}")

    elapsed = time.perf_counter() - started
    summary = {
        "total": len(files),
        "ok": ok,
        "failed": len(failed),
        "seconds": elapsed,
        "workers": worker_count,
        "errors": failed,
    }
    print(
        f"batch complete: {ok}/{len(files)} ok, {len(failed)} failed, "
        f"{elapsed:.2f}s, workers={worker_count}"
    )
    return summary
