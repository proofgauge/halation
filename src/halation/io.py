"""Still-image and FFmpeg video I/O."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from PIL import Image

from halation.output import staged_file

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg and ffprobe are required for video I/O")


def load_image(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return (np.asarray(rgb, dtype=np.float32) / 255.0).astype(np.float32)


def save_image(path: str | Path, srgb: np.ndarray) -> None:
    arr = np.clip(np.asarray(srgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    with staged_file(path) as candidate:
        Image.fromarray(arr, mode="RGB").save(candidate)


def probe_video(path: str | Path) -> dict:
    require_ffmpeg()
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        detail = exc.output.decode("utf-8", errors="replace").strip() if exc.output else str(exc)
        raise RuntimeError(f"ffprobe failed for {path}: {detail}") from exc
    info = json.loads(raw)
    video = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"No video stream in {path}")
    audio = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    fps_txt = video.get("avg_frame_rate") or video.get("r_frame_rate") or "24/1"
    num, den = fps_txt.split("/")
    fps = float(num) / float(den) if float(den) else 24.0
    if fps <= 1e-3:
        fps = 24.0
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": fps,
        "has_audio": audio is not None,
        "nb_frames": (
            int(video["nb_frames"]) if video.get("nb_frames") not in (None, "N/A") else None
        ),
    }


def iter_video_frames(path: str | Path) -> Iterator[np.ndarray]:
    meta = probe_video(path)
    width, height = meta["width"], meta["height"]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-vsync",
        "0",
        "pipe:1",
    ]
    # FFmpeg can produce diagnostics while stdout is still being consumed.
    # Redirect them to a file so a full stderr pipe cannot stall the decoder.
    with TemporaryFile() as errors, subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=errors
    ) as proc:
        assert proc.stdout is not None
        frame_bytes = width * height * 3
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) != frame_bytes:
                raise RuntimeError("ffmpeg returned a truncated video frame")
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
            yield (frame.astype(np.float32) / 255.0).astype(np.float32)
        if proc.wait() != 0:
            errors.seek(0)
            err = errors.read(8192).decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg decode failed ({proc.returncode}): {err.strip()}")


class VideoWriter:
    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        audio_source: str | Path | None = None,
    ) -> None:
        require_ffmpeg()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width + (width % 2)
        self.height = height + (height % 2)
        self._src_w = width
        self._src_h = height
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if audio_source is not None:
            cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
        cmd += [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        self._errors = TemporaryFile()
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._errors)
        except OSError:
            self._errors.close()
            raise

    def write(self, srgb: np.ndarray) -> None:
        assert self.proc.stdin is not None
        frame = np.clip(np.asarray(srgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if frame.shape[1] != self._src_w or frame.shape[0] != self._src_h:
            raise ValueError("frame size changed during encode")
        if self.width != self._src_w or self.height != self._src_h:
            canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            canvas[: self._src_h, : self._src_w] = frame
            frame = canvas
        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self._errors.closed:
            return
        with self._errors as errors:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
            finally:
                code = self.proc.wait()
            if code:
                errors.seek(0)
                detail = errors.read(8192).decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg encode failed ({code}): {detail.strip()}")

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
