import subprocess
from pathlib import Path

import numpy as np

from halation.cli import main
from halation.io import load_image, probe_video, save_image
from halation.scene import render_night_street


def test_image_roundtrip(tmp_path: Path):
    src = tmp_path / "in.png"
    out = tmp_path / "out.png"
    frame = render_night_street(160, 90, t=0.2)
    save_image(src, frame)
    code = main(
        [
            "grade",
            "--in",
            str(src),
            "--stock",
            "kodak-2383",
            "--out",
            str(out),
            "--grain",
            "0.2",
            "--weave",
            "0",
        ]
    )
    assert code == 0
    graded = load_image(out)
    original = load_image(src)
    assert graded.shape == original.shape
    assert not np.allclose(graded, original, atol=1e-3)


def test_image_split_roundtrip(tmp_path: Path):
    src = tmp_path / "in.png"
    out = tmp_path / "split.png"
    save_image(src, render_night_street(128, 72))
    assert (
        main(
            [
                "grade",
                "--in",
                str(src),
                "--stock",
                "fuji-eterna",
                "--out",
                str(out),
                "--split",
                "--weave",
                "0",
            ]
        )
        == 0
    )
    split = load_image(out)
    assert split.shape[1] == 128 * 2 + 4


def _make_video(path: Path, with_audio: bool) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x334455:s=96x64:d=0.25:r=8",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=0.25", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.check_call(cmd)


def test_video_roundtrip_preserves_audio(tmp_path: Path):
    src = tmp_path / "in.mp4"
    out = tmp_path / "out.mp4"
    _make_video(src, with_audio=True)
    assert probe_video(src)["has_audio"] is True
    code = main(
        [
            "grade",
            "--in",
            str(src),
            "--stock",
            "cinestill-800t",
            "--out",
            str(out),
            "--halation",
            "0.5",
            "--grain",
            "0.2",
            "--weave",
            "0.2",
        ]
    )
    assert code == 0
    meta = probe_video(out)
    assert meta["width"] == 96
    assert meta["height"] == 64
    assert meta["has_audio"] is True


def test_video_split_roundtrip(tmp_path: Path):
    src = tmp_path / "in.mp4"
    out = tmp_path / "split.mp4"
    _make_video(src, with_audio=False)
    assert (
        main(
            [
                "grade",
                "--in",
                str(src),
                "--stock",
                "trix-400",
                "--out",
                str(out),
                "--split",
                "--weave",
                "0.1",
            ]
        )
        == 0
    )
    meta = probe_video(out)
    assert meta["width"] == 96 * 2 + 4
    assert meta["has_audio"] is False
