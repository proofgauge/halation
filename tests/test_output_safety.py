from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from halation import cli
from halation.io import save_image


def _source(path):
    save_image(path, np.full((36, 64, 3), 0.4))
    return path.read_bytes()


@pytest.mark.parametrize("kind", ["same", "symlink", "hardlink", "preset", "two_outputs"])
def test_grade_rejects_collisions_before_writing(tmp_path, kind):
    src, dst = tmp_path / "in.png", tmp_path / "out.png"
    original = _source(src)
    flags = []
    if kind == "same":
        dst = src
    if kind == "symlink":
        dst.symlink_to(src)
    if kind == "hardlink":
        dst.hardlink_to(src)
    if kind in ("preset", "two_outputs"):
        flags = ["--save-preset", str(src if kind == "preset" else dst)]
    args = ["grade", "--in", str(src), "--out", str(dst), "--stock", "trix-400"]
    assert cli.main(args + flags) == 1
    assert src.read_bytes() == original
    if kind in ("preset", "two_outputs"):
        assert not dst.exists()


def test_batch_detects_video_name_collision_before_starting_workers(tmp_path, capsys):
    src, dst = tmp_path / "clips", tmp_path / "graded"
    src.mkdir()
    _source(src / "a.png")
    for name in ["b.mp4", "b.mov"]:
        (src / name).touch()
    args = ["batch", "--in-dir", str(src), "--out-dir", str(dst), "--stock", "trix-400"]
    assert cli.main(args) == 1
    assert "conflicts" in capsys.readouterr().err
    assert not dst.exists()


def test_batch_cannot_save_preset_over_media(tmp_path):
    src, dst = tmp_path / "clips", tmp_path / "graded"
    original = _source(src / "a.png")
    args = ["batch", "--in-dir", str(src), "--out-dir", str(dst), "--stock", "trix-400"]
    assert cli.main(args + ["--save-preset", str(src / "a.png")]) == 1
    assert (src / "a.png").read_bytes() == original
    assert not dst.exists()


def test_failed_still_encode_keeps_previous_file(tmp_path, monkeypatch):
    src, dst = tmp_path / "in.png", tmp_path / "out.png"
    _source(src)
    dst.write_bytes(b"previous")

    def fail_save(self, path):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", fail_save)
    args = ["grade", "--in", str(src), "--out", str(dst), "--stock", "trix-400"]
    assert cli.main(args) == 1
    assert dst.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {src, dst}


def test_failed_decode_after_first_frame_keeps_previous_video(tmp_path, monkeypatch):
    def fail_decode(_src):
        yield np.zeros((36, 64, 3), dtype=np.float32)
        raise RuntimeError("corrupt frame")

    monkeypatch.setattr(cli, "iter_video_frames", fail_decode)
    monkeypatch.setattr(cli, "probe_video", lambda _: {"has_audio": False, "fps": 24})
    dst = tmp_path / "out.mp4"
    dst.write_bytes(b"previous")
    assert cli.main(["grade", "--in", "in.mp4", "--out", str(dst), "--stock", "trix-400"]) == 1
    assert dst.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [dst]
