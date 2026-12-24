from pathlib import Path

from halation.cli import main
from halation.io import load_image, save_image
from halation.scene import render_night_street


def test_batch_processes_folder(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    save_image(in_dir / "a.png", render_night_street(64, 36, t=0.1))
    save_image(in_dir / "b.png", render_night_street(64, 36, t=0.4))
    (in_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    code = main(
        [
            "batch",
            "--in-dir",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--stock",
            "kodak-2383",
            "--workers",
            "2",
            "--grain",
            "0.1",
            "--weave",
            "0",
        ]
    )
    assert code == 0
    assert (out_dir / "a.png").is_file()
    assert (out_dir / "b.png").is_file()
    graded = load_image(out_dir / "a.png")
    original = load_image(in_dir / "a.png")
    assert graded.shape == original.shape
