import numpy as np

from halation.cli import main
from halation.compose import contact_sheet, split_screen
from halation.io import load_image, save_image
from halation.stocks import list_stocks


def test_split_screen_layout_and_label_region():
    before = np.zeros((80, 120, 3), dtype=np.float32)
    after = np.ones((80, 120, 3), dtype=np.float32) * 0.7
    split = split_screen(before, after, "kodak-2383")
    assert split.shape[0] == 80
    assert split.shape[1] == 120 * 2 + 4
    # Sample below the labels: left stays dark, right stays bright.
    assert float(split[50:, 8:50].mean()) < 0.05
    assert float(split[50:, 140:200].mean()) > 0.6


def test_contact_sheet_contains_all_stocks(tmp_path):
    frame = np.linspace(0, 1, 32 * 48 * 3, dtype=np.float32).reshape(32, 48, 3)
    sheet = contact_sheet(frame)
    assert sheet.ndim == 3
    assert sheet.shape[1] > frame.shape[1]
    assert sheet.shape[0] > frame.shape[0]
    # CLI path
    src = tmp_path / "in.png"
    out = tmp_path / "sheet.png"
    save_image(src, frame)
    assert main(["contact-sheet", "--in", str(src), "--out", str(out)]) == 0
    loaded = load_image(out)
    assert loaded.shape[0] > 32
    assert len(list_stocks()) == 5


def test_stocks_command(capsys):
    assert main(["stocks"]) == 0
    text = capsys.readouterr().out
    for stock in list_stocks():
        assert stock.id in text
        assert stock.description[:20] in text
