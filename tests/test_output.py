"""Tests for writing a translated chapter to disk."""

import zipfile

from PIL import Image

from manga_translate.pipeline import save_pages, write_texts


def _pages(n):
    return (Image.new("RGB", (8, 12), (i * 40, 0, 0)) for i in range(n))


def test_cbz_holds_numbered_pages(tmp_path):
    path = save_pages(_pages(3), tmp_path, "chapter-01")
    assert path == str(tmp_path / "chapter-01.cbz")
    with zipfile.ZipFile(path) as zf:
        assert zf.namelist() == ["001.png", "002.png", "003.png"]
        with zf.open("002.png") as fh:
            assert Image.open(fh).getpixel((0, 0)) == (40, 0, 0)


def test_png_writes_numbered_files(tmp_path):
    save_pages(_pages(2), tmp_path, "chapter-01", fmt="png")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["001.png", "002.png"]


def test_texts_number_pages_from_one(tmp_path):
    groups = [[{"cls": "bubble", "src": "こんにちは", "text": "Hello"}], []]
    write_texts(tmp_path, ["a.jpg", "b.jpg"], groups)
    transcript = (tmp_path / "transcript.txt").read_text(encoding="utf-8")
    translation = (tmp_path / "translation.txt").read_text(encoding="utf-8")
    assert transcript.startswith("=== PAGE 1 (a.jpg) ===\n<bubble>: こんにちは")
    assert "=== PAGE 2 (b.jpg) ===" in transcript
    assert translation.startswith("=== PAGE 1 (a.jpg) ===\n<bubble>: Hello")
