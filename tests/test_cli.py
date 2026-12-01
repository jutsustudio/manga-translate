"""Tests for how command-line sources become chapters."""

from manga_translate.cli import _expand_sources


def test_folder_of_archives_becomes_one_chapter_each(tmp_path):
    for name in ("ch10.cbz", "ch2.zip", "notes.txt"):
        (tmp_path / name).touch()
    assert _expand_sources([str(tmp_path)]) == [
        str(tmp_path / "ch10.cbz"), str(tmp_path / "ch2.zip"),
    ]


def test_folder_of_pages_is_a_chapter(tmp_path):
    (tmp_path / "001.jpg").touch()
    (tmp_path / "extra.cbz").touch()
    assert _expand_sources([str(tmp_path)]) == [str(tmp_path)]


def test_archive_passes_through(tmp_path):
    archive = tmp_path / "ch1.cbz"
    archive.touch()
    assert _expand_sources([str(archive)]) == [str(archive)]
