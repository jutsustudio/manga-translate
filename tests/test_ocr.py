"""Tests for OCR-noise detection."""

from manga_translate.ocr import is_junk


def test_junk_digits_no_japanese():
    assert is_junk("2.1") is True


def test_junk_latin_no_japanese():
    assert is_junk("Hello") is True


def test_japanese_is_not_junk():
    assert is_junk("あれ？") is False


def test_japanese_with_digits_is_not_junk():
    assert is_junk("あと3人") is False


def test_punctuation_only_is_not_junk():
    assert is_junk("！？") is False


# --- Korean source language --------------------------------------------------

def test_korean_latin_no_hangul_is_junk():
    assert is_junk("Hello", "ko") is True


def test_korean_text_is_not_junk():
    assert is_junk("안녕하세요", "ko") is False


def test_hangul_with_digits_is_not_junk():
    assert is_junk("3명 남았다", "ko") is False


def test_japanese_text_is_junk_for_korean_source():
    # kanji is not Hangul: with a Latin fragment it reads as noise for `ko`
    assert is_junk("日本語ABC", "ko") is True
