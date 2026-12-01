"""Tests for typesetting helpers: char normalization, wrapping, erasure."""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_translate.typeset import CHAR_FIX, clean_bubble, wrap


def _draw():
    return ImageDraw.Draw(Image.new("RGB", (10, 10)))


def test_char_fix_normalizes_nbhyphen():
    # U+2011 non-breaking hyphen -> plain hyphen
    assert "по‑кошачьи".translate(CHAR_FIX) == "по-кошачьи"


def test_char_fix_drops_soft_hyphen():
    assert "abc­def".translate(CHAR_FIX) == "abcdef"


def test_wrap_short_text_single_line():
    lines = wrap(_draw(), "hi there", ImageFont.load_default(), 10_000)
    assert lines == ["hi there"]


def test_wrap_breaks_long_word_with_hyphen():
    font = ImageFont.load_default()
    lines = wrap(_draw(), "supercalifragilistic", font, 30)
    assert len(lines) > 1
    assert any(ln.endswith("-") for ln in lines)
    # the word is preserved when the hyphens are removed
    assert "".join(lines).replace("-", "") == "supercalifragilistic"


def test_wrap_wraps_multiple_words():
    font = ImageFont.load_default()
    lines = wrap(_draw(), "alpha beta gamma delta", font, 40)
    assert len(lines) > 1


def test_clean_bubble_confines_to_bubble():
    """A detection box that overhangs a light background must whiten only the
    enclosed bubble, never a rectangle of the surrounding page."""
    # light-grey page -- value 230 still counts as 'white' in the >200 mask
    page = np.full((400, 400, 3), 230, np.uint8)
    cv2.circle(page, (200, 200), 80, (0, 0, 0), 4)          # bubble outline
    cv2.circle(page, (200, 200), 78, (255, 255, 255), -1)   # white interior
    cv2.putText(page, "X", (175, 220), cv2.FONT_HERSHEY_SIMPLEX,
                3, (0, 0, 0), 6)                            # text inside
    before = page.copy()

    # deliberately oversized box: the whole image
    _, ibox = clean_bubble(page, (0, 0, 400, 400))

    # background corner is untouched -- no white rectangle bled out
    assert tuple(int(v) for v in page[12, 12]) == tuple(int(v) for v in before[12, 12])
    # text inside the bubble is erased to white
    assert tuple(int(v) for v in page[200, 200]) == (255, 255, 255)
    # the reported interior box is the bubble, not the whole 400x400 box
    assert ibox[2] - ibox[0] < 220 and ibox[3] - ibox[1] < 220


def test_clean_bubble_picks_bubble_at_box_edge_over_speck():
    """When the bubble itself runs to the box edge, a stray white speck must
    not be picked as the interior (regression: text was rendered into a
    5px speck and vanished)."""
    page = np.full((300, 300, 3), 40, np.uint8)            # dark page
    # bubble flush against the top edge of the box
    cv2.rectangle(page, (40, 0), (260, 200), (0, 0, 0), 4)
    cv2.rectangle(page, (44, 0), (256, 196), (255, 255, 255), -1)
    cv2.putText(page, "Y", (130, 130), cv2.FONT_HERSHEY_SIMPLEX,
                3, (0, 0, 0), 6)
    cv2.circle(page, (288, 288), 4, (255, 255, 255), -1)   # stray speck

    _, ibox = clean_bubble(page, (0, 0, 300, 300))

    # interior box is the bubble (large), not the ~8px speck
    assert ibox[2] - ibox[0] > 150 and ibox[3] - ibox[1] > 120
    # the bubble interior is whitened (text erased)
    assert tuple(int(v) for v in page[130, 130]) == (255, 255, 255)
