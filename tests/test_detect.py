"""Tests for detection helpers: box dedup and manga reading order."""

from manga_translate.detect import dedup_boxes, merge_regions, reading_order


def test_dedup_drops_contained_box():
    big = (0, 0, 100, 100)
    small = (10, 10, 30, 30)          # fully inside `big`
    assert dedup_boxes([big, small]) == [0]


def test_dedup_keeps_disjoint_boxes():
    a = (0, 0, 40, 40)
    b = (60, 60, 100, 100)
    assert dedup_boxes([a, b]) == [0, 1]


def test_dedup_keeps_partial_overlap():
    a = (0, 0, 100, 100)
    b = (90, 90, 200, 200)           # only a small corner overlaps
    assert dedup_boxes([a, b]) == [0, 1]


def test_reading_order_right_to_left():
    left = (0, 0, 20, 20)
    right = (80, 0, 100, 20)         # manga: same row -> right comes first
    assert reading_order([left, right]) == [1, 0]


def test_reading_order_left_to_right():
    left = (0, 0, 20, 20)
    right = (80, 0, 100, 20)         # manhwa (rtl=False) -> left comes first
    assert reading_order([left, right], rtl=False) == [0, 1]


def test_reading_order_top_to_bottom():
    top = (0, 0, 20, 20)
    bottom = (0, 200, 20, 220)
    assert reading_order([top, bottom]) == [0, 1]


def test_reading_order_empty():
    assert reading_order([]) == []


def test_merge_uses_the_bubble_around_its_text():
    dets = [
        {"bbox": (0, 0, 100, 150), "cls": "bubble"},
        {"bbox": (20, 20, 80, 130), "cls": "text_bubble"},
    ]
    assert merge_regions(dets) == [{"bbox": (0, 0, 100, 150), "cls": "text_bubble"}]


def test_merge_drops_empty_bubbles_and_keeps_free_text():
    dets = [
        {"bbox": (0, 0, 100, 100), "cls": "bubble"},           # no text inside
        {"bbox": (200, 0, 260, 40), "cls": "text_free"},
    ]
    assert merge_regions(dets) == [{"bbox": (200, 0, 260, 40), "cls": "text_free"}]


def test_merge_keeps_text_outside_any_bubble():
    dets = [
        {"bbox": (0, 0, 100, 100), "cls": "bubble"},
        {"bbox": (300, 300, 360, 400), "cls": "text_bubble"},  # bubble missed
    ]
    assert merge_regions(dets) == [{"bbox": (300, 300, 360, 400), "cls": "text_bubble"}]


def test_merge_emits_a_bubble_once_for_two_text_blocks():
    dets = [
        {"bbox": (0, 0, 200, 100), "cls": "bubble"},
        {"bbox": (10, 10, 90, 90), "cls": "text_bubble"},
        {"bbox": (110, 10, 190, 90), "cls": "text_bubble"},
    ]
    assert merge_regions(dets) == [{"bbox": (0, 0, 200, 100), "cls": "text_bubble"}]
