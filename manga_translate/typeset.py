"""Typesetting: erase the original text and render the translation.

Speech bubbles are cleaned by whitening only their real (hole-filled)
interior, so the fill follows the bubble shape. Free text / SFX over art is
removed with content-aware inpainting. Text is auto-fitted to the real
bubble interior with a comic font and a readable halo.
"""

import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import resolve

INSET = 0.06  # inpaint: untouched border fraction
SPACING = 2   # extra pixels between text lines

# Comic fonts lack some exotic dashes/spaces the LLM emits -> normalize them.
CHAR_FIX = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "−": "-",
    "­": "", " ": " ", " ": " ", " ": " ",
})

_CYRILLIC = re.compile("[Ѐ-ӿ]")


# --------------------------------------------------------------------------
# text erasure
# --------------------------------------------------------------------------
def inpaint_box(page_bgr, box):
    """Erase text strokes inside a box (content-aware). Returns
    (mean_brightness, None) -- no bubble interior for free text."""
    x1, y1, x2, y2 = box
    region = page_bgr[y1:y2, x1:x2]
    if region.size == 0:
        return 255.0, None
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    ix, iy = max(2, int(w * INSET)), max(2, int(h * INSET))
    inner = gray[iy:max(iy + 1, h - iy), ix:max(ix + 1, w - ix)]
    bright_bg = inner.mean() > 115

    full = ((gray < 95) if bright_bg else (gray > 165)).astype(np.uint8) * 255
    mask = np.zeros((h, w), np.uint8)
    mask[iy:h - iy, ix:w - ix] = full[iy:h - iy, ix:w - ix]
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)

    page_bgr[y1:y2, x1:x2] = cv2.inpaint(region, mask, 4, cv2.INPAINT_TELEA)
    return float(inner.mean()), None


def clean_bubble(page_bgr, box):
    """Whiten only the bubble's real (hole-filled) interior. Returns
    (brightness, interior_bbox) so text can be fitted to the actual bubble.

    The interior is the white connected component occupying the box centre --
    not "every bright pixel in the box" -- so a loose detection box never
    bleeds a white rectangle past the bubble onto the artwork."""
    x1, y1, x2, y2 = box
    region = page_bgr[y1:y2, x1:x2]
    if region.size == 0:
        return 255.0, None
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    white = (gray > 200).astype(np.uint8)
    if white.mean() < 0.20:                # no clean white area -> inpaint
        return inpaint_box(page_bgr, box)

    # The bubble interior is the white blob occupying the box centre. Sample a
    # central window and take the dominant white component there -- robust both
    # to the page background bleeding in at the box edge and to the box edge
    # cutting the bubble (an edge-exclusion rule used to drop the real interior
    # and pick a stray speck, erasing nothing).
    count, labels = cv2.connectedComponents(white)
    if count < 2:
        return inpaint_box(page_bgr, box)
    cy0 = int(h * 0.30)
    cx0 = int(w * 0.30)
    centre = labels[cy0:max(cy0 + 1, int(h * 0.70)),
                    cx0:max(cx0 + 1, int(w * 0.70))]
    vals, freq = np.unique(centre[centre > 0], return_counts=True)
    if len(vals):
        lbl = int(vals[freq.argmax()])
    else:                                       # centre is dense text / art
        areas = np.bincount(labels.ravel())
        areas[0] = 0
        lbl = int(areas.argmax())
    bubble = (labels == lbl).astype(np.uint8)
    if int(bubble.sum()) < 0.04 * h * w:        # implausibly small -> inpaint
        return inpaint_box(page_bgr, box)

    # fill the dark text strokes enclosed by the bubble blob
    ff = cv2.copyMakeBorder(bubble, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    interior = bubble | (1 - ff[1:-1, 1:-1])
    interior = cv2.erode(interior, np.ones((3, 3), np.uint8), iterations=1)
    region[interior > 0] = (255, 255, 255)

    ys, xs = np.where(interior > 0)
    if len(xs):
        ibox = (x1 + int(xs.min()), y1 + int(ys.min()),
                x1 + int(xs.max()), y1 + int(ys.max()))
    else:
        ibox = box
    return 255.0, ibox


# --------------------------------------------------------------------------
# text layout
# --------------------------------------------------------------------------
def wrap(draw, text, font, max_w):
    """Word-wrap, hyphenating only words too wide for the box."""
    def fits(s):
        return draw.textlength(s, font=font) <= max_w

    def hyphenate(word):
        pieces, cur = [], ""
        for ch in word:
            if cur and not fits(cur + ch + "-"):
                pieces.append(cur + "-")
                cur = ch
            else:
                cur += ch
        if cur:
            pieces.append(cur)
        if len(pieces) >= 2 and len(pieces[-1]) == 1:  # avoid 1-char orphan
            prev = pieces[-2].rstrip("-")
            if len(prev) > 2:
                pieces[-1] = prev[-1] + pieces[-1]
                pieces[-2] = prev[:-1] + "-"
        return pieces

    lines, cur = [], ""
    for word in text.split():
        if not fits(word):
            if cur:
                lines.append(cur)
                cur = ""
            pieces = hyphenate(word)
            lines.extend(pieces[:-1])
            cur = pieces[-1]
            continue
        test = (cur + " " + word).strip()
        if not cur or fits(test):
            cur = test
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _stroke(size):
    """Halo stroke width for a given font size."""
    return max(2, size // 13)


def block_box(draw, lines, font, stroke):
    """True pixel (width, height) of the rendered multi-line block, including
    the halo stroke -- this is exactly what gets drawn."""
    box = draw.multiline_textbbox(
        (0, 0), "\n".join(lines), font=font,
        stroke_width=stroke, align="center", spacing=SPACING,
    )
    return box[2] - box[0], box[3] - box[1]


def fit_text(draw, text, max_w, max_h, font_path, max_font, min_font):
    """Pick the largest font size at which the text -- wrapped, with its halo
    stroke -- fits entirely inside ``max_w`` x ``max_h``.

    Prefers a size where whole words fit on a line; mid-word hyphenation is a
    last resort, used only at the smallest size for a genuinely over-long word.
    Returns ``(font, lines, stroke)``.
    """
    words = text.split()
    for size in range(max_font, min_font - 1, -1):
        font = ImageFont.truetype(font_path, size)
        stroke = _stroke(size)
        budget = max_w - 2 * stroke
        if budget <= 0:
            continue
        longest = max((draw.textlength(w, font=font) for w in words),
                      default=0.0)
        # require whole words to fit -- except at the very smallest size
        if longest > budget and size > min_font:
            continue
        lines = wrap(draw, text, font, budget)
        bw, bh = block_box(draw, lines, font, stroke)
        if bw <= max_w and bh <= max_h:
            return font, lines, stroke

    # nothing fits cleanly -- smallest size, hyphenating as needed
    font = ImageFont.truetype(font_path, min_font)
    stroke = _stroke(min_font)
    lines = wrap(draw, text, font, max(1, max_w - 2 * stroke))
    return font, lines, stroke


# --------------------------------------------------------------------------
# typesetter
# --------------------------------------------------------------------------
class Typesetter:
    """Renders translated regions onto manga pages."""

    def __init__(self, cfg):
        self.cfg = cfg.typeset

    def _font(self, cyrillic):
        fonts = self.cfg.fonts.cyrillic if cyrillic else self.cfg.fonts.latin
        for p in fonts:
            rp = resolve(p)
            if os.path.isfile(rp):
                return rp
        kind = "cyrillic" if cyrillic else "latin"
        raise RuntimeError(
            f"No font found in typeset.fonts.{kind}: {', '.join(fonts)}"
        )

    def render(self, page_pil, regions):
        """Return a new page image with `regions` typeset.

        regions: list of {bbox:(x1,y1,x2,y2), cls:str, text:str}.
        Regions with empty text are left untouched (no empty bubbles).
        """
        items = [r for r in regions if r.get("text", "").strip()]
        cyrillic = any(_CYRILLIC.search(r["text"]) for r in items)
        font_path = self._font(cyrillic)

        page_bgr = cv2.cvtColor(np.asarray(page_pil.convert("RGB")),
                                cv2.COLOR_RGB2BGR)

        # 1) erase original text only from regions we will refill
        erased = []
        for r in items:
            box = tuple(int(v) for v in r["bbox"])
            fn = clean_bubble if r["cls"] == "text_bubble" else inpaint_box
            erased.append(fn(page_bgr, box))

        # 2) render the translation
        img = Image.fromarray(cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for r, (brightness, ibox) in zip(items, erased):
            text = r["text"].translate(CHAR_FIX)
            if self.cfg.uppercase:
                text = text.upper()

            if ibox is not None:
                ax1, ay1, ax2, ay2 = ibox
                factor = self.cfg.bubble_fit
            else:
                ax1, ay1, ax2, ay2 = (int(v) for v in r["bbox"])
                factor = self.cfg.free_fit
            aw, ah = ax2 - ax1, ay2 - ay1

            # fit_text guarantees the rendered block (stroke included) is
            # within aw*factor x ah*factor; centred in the aw x ah interior
            # that leaves a clear margin, so text never leaves the bubble.
            font, lines, stroke = fit_text(
                draw, text, aw * factor, ah * factor, font_path,
                self.cfg.max_font, self.cfg.min_font,
            )
            fill = "black" if brightness > 115 else "white"
            stroke_fill = "white" if fill == "black" else "black"

            mx, my = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
            block = "\n".join(lines)
            box = draw.multiline_textbbox(
                (0, 0), block, font=font, stroke_width=stroke,
                align="center", spacing=SPACING,
            )
            draw.multiline_text(
                (mx - (box[0] + box[2]) / 2.0, my - (box[1] + box[3]) / 2.0),
                block, font=font, fill=fill,
                stroke_width=stroke, stroke_fill=stroke_fill,
                align="center", spacing=SPACING,
            )
        return img
