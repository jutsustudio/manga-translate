"""Speech-bubble / text-region detection (RT-DETR) + reading-order logic.

Detection is decoupled from OCR: this module only finds boxes and orders them
for reading; ocr.py reads the source text inside each box.
"""

import statistics

from .config import resolve

# Default weights: RT-DETR-v2 comic text and bubble detector (Apache-2.0),
# fetched from Hugging Face on first use and cached there.
_HF_REPO = "ogkalu/comic-text-and-bubble-detector"


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, ix) * max(0.0, iy)


def dedup_boxes(boxes, thresh=0.5):
    """Indices to keep, dropping boxes mostly contained in a larger one
    (duplicate detections of the same bubble)."""
    kept = []
    for i in sorted(range(len(boxes)), key=lambda i: -_area(boxes[i])):
        if any(
            _inter(boxes[i], boxes[j])
            / max(1.0, min(_area(boxes[i]), _area(boxes[j]))) > thresh
            for j in kept
        ):
            continue
        kept.append(i)
    return sorted(kept)


def reading_order(boxes, rtl=True):
    """Indices of boxes in reading order: top-to-bottom rows, then within a
    row right-to-left for Japanese manga (`rtl`) or left-to-right for Korean
    manhwa (`rtl=False`)."""
    if not boxes:
        return []
    row_h = statistics.median(b[3] - b[1] for b in boxes) or 1
    cy = lambda b: (b[1] + b[3]) / 2
    cx = lambda b: (b[0] + b[2]) / 2
    idx = sorted(range(len(boxes)), key=lambda i: cy(boxes[i]))
    rows, cur = [], []
    for i in idx:
        if not cur or cy(boxes[i]) - cy(boxes[cur[0]]) <= row_h * 0.7:
            cur.append(i)
        else:
            rows.append(cur)
            cur = [i]
    if cur:
        rows.append(cur)
    order = []
    for row in rows:
        order += sorted(row, key=lambda i: -cx(boxes[i]) if rtl else cx(boxes[i]))
    return order


def merge_regions(dets):
    """Turn raw detections into text regions.

    The model reports a `bubble` (the balloon), a `text_bubble` (the text
    inside a balloon) and `text_free` (text over art). Lettering needs the
    whole balloon, so each text_bubble is replaced by the bubble holding it;
    bubbles with no text are dropped. A text_bubble outside any detected
    bubble keeps its own box."""
    bubbles = [d["bbox"] for d in dets if d["cls"] == "bubble"]
    out, used = [], set()
    for d in dets:
        if d["cls"] == "text_free":
            out.append(d)
        elif d["cls"] == "text_bubble":
            t = d["bbox"]
            holders = [i for i, b in enumerate(bubbles)
                       if _inter(t, b) > 0.5 * _area(t)]
            if not holders:
                out.append(d)
                continue
            i = min(holders, key=lambda i: _area(bubbles[i]))
            if i not in used:
                used.add(i)
                out.append({"bbox": bubbles[i], "cls": "text_bubble"})
    return out


class Detector:
    """RT-DETR bubble and text detector. Returns boxes ordered for reading."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from transformers import (AutoImageProcessor,
                                      AutoModelForObjectDetection)

            from .upscale import _best_device

            src = self.cfg.detect.model
            src = resolve(src) if src else _HF_REPO
            self.device = _best_device()
            self.processor = AutoImageProcessor.from_pretrained(src)
            self._model = (AutoModelForObjectDetection.from_pretrained(src)
                           .eval().to(self.device))
        return self._model

    def detect(self, pil_img, rtl=True):
        """Return a list of dicts {bbox:(x1,y1,x2,y2), cls:str} in reading
        order, with overlapping duplicate detections removed. `rtl` selects
        right-to-left (manga) vs left-to-right (manhwa) within-row order."""
        import torch

        model = self.model
        img = pil_img.convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, threshold=self.cfg.detect.confidence,
            target_sizes=[(img.height, img.width)],
        )[0]
        names = model.config.id2label
        dets = [
            {"bbox": tuple(map(float, b)), "cls": names[int(c)]}
            for b, c in zip(result["boxes"].tolist(), result["labels"].tolist())
        ]
        dets = merge_regions(dets)
        boxes = [d["bbox"] for d in dets]

        keep = dedup_boxes(boxes, self.cfg.detect.dedup_overlap)
        dets = [dets[i] for i in keep]
        boxes = [boxes[i] for i in keep]

        out = []
        for j in reading_order(boxes, rtl):
            x1, y1, x2, y2 = (int(v) for v in boxes[j])
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue
            out.append({"bbox": (x1, y1, x2, y2), "cls": dets[j]["cls"]})
        return out
