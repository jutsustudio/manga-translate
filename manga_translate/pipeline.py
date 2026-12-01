"""End-to-end orchestration: a chapter (CBZ, zip or folder) -> translated pages.

Page-based manga is processed page by page. Webtoons arrive pre-sliced into
many same-width strips, and a speech bubble often straddles a slice cut --
detected on neither slice, so its text is never translated. Webtoon chapters
are therefore stitched into one tall strip, detected/translated/typeset whole,
then re-sliced at the original boundaries for output.
"""

import io
import os
import re
import tempfile
import zipfile

from PIL import Image

from .detect import Detector, dedup_boxes, reading_order
from .ocr import OCR
from .translate import Translator
from .typeset import Typesetter
from .upscale import Upscaler

# a stitched webtoon strip is far larger than PIL's decompression-bomb guard
Image.MAX_IMAGE_PIXELS = None

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
ARCHIVE_EXT = (".cbz", ".zip")
FORMATS = ("cbz", "png")  # output: one CBZ per chapter, or numbered PNGs

# Per-source-language pipeline settings.
_SOURCE_NAME = {"ja": "Japanese", "ko": "Korean"}  # name used in the LLM prompt
_RTL = {"ja": True, "ko": False}                   # within-row reading order

# Webtoon auto-detection: a chapter of >= this many identical-width slices.
_WEBTOON_MIN_SLICES = 6
# Windowed detection over a stitched strip (the detector cannot take a 100k-px image).
_WIN_H = 2200      # detection window height, px on the upscaled strip
_WIN_STEP = 1600   # advance per window -> 600 px overlap catches seam-cut boxes


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", s)]


def _list_images(folder):
    return sorted(
        (f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)),
        key=_natural_key,
    )


def _write(path, lines):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def save_pages(images, out_dir, name, fmt="cbz"):
    """Write rendered pages as 001.png, 002.png, ... into `out_dir`, or into
    `out_dir/<name>.cbz`. `images` may be a generator, so a long chapter is
    never held in memory twice. Returns the path written."""
    if fmt == "png":
        for i, img in enumerate(images, 1):
            img.save(os.path.join(out_dir, f"{i:03d}.png"))
        return out_dir
    path = os.path.join(out_dir, f"{name}.cbz")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for i, img in enumerate(images, 1):
            buf = io.BytesIO()
            img.save(buf, "PNG")
            zf.writestr(f"{i:03d}.png", buf.getvalue())
    return path


def write_texts(out_dir, page_files, groups):
    """transcript.txt (source text) and translation.txt, one block per page;
    `groups` holds each page's regions."""
    transcript, translation = [], []
    for i, (fname, regs) in enumerate(zip(page_files, groups), 1):
        header = f"=== PAGE {i} ({fname}) ==="
        transcript.append(header)
        translation.append(header)
        for r in regs:
            transcript.append(f"<{r['cls']}>: {r['src']}")
            translation.append(f"<{r['cls']}>: {r.get('text', '')}")
        transcript.append("")
        translation.append("")
    _write(os.path.join(out_dir, "transcript.txt"), transcript)
    _write(os.path.join(out_dir, "translation.txt"), translation)


class Pipeline:
    """Reusable pipeline; models load lazily and are shared across chapters."""

    def __init__(self, cfg, model=None):
        self.cfg = cfg
        self.upscaler = Upscaler(cfg)
        self.detector = Detector(cfg)
        self.translator = Translator(cfg, model)
        self.typesetter = Typesetter(cfg)
        self._ocr = {}  # source_lang -> OCR engine, built on first use

    def _ocr_for(self, source_lang):
        """OCR engine for `source_lang`, created and cached on first use so a
        long-lived pipeline can serve mixed-language chapters."""
        if source_lang not in self._ocr:
            self._ocr[source_lang] = OCR(source_lang)
        return self._ocr[source_lang]

    def process(self, source, lang, out_root, source_lang="ja", fmt="cbz"):
        """Translate one chapter. `source` is a .cbz/.zip or a folder of
        images; `source_lang` ('ja' manga | 'ko' manhwa) selects the OCR
        engine and reading order; `fmt` is 'cbz' or 'png'. Writes to
        <out_root>/<chapter-name>/ and returns that path."""
        if source_lang not in _SOURCE_NAME:
            raise ValueError(
                f"unsupported source language '{source_lang}' "
                f"(supported: {', '.join(_SOURCE_NAME)})"
            )
        if fmt not in FORMATS:
            raise ValueError(f"unsupported format '{fmt}' (use cbz or png)")
        name = os.path.basename(os.path.normpath(source))
        if os.path.isfile(source):
            name = os.path.splitext(name)[0]
        out_dir = os.path.join(out_root, name)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== {name} ({source_lang}) ===")
        src_name = _SOURCE_NAME[source_lang]

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = self._resolve_source(source, tmp)
            page_files = _list_images(src_dir)
            if not page_files:
                raise RuntimeError(f"No images found in {source}")
            webtoon = self._webtoon_mode(src_dir, page_files)
            print(f"Pages: {len(page_files)}"
                  f"{' (webtoon strip)' if webtoon else ''}")
            if webtoon:
                strip, regions, bounds = self._build_strip(
                    src_dir, page_files, source_lang
                )
            else:
                pages, hr_images = self._build_pages(
                    src_dir, page_files, source_lang
                )

        if webtoon:
            translated = self.translator.translate(
                [[r["src"] for r in regions]], lang, src_name
            )[0]
            for region, text in zip(regions, translated):
                region["text"] = text
            rendered = self.typesetter.render(strip, regions)
            # re-slice at the original boundaries; group regions by the slice
            # their centre sits in
            images = (rendered.crop((0, y0, rendered.width, y1))
                      for y0, y1 in bounds)
            groups = [[r for r in regions
                       if y0 <= (r["bbox"][1] + r["bbox"][3]) / 2 < y1]
                      for y0, y1 in bounds]
        else:
            pages_src = [[r["src"] for r in regs] for regs in pages]
            translated = self.translator.translate(pages_src, lang, src_name)
            for regs, trs in zip(pages, translated):
                for region, text in zip(regs, trs):
                    region["text"] = text
            images = (self.typesetter.render(hr, regs)
                      for hr, regs in zip(hr_images, pages))
            groups = pages

        written = save_pages(images, out_dir, name, fmt)
        write_texts(out_dir, page_files, groups)
        print(f"Done -> {written}")
        return out_dir

    @staticmethod
    def _resolve_source(source, tmp):
        """Return the directory of page images (extracting a zip if needed)."""
        if not zipfile.is_zipfile(source):
            return source
        with zipfile.ZipFile(source) as zf:
            zf.extractall(tmp)
        # a zip may wrap its pages in a single sub-folder
        if not _list_images(tmp):
            subs = [os.path.join(tmp, e) for e in os.listdir(tmp)
                    if os.path.isdir(os.path.join(tmp, e))]
            if len(subs) == 1:
                return subs[0]
        return tmp

    def _webtoon_mode(self, src_dir, page_files):
        """Decide whether to treat the chapter as a stitched webtoon.

        `source.webtoon` config: 'true' / 'false' force it; 'auto' (default)
        detects a webtoon as many slices all cut to one identical width --
        page-manga scans vary in width page to page."""
        mode = str(getattr(self.cfg.source, "webtoon", "auto")).lower()
        if mode in ("true", "yes", "on", "1"):
            return True
        if mode in ("false", "no", "off", "0"):
            return False
        if len(page_files) < _WEBTOON_MIN_SLICES:
            return False
        widths = set()
        for f in page_files:
            with Image.open(os.path.join(src_dir, f)) as im:
                widths.add(im.width)
            if len(widths) > 1:
                return False
        return True

    # -- page-based manga ---------------------------------------------------
    def _build_pages(self, src_dir, page_files, source_lang):
        """Upscale + detect + OCR every page.
        Returns (pages, hr_images): per-page region lists and upscaled pages."""
        ocr = self._ocr_for(source_lang)
        rtl = _RTL[source_lang]
        pages, hr_images = [], []
        for i, fname in enumerate(page_files):
            src = Image.open(os.path.join(src_dir, fname)).convert("RGB")
            hr = self.upscaler.process(src)
            hr_images.append(hr)

            kept = []
            for r in self.detector.detect(hr, rtl):
                x1, y1, x2, y2 = r["bbox"]
                text = ocr.read(hr.crop((x1, y1, x2, y2)))
                if text:
                    r["src"] = text
                    kept.append(r)
            pages.append(kept)
            print(f"  page {i + 1}/{len(page_files)}: {len(kept)} regions")
        return pages, hr_images

    # -- webtoon strip ------------------------------------------------------
    def _build_strip(self, src_dir, page_files, source_lang):
        """Upscale every slice, stitch them into one tall strip, then detect +
        OCR over the whole strip. Returns (strip, regions, bounds): the
        stitched image, regions in strip coordinates, and the (y0, y1) range
        each original slice occupies in the strip."""
        ocr = self._ocr_for(source_lang)
        rtl = _RTL[source_lang]

        hr_slices, bounds, total_h = [], [], 0
        for i, fname in enumerate(page_files):
            src = Image.open(os.path.join(src_dir, fname)).convert("RGB")
            hr = self.upscaler.process(src)
            hr_slices.append(hr)
            bounds.append((total_h, total_h + hr.height))
            total_h += hr.height
            print(f"  upscaled slice {i + 1}/{len(page_files)}")

        width = hr_slices[0].width
        strip = Image.new("RGB", (width, total_h))
        for hr, (y0, _) in zip(hr_slices, bounds):
            strip.paste(hr, (0, y0))
        del hr_slices
        print(f"Strip: {width}x{total_h}")

        regions = []
        for b in self._detect_windowed(strip, rtl):
            x1, y1, x2, y2 = b["bbox"]
            text = ocr.read(strip.crop((x1, y1, x2, y2)))
            if text:
                b["src"] = text
                regions.append(b)
        print(f"Strip regions: {len(regions)}")
        return strip, regions, bounds

    def _detect_windowed(self, strip, rtl):
        """Run the detector down the strip in overlapping windows -- the model
        cannot take a 100k-px-tall image at once -- then dedup across the
        window seams and return boxes in reading order."""
        w, h = strip.size
        raw = []
        y = 0
        while True:
            win = strip.crop((0, y, w, min(y + _WIN_H, h)))
            for r in self.detector.detect(win, rtl):
                x1, y1, x2, y2 = r["bbox"]
                raw.append({"bbox": (x1, y1 + y, x2, y2 + y), "cls": r["cls"]})
            if y + _WIN_H >= h:
                break
            y += _WIN_STEP

        coords = [r["bbox"] for r in raw]
        kept = [raw[i] for i in dedup_boxes(coords, self.cfg.detect.dedup_overlap)]
        order = reading_order([r["bbox"] for r in kept], rtl)
        return [kept[i] for i in order]
