"""OCR of detected text regions, per source language.

manga-ocr (kha-white/manga-ocr-base) is purpose-built for Japanese manga and
handles vertical text. Korean manhwa is read with EasyOCR, which supports
Hangul. Each engine loads its model lazily, so only the one actually used is
downloaded and held in memory.
"""

import re

# Script ranges used to tell real source text from OCR noise.
_JP = re.compile(r"[぀-ヿ一-鿿]")           # kana + CJK ideographs
_KO = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")       # Hangul syllables + jamo
_LATIN_DIGIT = re.compile(r"[A-Za-z0-9]")

# Script expected for each supported source language.
_SCRIPT = {"ja": _JP, "ko": _KO}


def is_junk(text, source_lang="ja"):
    """True for OCR noise: contains Latin letters/digits but none of the
    source language's own script."""
    script = _SCRIPT.get(source_lang, _JP)
    return bool(_LATIN_DIGIT.search(text) and not script.search(text))


class _MangaOcr:
    """Lazy manga-ocr wrapper — Japanese."""

    def __init__(self):
        self._mocr = None

    def read(self, crop):
        if self._mocr is None:
            from manga_ocr import MangaOcr
            self._mocr = MangaOcr()
        return self._mocr(crop).strip()


class _EasyOcr:
    """Lazy EasyOCR wrapper — Korean (Hangul, with Latin as a companion
    script). EasyOCR detects and recognises in one call; for a bubble crop
    `paragraph=True` groups the lines back into a single string."""

    def __init__(self):
        self._reader = None

    def read(self, crop):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["ko", "en"])
        import numpy as np
        lines = self._reader.readtext(
            np.asarray(crop), detail=0, paragraph=True
        )
        return " ".join(lines).strip()


_ENGINES = {"ja": _MangaOcr, "ko": _EasyOcr}

#: source languages this build can OCR
SUPPORTED = tuple(_ENGINES)


class OCR:
    """Source-language-aware OCR. Pick the engine once, then `read()` crops."""

    def __init__(self, source_lang="ja"):
        if source_lang not in _ENGINES:
            raise ValueError(
                f"unsupported source language '{source_lang}' "
                f"(supported: {', '.join(SUPPORTED)})"
            )
        self.source_lang = source_lang
        self._engine = _ENGINES[source_lang]()

    def read(self, crop):
        """OCR a PIL image crop; return text, or '' for empty/junk results."""
        text = self._engine.read(crop)
        return "" if not text or is_junk(text, self.source_lang) else text
