"""Command-line interface: ``manga-translate <chapter> ... [options]``."""

import argparse
import os
import sys

from dotenv import load_dotenv

from . import __version__
from .config import load_config
from .pipeline import ARCHIVE_EXT, FORMATS, IMG_EXT, Pipeline

# convenience: accept short language codes as well as full names
LANG_CODES = {
    "ru": "Russian", "en": "English", "ja": "Japanese",
    "de": "German", "fr": "French", "es": "Spanish",
    "zh": "Chinese", "uk": "Ukrainian",
}

# source language of the raws -> canonical code understood by the pipeline
SOURCE_LANG_ALIASES = {
    "ja": "ja", "jp": "ja", "japanese": "ja",
    "ko": "ko", "kr": "ko", "korean": "ko",
}


def _expand_sources(sources):
    """Expand a folder of chapter archives into one source per archive.
    A folder that holds page images is a chapter itself."""
    out = []
    for src in sources:
        if os.path.isdir(src) and not any(
            f.lower().endswith(IMG_EXT) for f in os.listdir(src)
        ):
            archives = sorted(
                os.path.join(src, f) for f in os.listdir(src)
                if f.lower().endswith(ARCHIVE_EXT)
            )
            out.extend(archives or [src])
        else:
            out.append(src)
    return out


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    load_dotenv(".env")

    parser = argparse.ArgumentParser(
        prog="manga-translate",
        description="Translate manga and manhwa chapters (Japanese or Korean "
                    "to any language) on your own machine.",
    )
    parser.add_argument("sources", nargs="+",
                        help="chapter .cbz/.zip file(s), folder(s) of pages, "
                             "or a folder of chapter archives")
    parser.add_argument("-l", "--lang", default=None,
                        help="target language, name or code (default: English)")
    parser.add_argument("-s", "--source-lang", default=None,
                        help="language of the raws: ja (manga, default) "
                             "| ko (manhwa)")
    parser.add_argument("-o", "--out", default=None,
                        help="output folder (default: ./out)")
    parser.add_argument("-f", "--format", choices=FORMATS, default="cbz",
                        help="cbz: one archive per chapter (default); "
                             "png: numbered page images")
    parser.add_argument("-g", "--glossary", default=None,
                        help="glossary file with fixed name/term translations")
    parser.add_argument("-m", "--model", default=None,
                        help="chat model id (default: $OPENAI_MODEL)")
    parser.add_argument("-c", "--config", default=None,
                        help="YAML file that overrides built-in settings")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.glossary:
        cfg.translate.glossary = args.glossary
    lang = args.lang or cfg.translate.default_lang
    lang = LANG_CODES.get(lang.lower(), lang)

    source_lang = (args.source_lang or cfg.source.lang).lower()
    source_lang = SOURCE_LANG_ALIASES.get(source_lang, source_lang)
    if source_lang not in ("ja", "ko"):
        parser.error(f"unsupported source language '{source_lang}' (use ja or ko)")

    out_root = args.out or cfg.paths.output

    sources = _expand_sources(args.sources)
    print(f"manga-translate {__version__} | {len(sources)} chapter(s) "
          f"| {source_lang} -> {lang}")

    pipeline = Pipeline(cfg, model=args.model)
    failed = []
    for src in sources:
        try:
            pipeline.process(src, lang, out_root, source_lang, args.format)
        except Exception as exc:
            print(f"ERROR: {src}: {exc}", file=sys.stderr)
            failed.append(src)

    if failed:
        sys.exit(f"\n{len(failed)} chapter(s) failed.")
    print(f"\nAll done. Output in {os.path.abspath(out_root)}")


if __name__ == "__main__":
    main()
