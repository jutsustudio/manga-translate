<p align="center">
  <a href="https://github.com/jutsustudio/mangaki">Mangaki</a> ·
  <a href="https://github.com/jutsustudio/tanaki">tanaki</a> ·
  <b>manga-translate</b> ·
  <a href="https://github.com/jutsustudio/novel-translate">novel-translate</a> ·
  <a href="https://github.com/jutsustudio/chapter-tracker">chapter-tracker</a> ·
  <a href="https://mangaki.app/blog/">Blog</a>
</p>

<p align="center">
  <img src="docs/hero.jpg" alt="manga-translate: translate manga and manhwa pages on your own machine" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-141414?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/runs%20on-CUDA%20%C2%B7%20Apple%20Silicon%20%C2%B7%20CPU-141414" alt="Runs on CUDA, Apple Silicon or CPU">
  <img src="https://img.shields.io/badge/API-any%20OpenAI--compatible-141414" alt="Any OpenAI-compatible API">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-E0402B" alt="MIT"></a>
</p>

<p align="center">
  <a href="https://mangaki.app/manga-translate/">Website</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a>
</p>

---

manga-translate is a command-line tool that translates manga and manhwa chapters you
already have. Give it a CBZ archive or a folder of pages; it finds the speech bubbles,
reads the Japanese or Korean text, translates it with a chat model of your choice and
letters the translation back into the bubbles.

The detection, OCR and lettering run on your machine. Only the recognized text goes to
the translation API you configure, and with a local model such as Ollama nothing leaves
your computer at all.

<p align="center">
  <img src="docs/before.jpg" width="45%" alt="A Japanese manga page">
  &nbsp;
  <img src="docs/after.jpg" width="45%" alt="The same page lettered in English">
</p>

## Features

**Reads the page**

- Finds speech bubbles and free-floating text with an RT-DETR detector trained on manga,
  manhwa and comics.
- Reads Japanese with manga-ocr and Korean with EasyOCR, in the right reading order:
  right to left for manga, left to right for manhwa.
- Upscales small raws with Real-ESRGAN before detection, so text in low-resolution
  scans still reads.
- Stitches sliced webtoon chapters into one strip, so a bubble cut across two images
  is translated once, then slices the result back at the original boundaries.

**Translates with the model you pick**

- Works with any OpenAI-compatible chat API: OpenAI, OpenRouter, a local Ollama or
  LM Studio, or your own server.
- Sends lines in reading order, 25 at a time, so the model sees the conversation, not
  single lines.
- A glossary keeps names, terms and each character's speech style the same across
  chapters.
- Retries missing lines and honors rate limits.

**Letters it back**

- Cleans the original text out of each bubble and sizes the translation to fit inside.
- Ships with comic fonts for Latin and Cyrillic scripts.
- Writes a CBZ per chapter, ready for any comic reader, or numbered PNG pages, plus the
  source transcript and the translation as text.

## Install

You need Python 3.10 or later. The first run downloads about 0.7 GB of models.

```bash
pipx install git+https://github.com/jutsustudio/manga-translate.git
```

`uv tool install git+https://github.com/jutsustudio/manga-translate.git` works too.

On Linux with an NVIDIA GPU, install the CUDA build of PyTorch that matches your driver
first (see [pytorch.org](https://pytorch.org/get-started/locally/)). On Apple Silicon the
default build uses the GPU through Metal (MPS). Without a GPU everything runs on the CPU, only
slower.

## Quick start

Point the tool at a translation API. It reads these variables from the environment or
from a `.env` file in the folder you run it from (see [.env.example](.env.example)):

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4.1-mini
```

Then translate a chapter:

```bash
manga-translate chapter-01.cbz
```

The result is `out/chapter-01/chapter-01.cbz`.

More examples:

```bash
manga-translate chapter-01.cbz -l ru            # into Russian
manga-translate ./series/ -l es                 # every .cbz and .zip in the folder
manga-translate ./raw-pages/ -s ko -f png       # a folder of Korean manhwa pages, PNG out
manga-translate chapter-01.cbz -g names.txt     # keep names consistent with a glossary
```

| Option | Meaning | Default |
|---|---|---|
| `sources` | `.cbz`/`.zip` files, folders of pages, or a folder of chapter archives | |
| `-l`, `--lang` | Target language, as a name or a code (`en`, `ru`, `es`, `de`, `fr`, `uk`, …) | English |
| `-s`, `--source-lang` | Language of the raws: `ja` (manga) or `ko` (manhwa) | `ja` |
| `-o`, `--out` | Output folder | `./out` |
| `-f`, `--format` | `cbz` (one archive per chapter) or `png` (numbered pages) | `cbz` |
| `-g`, `--glossary` | Glossary file with fixed translations | |
| `-m`, `--model` | Chat model id; overrides `OPENAI_MODEL` | |
| `-c`, `--config` | YAML file that overrides built-in settings | |

## Translation API

Three variables choose the API:

| Variable | Meaning |
|---|---|
| `OPENAI_BASE_URL` | Endpoint; defaults to `https://api.openai.com/v1` |
| `OPENAI_API_KEY` | Key for that endpoint; leave it out for a local server |
| `OPENAI_MODEL` | Model id; required, or pass `--model` |

```bash
# OpenRouter
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=sk-or-...
OPENAI_MODEL=deepseek/deepseek-chat

# Ollama on this machine, no key and no text leaves the computer
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=qwen2.5:14b
```

Larger models translate dialogue noticeably better. Reasoning models work too; leave
`translate.max_tokens` high enough for their thinking.

## Glossary

A glossary pins how names and terms are translated. One `source = translation` per line;
text in parentheses is a note for the model, and lines starting with `#` are ignored:

```text
コイ = Koi (girl, narrator; casual and blunt)
ハルト = Haruto (boy, Koi's older brother; polite)
ミナミ先生 = Ms. Minami (woman, homeroom teacher; formal)
ネオン区 = Neon Ward
金魚屋 = the Goldfish Shop
```

Keep one glossary per series and pass it with `-g`. See
[glossary.example.txt](glossary.example.txt).

## Configuration

Every setting has a built-in default. To change some, copy
[config.example.yaml](config.example.yaml), keep only the lines you need and pass the file
with `-c`:

```yaml
upscale:
  tile: 128               # less memory on small GPUs
detect:
  confidence: 0.30        # catch fainter bubbles
typeset:
  uppercase: false
  fonts:
    latin:
      - ~/fonts/MyComicFont.ttf
```

The bundled fonts cover Latin (with Vietnamese) and Cyrillic. For another script, such
as Greek, Thai or Chinese, list a font that has it under `typeset.fonts.latin`.

## Output

```
out/chapter-01/
  chapter-01.cbz      translated pages (or 001.png, 002.png, … with -f png)
  transcript.txt      the recognized source text, page by page
  translation.txt     the translation, page by page
```

The two text files make it easy to check the OCR or reuse the translation elsewhere.

## How it works

1. **Unpack.** Pages are read in natural order from the archive or folder. A run of
   same-width slices is treated as a webtoon and stitched into one strip.
2. **Upscale.** Pages narrower than 1700 px are upscaled with Real-ESRGAN.
3. **Detect.** An RT-DETR model finds bubbles, the text inside them and text over the
   art; the boxes are sorted into reading order.
4. **Read.** manga-ocr (Japanese) or EasyOCR (Korean) reads each box.
5. **Translate.** The chapter's lines go to the chat API in batches of 25, with the
   glossary in the prompt. Lines the model skips are requested again.
6. **Letter.** The original text is erased, the bubble interior is measured and the
   translation is wrapped and sized to fit.

The models are downloaded on first use and cached:

| Model | Used for | License |
|---|---|---|
| [Real-ESRGAN x4plus anime 6B](https://github.com/xinntao/Real-ESRGAN) | Upscaling | BSD-3-Clause |
| [comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector) | Bubble and text detection | Apache-2.0 |
| [manga-ocr](https://github.com/kha-white/manga-ocr) | Japanese OCR | Apache-2.0 |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | Korean OCR | Apache-2.0 |

Weights go to the usual caches: `~/.cache/torch`, `~/.cache/huggingface` and
`~/.EasyOCR`. To use your own weights, set `upscale.model` (a `.pth` file) or
`detect.model` (a Hugging Face repo id or a local folder) in the config.

## Build from source

```bash
git clone https://github.com/jutsustudio/manga-translate.git
cd manga-translate
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/manga-translate --help
```

## Tests

```bash
.venv/bin/pytest
```

The tests cover configuration, reading order, OCR filtering, the API client, lettering
and output. They don't load any model, so they run in seconds and need no GPU.

## Project layout

```
manga_translate/
  cli.py          command line
  config.py       built-in defaults and YAML overrides
  pipeline.py     one chapter end to end: unpack, stitch, translate, pack
  upscale.py      Real-ESRGAN upscaling
  detect.py       bubble detection and reading order
  ocr.py          manga-ocr and EasyOCR
  translate.py    OpenAI-compatible client and glossary
  typeset.py      text removal and lettering
  fonts/          Bangers and Neucha (SIL Open Font License)
tests/            unit tests
docs/             banner and demo pages
```

## Contributing

Bug reports and pull requests are welcome.

- For anything larger than a small fix, open an issue first so we can agree on the
  approach.
- Keep a pull request to one change, and run `pytest` before you send it.
- A bug in detection, OCR or lettering is easiest to fix with a page that shows it.
  Please attach only pages you have the right to share.

## Privacy

manga-translate has no account and no analytics. Pages never leave your machine; the
recognized text goes only to the API you configure. Model weights are downloaded from
GitHub and Hugging Face on first use.

manga-translate is a translation tool. It does not provide, host or download comics;
you are responsible for the content you translate and for how you share the result.

## Related

- [Mangaki](https://mangaki.app/): an iPhone and iPad reader that opens the CBZ files
  manga-translate writes ([source](https://github.com/jutsustudio/mangaki)).
- [tanaki](https://github.com/jutsustudio/tanaki): a tiny Komga-compatible server for a folder
  of CBZ files, to read translated chapters in Mangaki or any other Komga client.
- [novel-translate](https://github.com/jutsustudio/novel-translate): the same idea for web
  novels, chapter by chapter with any OpenAI-compatible chat model.
- [chapter-tracker](https://github.com/jutsustudio/chapter-tracker): your own reading list for
  manga, manhwa, manhua and novels on Cloudflare's free plan.

## License

MIT. See [LICENSE](LICENSE). The bundled fonts, Bangers and Neucha, are under the SIL
Open Font License; their license files are in `manga_translate/fonts/`. The models are
downloaded separately under their own licenses, listed in [How it works](#how-it-works).

The demo page is original art made for this README with Codex. It went through
manga-translate as shown; only the translation step used a scripted stand-in for the API.
The banner is rendered from `docs/hero.html`:

```bash
cd docs && "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
  --hide-scrollbars --force-device-scale-factor=2 --window-size=1200,800 \
  --screenshot="$PWD/hero.png" "file://$PWD/hero.html"
sips -s format jpeg -s formatOptions 86 hero.png --out hero.jpg && rm hero.png
```
