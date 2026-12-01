"""Translation through any OpenAI-compatible chat completions API.

Every dialogue line is sent with an explicit ID ("ID|text"); the model must
echo the ID, so a dropped/merged line only affects its own box instead of
shifting everything after it. Missing IDs are re-requested.

Lines are sent in small batches (`_BATCH`): a single whole-chapter request can
overflow a reasoning model's token budget — its chain-of-thought consumes the
allowance and the answer comes back empty.
"""

import os
import re
import time

import requests

from .config import resolve

_DEFAULT_API_BASE = "https://api.openai.com/v1"
_NUMBERED = re.compile(r"\s*(\d+)\s*\|(.+)$")

# Dialogue lines per translation request. Kept small so a reasoning model's
# chain-of-thought stays within `translate.max_tokens`.
_BATCH = 25

# Per-request timeout (s). Reasoning models are slow; a tight timeout turns a
# normal slow response into a hard failure.
_TIMEOUT = 300


def system_prompt(lang, glossary="", source="Japanese", notes=""):
    prompt = f"""You are a professional comics translator. Translate a comic \
transcript from {source} into natural, fluent {lang}.

Input format: each dialogue line is "ID|{source}".

Output rules:
- For every "ID|..." line, output exactly one line "ID|{lang} translation" \
with the SAME ID. Never include the original {source} text in your output.
- Output every ID from the input — never skip, merge or add lines.
- Localize naturally (idioms, tone, emotion); render honorifics and forms of \
address naturally and never as a literal word.
- Some lines contain OCR noise (stray Latin letters/digits) — ignore those \
fragments, translate only the meaningful {source} text.
- Output only the transcript, no notes."""
    if glossary:
        prompt += (
            "\n\nGlossary -- use these EXACT translations for the listed "
            "names and terms every time:\n" + glossary
        )
    if notes:
        prompt += (
            "\n\nTranslation notes (follow this guidance):\n" + notes
        )
    return prompt


def _parse_numbered(resp):
    out = {}
    for raw in resp.splitlines():
        m = _NUMBERED.match(raw)
        if m:
            # the model sometimes echoes "ID|source|translation" -- the real
            # translation is the last '|'-separated segment
            text = m.group(2).split("|")[-1].strip()
            if text:
                out[int(m.group(1))] = text
    return out


def load_glossary(path):
    """Glossary file -> prompt text, without blank lines and # comments."""
    if not path:
        return ""
    with open(resolve(path), encoding="utf-8") as fh:
        return "\n".join(
            ln for ln in fh.read().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        )


class Translator:
    """Source -> target-language translator over a chat completions API.

    Settings come from the config first, then the environment:
    OPENAI_BASE_URL, OPENAI_MODEL and OPENAI_API_KEY (optional for local
    servers such as Ollama or LM Studio)."""

    def __init__(self, cfg, model=None):
        self.cfg = cfg
        self.model = (model or cfg.translate.model
                      or os.environ.get("OPENAI_MODEL"))
        self.api_base = (cfg.translate.api_base
                         or os.environ.get("OPENAI_BASE_URL")
                         or _DEFAULT_API_BASE).rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY")

    def _call(self, system, user):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "temperature": self.cfg.translate.temperature,
            "max_tokens": self.cfg.translate.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        retries = self.cfg.translate.max_retries
        for attempt in range(retries):
            try:
                resp = requests.post(
                    f"{self.api_base}/chat/completions",
                    headers=headers, json=body, timeout=_TIMEOUT,
                )
            except requests.exceptions.RequestException as exc:
                # network blip / slow response -> back off and retry rather
                # than failing the whole chapter on one bad request.
                wait = 10 * (attempt + 1)
                print(f"  network error ({exc.__class__.__name__}), "
                      f"retry in {wait}s ({attempt + 1}/{retries})")
                time.sleep(wait)
                continue
            # 429 (rate limit) and 5xx (transient gateway/server errors) are
            # retryable; a one-off 502 must not fail the whole chapter.
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = 10 * (attempt + 1)
                if resp.status_code == 429:
                    try:
                        wait = int(float(resp.headers["Retry-After"])) + 1
                    except (KeyError, ValueError):
                        wait = 20
                print(f"  API {resp.status_code}, retry in {wait}s "
                      f"({attempt + 1}/{retries})")
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                raise RuntimeError(
                    f"API {resp.status_code}: {resp.text[:300]}"
                )
            # `content` is None when a reasoning model spends its whole budget
            # on chain-of-thought; treat that as an empty reply.
            return resp.json()["choices"][0]["message"].get("content") or ""
        raise RuntimeError(f"Gave up after {retries} attempts (network / rate limit).")

    def translate(self, pages_src, lang, source="Japanese",
                  glossary=None, notes=""):
        """Translate `pages_src` (list of per-page lists of source-language
        strings) from `source` into `lang`.

        Lines are translated in batches of `_BATCH` (see the module docstring).
        Returns the same nested shape with translated strings; lines the model
        failed to return are left as empty strings.

        `glossary` is the name/term list for the prompt: ``None`` (default)
        loads the file set in `translate.glossary`; a string is used as is.
        `notes` is free-form style guidance appended to the system prompt.
        """
        if not self.model:
            raise RuntimeError(
                "No model set: pass --model, set OPENAI_MODEL or "
                "translate.model in the config."
            )

        flat = [line for page in pages_src for line in page]
        if not flat:
            return [list(p) for p in pages_src]

        if glossary is None:
            glossary = load_glossary(self.cfg.translate.glossary)
        system = system_prompt(lang, glossary, source, notes)
        out = {}

        def run(ids):
            """Translate `ids` (indices into `flat`), in `_BATCH`-sized calls."""
            for start in range(0, len(ids), _BATCH):
                batch = ids[start:start + _BATCH]
                payload = "\n".join(f"{i}|{flat[i]}" for i in batch)
                out.update(_parse_numbered(self._call(system, payload)))

        n_batches = (len(flat) + _BATCH - 1) // _BATCH
        print(f"Translating {len(flat)} lines -> {lang} "
              f"({n_batches} batch(es))...")
        run(list(range(len(flat))))

        missing = [i for i in range(len(flat)) if i not in out]
        if missing:
            print(f"  re-requesting {len(missing)} missing line(s)")
            run(missing)

        still = [i for i in range(len(flat)) if i not in out]
        if still:
            print(f"  WARNING: {len(still)} line(s) untranslated: {still}")

        result, idc = [], 0
        for page in pages_src:
            row = []
            for _ in page:
                row.append(out.get(idc, ""))
                idc += 1
            result.append(row)
        return result
