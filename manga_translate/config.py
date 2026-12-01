"""Configuration: built-in defaults, optionally overridden by a YAML file."""

import copy
import os
from types import SimpleNamespace

import yaml

# Directory of the installed package; bundled fonts live in PKG_DIR/fonts.
PKG_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = {
    "source": {
        "lang": "ja",           # language of the raws: 'ja' or 'ko'
        "webtoon": "auto",      # stitch sliced webtoons: 'auto' | 'true' | 'false'
    },
    "upscale": {
        "enabled": True,
        "target_width": 1700,
        "tile": 256,
        "model": None,          # path to an ESRGAN .pth; empty = download the default
    },
    "detect": {
        "model": None,          # Hugging Face repo id or local folder; empty = default
        "confidence": 0.40,
        "dedup_overlap": 0.5,
    },
    "translate": {
        "api_base": None,       # empty = $OPENAI_BASE_URL or api.openai.com
        "model": None,          # empty = $OPENAI_MODEL
        "default_lang": "English",
        "temperature": 0.3,
        "max_tokens": 16000,
        "max_retries": 5,
        "glossary": None,
    },
    "typeset": {
        "uppercase": True,
        "max_font": 34,
        "min_font": 6,
        "bubble_fit": 0.80,
        "free_fit": 0.92,
        "fonts": {
            "latin": ["fonts/Bangers-Regular.ttf"],
            "cyrillic": ["fonts/Neucha-Regular.ttf"],
        },
    },
    "paths": {"output": "out"},
}


def _deep_merge(base, override):
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _namespace(obj):
    """Recursively turn dicts into attribute-accessible namespaces."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in obj.items()})
    return obj


def resolve(path):
    """Resolve a config path: absolute, relative to the working directory,
    or relative to the package (bundled fonts)."""
    path = os.path.expanduser(path)
    if os.path.isabs(path) or os.path.exists(path):
        return path
    bundled = os.path.join(PKG_DIR, path)
    return bundled if os.path.exists(bundled) else path


def load_config(path=None):
    """Built-in defaults, merged with the YAML file at `path` if given."""
    user = {}
    if path:
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
    return _namespace(_deep_merge(DEFAULTS, user))
