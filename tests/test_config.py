"""Tests for configuration loading and merging."""

import os

from manga_translate.config import PKG_DIR, _deep_merge, load_config, resolve


def test_defaults_loaded():
    cfg = load_config()
    assert cfg.detect.confidence == 0.40
    assert cfg.translate.default_lang
    assert cfg.typeset.min_font < cfg.typeset.max_font


def test_deep_merge_overrides_leaf_keeps_siblings():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    merged = _deep_merge(base, {"a": {"x": 99}})
    assert merged == {"a": {"x": 99, "y": 2}, "b": 3}


def test_deep_merge_does_not_mutate_base():
    base = {"a": {"x": 1}}
    _deep_merge(base, {"a": {"x": 2}})
    assert base == {"a": {"x": 1}}


def test_default_fonts_ship_with_the_package():
    fonts = load_config().typeset.fonts
    for path in fonts.latin + fonts.cyrillic:
        found = resolve(path)
        assert os.path.isfile(found)
        assert found.startswith(PKG_DIR)


def test_resolve_prefers_existing_working_dir_path(tmp_path, monkeypatch):
    (tmp_path / "fonts").mkdir()
    (tmp_path / "fonts" / "Bangers-Regular.ttf").touch()
    monkeypatch.chdir(tmp_path)
    assert resolve("fonts/Bangers-Regular.ttf") == "fonts/Bangers-Regular.ttf"
