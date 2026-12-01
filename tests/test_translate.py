"""Tests for the ID-anchored translation parsing."""

import pytest

from manga_translate.config import load_config
from manga_translate.translate import (
    Translator, _parse_numbered, load_glossary, system_prompt,
)


def test_parse_basic():
    assert _parse_numbered("0|Привет\n1|Мир") == {0: "Привет", 1: "Мир"}


def test_parse_strips_echoed_source():
    # the model sometimes echoes "ID|source|translation"
    assert _parse_numbered("0|日本語|Привет") == {0: "Привет"}


def test_parse_ignores_page_markers_and_blanks():
    resp = "=== PAGE 0 ===\n0|Текст\n\n=== PAGE 1 ===\n1|Ещё"
    assert _parse_numbered(resp) == {0: "Текст", 1: "Ещё"}


def test_parse_missing_ids_absent():
    parsed = _parse_numbered("0|A\n2|C")      # id 1 dropped by the model
    assert set(parsed) == {0, 2}


def test_system_prompt_includes_language_and_glossary():
    prompt = system_prompt("Russian", "ライト = Лайт")
    assert "Russian" in prompt
    assert "ライト = Лайт" in prompt


def test_translate_without_model_explains_how_to_set_one(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_MODEL"):
        Translator(load_config()).translate([["こんにちは"]], "English")


def test_endpoint_and_model_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("OPENAI_MODEL", "qwen3")
    tr = Translator(load_config())
    assert (tr.api_base, tr.model) == ("http://localhost:11434/v1", "qwen3")


def test_glossary_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "glossary.txt"
    path.write_text("# names\nコイ = Koi\n\nハルト = Haruto\n", encoding="utf-8")
    assert load_glossary(str(path)) == "コイ = Koi\nハルト = Haruto"
    assert load_glossary(None) == ""
