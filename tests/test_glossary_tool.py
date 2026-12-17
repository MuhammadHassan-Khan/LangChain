"""Tests for the local AI glossary and the ``define_term`` tool."""

from __future__ import annotations

import pytest

from data.glossary import GLOSSARY_DATA
from tools.glossary_tool import define_term


def test_tool_metadata():
    assert define_term.name == "define_term"
    assert "glossary" in define_term.description.lower()
    assert "term" in define_term.description.lower()


def test_all_six_required_terms_have_definition_and_example():
    expected = {"Agent", "Tool", "LLM", "Prompt", "RAG", "Memory"}
    assert expected.issubset({entry.term for entry in GLOSSARY_DATA})
    for entry in GLOSSARY_DATA:
        assert entry.definition.strip()
        assert entry.example.strip()
        result = define_term.invoke({"term": entry.term})
        assert "Term:" in result
        assert "Definition:" in result
        assert "Example:" in result
        assert entry.term in result
        assert entry.definition in result
        assert entry.example in result


@pytest.mark.parametrize(
    "alias, expected_term",
    [
        ("ai agent", "Agent"),
        ("agents", "Agent"),
        ("tools", "Tool"),
        ("tool use", "Tool"),
        ("large language model", "LLM"),
        ("large language models", "LLM"),
        ("prompts", "Prompt"),
        ("prompting", "Prompt"),
        ("retrieval augmented generation", "RAG"),
        ("retrieval-augmented generation", "RAG"),
        ("conversation memory", "Memory"),
    ],
)
def test_aliases_resolve(alias, expected_term):
    result = define_term.invoke({"term": alias})
    assert f"Term: {expected_term}" in result
    assert "Definition:" in result
    assert "Example:" in result


@pytest.mark.parametrize(
    "raw, expected_term",
    [
        ("  AGENT  ", "Agent"),
        ("(ai agent)?", "Agent"),
        ("  TOOL?! ", "Tool"),
        ("  Large   Language   Model  ", "LLM"),
        ("PROMPTS", "Prompt"),
        ("RAG.", "RAG"),
        ("conversation   memory!!", "Memory"),
    ],
)
def test_case_whitespace_and_punctuation(raw, expected_term):
    result = define_term.invoke({"term": raw})
    assert f"Term: {expected_term}" in result


@pytest.mark.parametrize("unknown", ["Transformer", "Neural Network", "Banana"])
def test_unknown_term_is_not_fabricated(unknown):
    result = define_term.invoke({"term": unknown})
    assert unknown in result
    assert "not in the course glossary" in result
    assert "Term:" not in result
    assert "Definition:" not in result
    assert "Example:" not in result
    for term in ("Agent", "Tool", "LLM", "Prompt", "RAG", "Memory"):
        assert term in result


@pytest.mark.parametrize("empty", ["", "   ", "?!", None])
def test_empty_input_is_safe(empty):
    result = define_term.invoke({"term": empty})
    assert isinstance(result, str)
    assert "Term:" not in result
    assert "definition" not in result.lower() or "please provide" in result.lower()
