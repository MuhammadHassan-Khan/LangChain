"""Structured, beginner-friendly AI glossary data.

Definitions are short local content that never depends on an LLM. The tool
layer only formats these records; it never invents entries.
"""

from __future__ import annotations

from dataclasses import dataclass

from data.normalization import normalize_key


@dataclass(frozen=True)
class GlossaryEntry:
    """A glossary term with aliases, a simple definition, and an example."""

    term: str
    aliases: tuple[str, ...]
    definition: str
    example: str


GLOSSARY_DATA: tuple[GlossaryEntry, ...] = (
    GlossaryEntry(
        term="Agent",
        aliases=("ai agent", "agents", "ai agents"),
        definition=(
            "An AI agent is a system that uses a language model to reason about a goal "
            "and decide which actions or tools to use next."
        ),
        example=(
            "A student assistant agent reads a question, calls a course-schedule tool, "
            "and then explains the class time in plain language."
        ),
    ),
    GlossaryEntry(
        term="Tool",
        aliases=("tools", "tool use", "tool calling"),
        definition=(
            "A tool is a function an AI model can choose to call to get reliable "
            "information or perform an action outside the model itself."
        ),
        example=(
            "A study_hours tool takes the number of topics and hours per topic and "
            "returns the calculated total."
        ),
    ),
    GlossaryEntry(
        term="LLM",
        aliases=("large language model", "large language models", "llms"),
        definition=(
            "An LLM (large language model) is a model trained on large amounts of text "
            "to understand prompts and generate likely, useful text responses."
        ),
        example=(
            "When you ask a chatbot to explain a concept in simple words, an LLM "
            "generates that explanation."
        ),
    ),
    GlossaryEntry(
        term="Prompt",
        aliases=("prompts", "prompting"),
        definition=(
            "A prompt is the instruction or input you give a language model to guide "
            "what it should do or answer."
        ),
        example=(
            "A prompt like 'Explain Python loops with one short example' gives the model "
            "both a topic and an expected format."
        ),
    ),
    GlossaryEntry(
        term="RAG",
        aliases=(
            "retrieval augmented generation",
            "retrieval-augmented generation",
            "retrieval-augmented-gen",
        ),
        definition=(
            "RAG (retrieval-augmented generation) is a pattern where a system first "
            "retrieves relevant documents and then gives them to an LLM to help answer "
            "a question."
        ),
        example=(
            "A course assistant might search lecture notes for 'loops' and include the "
            "matching paragraphs in the prompt before answering."
        ),
    ),
    GlossaryEntry(
        term="Memory",
        aliases=("conversation memory", "chat memory"),
        definition=(
            "Memory in an AI assistant means keeping earlier messages or facts so that "
            "later replies can use that context."
        ),
        example=(
            "If a student says 'My name is Hassan', conversation memory lets the agent "
            "answer 'What is my name?' correctly in a later turn."
        ),
    ),
)

_GLOSSARY_LOOKUP: dict[str, GlossaryEntry] = {
    normalize_key(name): entry
    for entry in GLOSSARY_DATA
    for name in (entry.term, *entry.aliases)
}


def available_terms() -> tuple[str, ...]:
    """Return canonical glossary terms in display order."""

    return tuple(entry.term for entry in GLOSSARY_DATA)


def find_glossary_entry(term: object) -> GlossaryEntry | None:
    """Resolve a canonical term or alias; return ``None`` when not present."""

    key = normalize_key(term)
    if not key:
        return None
    return _GLOSSARY_LOOKUP.get(key)
