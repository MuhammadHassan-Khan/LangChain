"""LangChain tool for the local AI terminology glossary.

This tool only formats entries from :mod:`data.glossary`. A missing term is
reported honestly as not being in the course glossary; the model is instructed
to label any outside explanation as general knowledge.
"""

from __future__ import annotations

from langchain_core.tools import tool

from data.glossary import available_terms, find_glossary_entry


@tool
def define_term(term: str) -> str:
    """Look up a beginner-friendly definition and example in the local course glossary.

    Call this tool when the student asks what an AI or technical term means
    (for example Agent, Tool, LLM, Prompt, RAG, or Memory). Pass only the term.
    If the term is not in the glossary, the tool says so and lists available
    terms instead of inventing a definition.
    """

    display_term = term.strip() if isinstance(term, str) else ""
    terms = ", ".join(available_terms())
    if not display_term:
        return f"Please provide a term to define. Available terms: {terms}."

    entry = find_glossary_entry(display_term)
    if entry is None:
        return (
            f"'{display_term}' is not in the course glossary. "
            f"Available terms: {terms}."
        )
    return (
        f"Term: {entry.term}\n"
        f"Definition: {entry.definition}\n"
        f"Example: {entry.example}"
    )


# Return a safe plain-language message when argument parsing fails (for
# example a non-string passed through ``invoke``) instead of a traceback.
define_term.handle_validation_error = (  # type: ignore[attr-defined]
    "Please provide a glossary term as text, such as Agent, Tool, or RAG."
)

__all__ = ["define_term"]
