"""Shared text normalization for local lookups.

Tools and the quiz engine use the same normalization so ``" Python?! "`` and
``"python"`` resolve identically without fuzzy matching. This module imports
only the standard library, keeping the ``data`` layer free of framework and
provider dependencies.
"""

from __future__ import annotations

import unicodedata


def normalize_key(value: object) -> str:
    """Return a canonical lookup key for a user-supplied name.

    Steps: Unicode NFKC compatibility normalization, Unicode-safe casefold,
    trim, collapse internal whitespace, then remove punctuation surrounding the
    text (for example ``"  Python?! "`` becomes ``"python"``). Internal
    punctuation such as the hyphen in ``"retrieval-augmented generation"`` is
    preserved so aliases remain distinct. Non-string/blank input returns ``""``.
    """

    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKC", value).casefold().strip()
    if not text:
        return ""
    text = " ".join(text.split())

    def _is_surrounding_punctuation(char: str) -> bool:
        return unicodedata.category(char).startswith("P") or char in "`~^|+=<>"

    while text and _is_surrounding_punctuation(text[0]):
        text = text[1:].lstrip()
    while text and _is_surrounding_punctuation(text[-1]):
        text = text[:-1].rstrip()
    return " ".join(text.split())
