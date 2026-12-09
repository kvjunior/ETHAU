"""Canonical form of account identifiers.

Ethereum addresses are case-insensitive (the mixed-case form is only a
checksum), so every module compares identifiers in one canonical form:
stripped of surrounding whitespace and lower-cased.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["Ids", "canonical_id", "canonical_ids"]

#: Identifiers may be given as any sequence or as a NumPy array.
Ids = Sequence[Any] | np.ndarray


def canonical_id(value: Any) -> str:
    """Return the canonical form of one identifier.

    Raises:
        ValueError: If the identifier is empty after stripping.
    """
    text = str(value).strip().lower()
    if not text:
        raise ValueError("identifiers must be non-empty")
    return text


def canonical_ids(ids: Ids) -> list[str]:
    """Return the canonical form of a collection of unique identifiers.

    Raises:
        ValueError: If two identifiers coincide after canonicalisation.
    """
    canonical = [canonical_id(value) for value in ids]
    if len(set(canonical)) != len(canonical):
        duplicates = sorted(key for key, count in Counter(canonical).items() if count > 1)
        raise ValueError(
            f"{len(duplicates)} duplicated identifiers (after lower-casing), e.g. {duplicates[:3]}"
        )
    return canonical
