"""Content hashing for provenance records.

Every result written by this codebase carries hashes of the inputs that produced
it (configuration, split membership, data files), so that a number in the paper
can be traced back to the exact run that generated it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "canonical_json",
    "sha256_bytes",
    "sha256_file",
    "sha256_ids",
    "sha256_json",
]


def _to_builtin(obj: Any) -> Any:
    """Convert objects the ``json`` module rejects into plain Python types."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` to a canonical JSON string.

    Keys are sorted and whitespace is removed, so two equal objects always give
    the same string. NaN and infinity are rejected because they are not valid
    JSON and would make the hash depend on the reader. Mapping keys must be
    strings (or other types the ``json`` module accepts as keys).
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=_to_builtin,
    )


def sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    """Return the SHA-256 digest of the canonical JSON form of ``obj``."""
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def sha256_ids(ids: Iterable[str]) -> str:
    """Return an order-independent digest of a collection of identifiers.

    The identifiers are sorted before hashing, so the digest identifies the
    *set* (for example, the membership of a test fold), not its ordering.
    Duplicates are kept: two collections with different multiplicities differ.
    """
    return sha256_json(sorted(str(i) for i in ids))


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file, read in chunks of ``chunk_size`` bytes."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
