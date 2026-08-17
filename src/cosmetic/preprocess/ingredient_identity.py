"""Resolve parsed ingredient names with exact, explainable rules.

G2 already preserved every parsed ``normalized_key``.  This module performs the
next small step: connect that observed key to the MFDS standard-name dictionary.
It deliberately supports only three decisions a student can explain:

1. an exact standard name wins;
2. one exact MFDS synonym maps to its standard name;
3. zero or multiple candidates stay unresolved.

There is no fuzzy, prefix, suffix, or edit-distance matching.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from cosmetic.preprocess.ingredient_knowledge import normalize_identity


IdentityStatus = Literal[
    "exact_standard",
    "approved_synonym",
    "approved_observed_repair",
    "unmatched",
    "ambiguous",
]


class IngredientIdentity(BaseModel):
    """One observed key and the exact dictionary decision made for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observed_key: str
    canonical_key: str | None
    status: IdentityStatus
    source: str
    candidates: tuple[str, ...] = ()
    present_in_parquet: bool = False


class MfdsIdentityIndex(BaseModel):
    """Normalized standard names and exact synonym-to-standard candidates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_sha256: str
    standard_names: frozenset[str]
    synonym_candidates: dict[str, tuple[str, ...]]


def file_sha256(path: Path) -> str:
    """Return a lowercase SHA-256 for a local input artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _synonym_forms(raw: str) -> set[str]:
    """Return exact forms stored in one MFDS synonym cell.

    The source uses commas both between synonyms and inside names such as
    ``에칠2,2-...``.  A comma is kept only when both neighbouring characters
    are ASCII digits.  Every other comma separates two synonyms.  We do not
    register the unsplit multi-synonym cell as an alias.
    """

    if not raw.strip():
        return set()
    parts: list[str] = []
    current: list[str] = []
    for index, character in enumerate(raw):
        previous = raw[index - 1] if index else ""
        following = raw[index + 1] if index + 1 < len(raw) else ""
        inside_number = (
            character == ","
            and "0" <= previous <= "9"
            and "0" <= following <= "9"
        )
        if character == "," and not inside_number:
            parts.append("".join(current))
            current = []
        else:
            current.append(character)
    parts.append("".join(current))
    return {
        normalized
        for value in parts
        if (normalized := normalize_identity(value))
    }


def load_mfds_identity_index(path: Path) -> MfdsIdentityIndex:
    """Load only the two MFDS columns required for exact identity resolution."""

    standards: set[str] = set()
    aliases: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"INGR_KOR_NAME", "INGR_SYNONYM"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError("MFDS dictionary is missing identity columns")
        for line_number, row in enumerate(reader, start=2):
            standard = normalize_identity(row.get("INGR_KOR_NAME") or "")
            if not standard:
                raise ValueError(f"MFDS standard name is blank at line {line_number}")
            standards.add(standard)
            for synonym in _synonym_forms(row.get("INGR_SYNONYM") or ""):
                aliases[synonym].add(standard)

    return MfdsIdentityIndex(
        source_sha256=file_sha256(path),
        standard_names=frozenset(standards),
        synonym_candidates={
            key: tuple(sorted(values)) for key, values in sorted(aliases.items())
        },
    )


def resolve_ingredient_identities(
    observed_keys: Iterable[str],
    index: MfdsIdentityIndex,
    *,
    parquet_keys: Iterable[str] | None = None,
) -> tuple[IngredientIdentity, ...]:
    """Classify each unique observed key with the fixed exact-match precedence."""

    rows: list[IngredientIdentity] = []
    present = set(parquet_keys if parquet_keys is not None else observed_keys)
    for observed in sorted(set(observed_keys)):
        key = normalize_identity(observed)
        if not key:
            raise ValueError("observed ingredient identity cannot be blank")
        if key in index.standard_names:
            rows.append(
                IngredientIdentity(
                    observed_key=key,
                    canonical_key=key,
                    status="exact_standard",
                    source="mfds_standard_name",
                    candidates=(key,),
                    present_in_parquet=key in present,
                )
            )
            continue
        candidates = index.synonym_candidates.get(key, ())
        if len(candidates) == 1:
            rows.append(
                IngredientIdentity(
                    observed_key=key,
                    canonical_key=candidates[0],
                    status="approved_synonym",
                    source="mfds_synonym",
                    candidates=candidates,
                    present_in_parquet=key in present,
                )
            )
        elif len(candidates) > 1:
            rows.append(
                IngredientIdentity(
                    observed_key=key,
                    canonical_key=None,
                    status="ambiguous",
                    source="mfds_synonym_conflict",
                    candidates=candidates,
                    present_in_parquet=key in present,
                )
            )
        else:
            rows.append(
                IngredientIdentity(
                    observed_key=key,
                    canonical_key=None,
                    status="unmatched",
                    source="no_exact_mfds_match",
                    present_in_parquet=key in present,
                )
            )
    return tuple(rows)
