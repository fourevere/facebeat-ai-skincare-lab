"""Build the offline ingredient knowledge base for 6-axis LLM labelling.

Merges three local sources into one JSONL:

* AI-Hub ``지식성분데이터.xlsx`` — the only source carrying efficacy text.
* MFDS ingredient dictionary — standard names and synonyms for normalisation.
* MFDS restricted-ingredient list — safety flags.

Catalog ingredient frequency is computed from the collected Olive Young
articles so that labelling can be prioritised by real-world occurrence.

This stage performs no network I/O and never mutates its sources.  Parsing
helpers are pure functions; all filesystem access lives in :func:`build`.
Design rationale: ``docs/04_recommendation_design.md`` section 3.
"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from xml.etree import ElementTree as ET

import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from cosmetic.common.paths import CONFIG_DIR, PROJECT_ROOT

SPREADSHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

AxisKey = Literal["oiliness", "redness", "acne", "sensitivity", "pore", "pigment"]


class RestrictionFlag(BaseModel):
    """A regulatory restriction recorded against an ingredient."""

    model_config = ConfigDict(frozen=True)

    regulate_type: str
    limit_condition: str = ""


class IngredientKnowledge(BaseModel):
    """One labelling candidate: identity, evidence text, and catalog usage."""

    model_config = ConfigDict(frozen=True)

    ingredient_key: str = Field(min_length=1)
    korean_name: str = Field(min_length=1)
    inci_name: str = ""
    aliases: tuple[str, ...] = ()
    efficacy_raw: str = ""
    product_props_raw: str = ""
    chemical_props_raw: str = ""
    solubility_raw: str = ""
    in_mfds_dictionary: bool = False
    restriction: RestrictionFlag | None = None
    catalog_product_count: int = 0
    catalog_mean_position: float | None = None
    has_efficacy_text: bool = False


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------


def strip_parentheses(value: str) -> str:
    """Drop parenthetical qualifiers such as ``나이아신아마이드(비타민B3)``."""

    return re.sub(r"\([^)]*\)", "", value)


def _clean_unicode(value: str) -> str:
    """Apply compatibility normalisation and remove invisible format controls."""

    return "".join(
        char
        for char in unicodedata.normalize("NFKC", value)
        if unicodedata.category(char) != "Cf"
    )


def normalize_name(value: str, *, strip_parens: bool = True) -> str:
    """Canonical lookup key for an ingredient name."""

    cleaned = _clean_unicode(value)
    text = strip_parentheses(cleaned) if strip_parens else cleaned
    return re.sub(r"\s+", "", text).strip().lower()


def normalize_identity(value: str) -> str:
    """Normalise spacing/case without collapsing meaningful parentheses.

    ``normalize_name`` is the legacy label lookup key and intentionally keeps
    its historical parenthesis removal.  It cannot be used to recognise MFDS
    standard names: names such as ``적색104호의(1)`` and ``적색104호의(2)``
    would otherwise become the same key.
    """

    return re.sub(r"\s+", "", _clean_unicode(value)).strip().lower()


@dataclass(frozen=True, slots=True)
class IngredientVocabulary:
    """Normalised ingredient names used to segment space-separated lists.

    Only names supplied by the caller are ever used.  Nothing is inferred from
    the text itself, because guessing word boundaries is exactly how a safety
    ingredient goes missing.
    """

    keys: frozenset[str]
    max_words: int = 4
    guarded_keys: frozenset[str] = frozenset()

    def __contains__(self, value: str) -> bool:
        return normalize_identity(value) in self.keys

    def __bool__(self) -> bool:
        return bool(self.keys)


class TokenizationResult(BaseModel):
    """What a raw ingredient string was understood to contain.

    ``tokens`` alone hides whether the parse succeeded.  A product whose list
    was silently reduced to nothing looks identical to a product with no
    ingredients, so every discarded fragment is reported rather than dropped.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tokens: tuple[str, ...] = ()
    detected_format: str = "empty"
    warnings: tuple[str, ...] = ()
    #: Text that looked like content but whose ingredient boundaries could not
    #: be determined.  Never silently deleted.
    unresolved_fragments: tuple[str, ...] = ()
    #: Component titles and product names removed by a configured pattern.
    dropped_headers: tuple[str, ...] = ()
    #: Boilerplate removed by a configured marker.
    dropped_disclaimers: tuple[str, ...] = ()
    parse_complete: bool = True


_DEFAULT_DELIMITERS: tuple[str, ...] = ("@", "[]")
_DEFAULT_HEADER_PATTERNS: tuple[str, ...] = (
    r"^\[[^\]]+\]$",
    r"^\*+\s*(?:표시|분사제|원료|참고|주의)\s*[:：]",
    r"^\*?\s*(?:토너|크림|세럼|앰플|로션|에센스|본품|증정품)\s*$",
    r"(?i)^[A-Z0-9][A-Z0-9 ._/-]{3,}\b(?:FACE|EYE|VITAMIN|HYDRATING|TONIC|CREAM|SERUM|AMPOULE|LOTION)\b.*$",
)
_DEFAULT_DISCLAIMER_MARKERS: tuple[str, ...] = (
    "제공된 성분은",
    "최신정보는",
    "제품 포장",
    "변경될 수 있습니다",
    "고객관리지원팀",
)


def _space_settings(settings: Mapping[str, Any]) -> Mapping[str, Any]:
    value = settings.get("space_segmentation")
    return value if isinstance(value, Mapping) else {}


def _edit_distance_at_most_one(left: str, right: str) -> bool:
    """Return true only for one insertion, deletion, or substitution."""

    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) == 1
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    index_short = index_long = differences = 0
    while index_short < len(shorter) and index_long < len(longer):
        if shorter[index_short] == longer[index_long]:
            index_short += 1
            index_long += 1
            continue
        differences += 1
        index_long += 1
        if differences > 1:
            return False
    return True


def _guarded_near_match(
    value: str, vocabulary: IngredientVocabulary | None
) -> str | None:
    """Detect a likely typo of a configured hard-filter ingredient."""

    if not vocabulary or not vocabulary.guarded_keys:
        return None
    key = normalize_identity(value)
    if key in vocabulary.keys:
        return None
    return next(
        (
            guarded
            for guarded in sorted(vocabulary.guarded_keys)
            if _edit_distance_at_most_one(key, guarded)
        ),
        None,
    )


def _exact_spelling_repairs(settings: Mapping[str, Any]) -> dict[str, str]:
    value = settings.get("exact_spelling_repairs")
    if not isinstance(value, Mapping):
        return {}
    return {
        normalize_identity(str(source)): str(target).strip()
        for source, target in value.items()
        if str(source).strip() and str(target).strip()
    }


def _apply_exact_spelling_repair(
    value: str,
    repairs: Mapping[str, str],
    vocabulary: IngredientVocabulary | None,
) -> tuple[str, str | None]:
    """Apply only a configured whole-token repair to an authoritative target."""

    target = repairs.get(normalize_identity(value))
    if not target or not vocabulary or target not in vocabulary:
        return value, None
    return target, (
        f"exact_spelling_repaired:{normalize_identity(value)}"
        f"->{normalize_identity(target)}"
    )


def _split_on_literals(text: str, delimiters: Sequence[str]) -> list[str]:
    pattern = "|".join(re.escape(d) for d in delimiters)
    return re.split(pattern, text) if pattern else [text]


def _strip_disclaimers(
    fragment: str, markers: Sequence[str]
) -> tuple[str, list[str]]:
    """Cut configured boilerplate off the end of a fragment.

    The disclaimer is appended to the final ingredient with only a space between
    them, so it cannot be removed by splitting — it has to be recognised.
    """

    cut = len(fragment)
    for marker in markers:
        position = fragment.find(marker)
        if position != -1:
            cut = min(cut, position)
    if cut >= len(fragment):
        return fragment, []
    return fragment[:cut].strip(), [fragment[cut:].strip()]


def _is_header(line: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, line) for pattern in patterns)


def _is_noningredient_annotation(fragment: str) -> bool:
    """Recognise standalone list labels/concentration notes, never ingredient text."""

    value = fragment.strip()
    # Stray bullets, punctuation and decomposed Unicode marks are formatting,
    # not ingredients.  This deliberately excludes letters and digits: a bare
    # ``1`` can be the left half of the observed ``1, 2-헥산다이올`` typo and
    # must not be discarded before dictionary-proven repair gets a chance.
    formatting_only = bool(value) and all(
        unicodedata.category(char)[0] in {"M", "P", "S", "Z"}
        for char in value
    )
    return bool(
        formatting_only
        or re.fullmatch(r"[*+†‡※■●\s]+", value)
        or re.fullmatch(r"[*+†‡※■●\s-]*(?:전성분|성분)\s*[:：-]?", value)
        or re.fullmatch(
            r"[*+†‡※■●\s]*(?:함량\s*)?\(?\s*[\d,.]+\s*(?:%|ppm|ppb|iu(?:/g)?|mg|mcg|[μµ]g|ug|g|ml)\s*\)?",
            value,
            flags=re.IGNORECASE,
        )
    )


def _segment_by_vocabulary(
    words: Sequence[str], vocabulary: IngredientVocabulary, *, max_unmatched_run: int
) -> tuple[list[str], list[str], list[str]]:
    """Segment a space-only list without hiding ambiguous boundaries.

    A complete parse is accepted only when the vocabulary admits exactly one
    full segmentation.  If no complete path exists, known names are retained
    conservatively and an unknown singleton is promoted only when confirmed
    names bound it on both sides.  Leading/trailing unknown text remains
    unresolved.  Multiple valid paths fail closed instead of selecting a
    greedy longest match.
    """

    memo: dict[int, list[tuple[str, ...]]] = {}

    def full_paths(index: int) -> list[tuple[str, ...]]:
        if index == len(words):
            return [()]
        if index in memo:
            return memo[index]
        paths: list[tuple[str, ...]] = []
        for length in range(1, min(vocabulary.max_words, len(words) - index) + 1):
            surface = " ".join(words[index : index + length])
            if surface not in vocabulary:
                continue
            token = re.sub(r"\s+", "", surface)
            for tail in full_paths(index + length):
                paths.append((token, *tail))
                if len(paths) >= 2:
                    memo[index] = paths
                    return paths
        memo[index] = paths
        return paths

    complete = full_paths(0)
    if len(complete) == 1:
        return list(complete[0]), [], []
    if len(complete) > 1:
        return [], [" ".join(words)], ["ambiguous_space_segmentation"]

    spans: list[tuple[bool, str]] = []
    index = 0
    while index < len(words):
        matches: list[int] = []
        for length in range(1, min(vocabulary.max_words, len(words) - index) + 1):
            if " ".join(words[index : index + length]) in vocabulary:
                matches.append(length)
        if len(matches) > 1:
            return [], [" ".join(words)], ["ambiguous_space_segmentation"]
        if matches:
            length = matches[0]
            spans.append((True, re.sub(r"\s+", "", " ".join(words[index : index + length]))))
            index += length
        else:
            spans.append((False, words[index]))
            index += 1

    tokens: list[str] = []
    unresolved: list[str] = []
    warnings: list[str] = []
    cursor = 0
    while cursor < len(spans):
        known, surface = spans[cursor]
        if known:
            tokens.append(surface)
            cursor += 1
            continue
        end = cursor
        pending: list[str] = []
        while end < len(spans) and not spans[end][0]:
            pending.append(spans[end][1])
            end += 1
        bounded = cursor > 0 and end < len(spans) and spans[cursor - 1][0] and spans[end][0]
        guarded_match = next(
            (
                match
                for word in pending
                if (match := _guarded_near_match(word, vocabulary)) is not None
            ),
            None,
        )
        if guarded_match is not None:
            unresolved.append(" ".join(pending))
            warnings.append(f"guarded_near_match:{guarded_match}")
        elif bounded and len(pending) <= max_unmatched_run:
            tokens.extend(re.sub(r"\s+", "", word) for word in pending)
            warnings.append("bounded_unknown_token")
        else:
            unresolved.append(" ".join(pending))
            warnings.append("unresolved_space_run")
        cursor = end
    return tokens, unresolved, warnings


def _join_wrapped_names(
    text: str,
    vocabulary: IngredientVocabulary | None,
    repairs: Mapping[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Join only newlines proven to split one authoritative ingredient name."""

    if not vocabulary:
        return text, []
    working = text.replace("\r\n", "\n").replace("\r", "\n")
    warnings: list[str] = []
    offset = 0
    while True:
        index = working.find("\n", offset)
        if index < 0:
            break
        boundary = r"(?<!\d),|,(?!\d)|[·@]|\[\]"
        left_chunk = re.split(boundary, working[:index])[-1].strip()
        right_chunk = re.split(boundary, working[index + 1 :], maxsplit=1)[0].strip()
        if re.match(r"^(?:\[[^\]]+\]|[■●#])", right_chunk):
            offset = index + 1
            continue
        left_words = left_chunk.split()
        right_words = right_chunk.split()
        candidates: list[str] = []
        for left_count in range(1, min(vocabulary.max_words, len(left_words)) + 1):
            for right_count in range(1, min(vocabulary.max_words, len(right_words)) + 1):
                left = " ".join(left_words[-left_count:])
                right = " ".join(right_words[:right_count])
                joined = f"{left}{right}"
                # The line break can sit inside an annotated ingredient, e.g.
                # ``**나이\n아신아마이드`` or
                # ``3-O-\n에틸아스코빅애씨드(20,000 ppm)``.  Accept the join
                # only when annotation removal yields one exact vocabulary
                # identity; the annotation is stripped later per token.
                joined_base, _ = _strip_token_annotations(joined, vocabulary)
                joined_base, _ = _apply_exact_spelling_repair(
                    joined_base, repairs or {}, vocabulary
                )
                if joined_base not in vocabulary:
                    continue
                # Two independently valid names form a real list boundary.
                # A standalone amount or a marked explanatory line on the
                # right is a boundary too; otherwise ``제라니올\n* 기능성
                # 성분: ...`` could be joined and the safety name stripped as
                # part of a title.  ``1,2-\n헥산다이올`` remains joinable even
                # though ``헥산다이올`` is independently registered.
                left_base, _ = _strip_token_annotations(left, vocabulary)
                right_base, _ = _strip_token_annotations(right, vocabulary)
                right_is_note = _is_noningredient_annotation(right) or bool(
                    re.match(
                        r"^[*+※#†‡]+\s*(?:기능성|표시|원료|참고|주의)\b",
                        right,
                    )
                )
                continues_open_annotation = left_chunk.count("(") > left_chunk.count(")")
                if (
                    left_base in vocabulary and right_base in vocabulary
                ) or (right_is_note and not continues_open_annotation):
                    continue
                candidates.append(normalize_identity(joined_base))
        unique = tuple(dict.fromkeys(candidates))
        if len(unique) == 1:
            working = working[:index].rstrip() + working[index + 1 :].lstrip()
            warnings.append(f"wrapped_name_joined:{unique[0]}")
            offset = max(0, index - 1)
        else:
            if len(unique) > 1:
                warnings.append("ambiguous_wrapped_name")
            offset = index + 1
    return working, warnings


def _repair_numeric_comma_typo(
    text: str,
    vocabulary: IngredientVocabulary | None,
    repairs: Mapping[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Repair the observed ``1,2,-헥산다이올`` typo by exact dictionary match."""

    if not vocabulary:
        return text, []
    warnings: list[str] = []
    extra_comma = re.compile(r"(?P<prefix>\d,\d)\s*,\s*(?P<suffix>-[^,\n·@\[\]]+)")
    spaced_decimal = re.compile(
        r"(?P<left>\d)\s*,\s+(?P<right>\d-[^,\n·@\[\]]+)"
    )

    def replace_extra(match: re.Match[str]) -> str:
        candidate = f"{match.group('prefix')}{match.group('suffix').strip()}"
        if candidate not in vocabulary:
            return match.group(0)
        warnings.append(f"numeric_comma_typo_repaired:{normalize_identity(candidate)}")
        return candidate

    def replace_spaced(match: re.Match[str]) -> str:
        candidate = f"{match.group('left')},{match.group('right').strip()}"
        repaired, repair_warning = _apply_exact_spelling_repair(
            candidate, repairs or {}, vocabulary
        )
        if repaired not in vocabulary:
            return match.group(0)
        warnings.append(
            f"spaced_numeric_comma_repaired:{normalize_identity(repaired)}"
        )
        if repair_warning:
            warnings.append(repair_warning)
        return repaired

    repaired = extra_comma.sub(replace_extra, text)
    repaired = spaced_decimal.sub(replace_spaced, repaired)
    return repaired, warnings


def _split_numeric_ingredient_boundary(
    text: str,
    vocabulary: IngredientVocabulary | None,
) -> tuple[str, list[str]]:
    """Split ``...-20,1,2-...`` only when both sides are known names.

    A comma between digits normally belongs to an ingredient such as
    ``1,2-헥산다이올``.  It is still a list separator when the previous
    ingredient itself ends in a digit, for example
    ``메틸글루세스-20,1,2-헥산다이올``.  Both complete sides must exist in the
    authoritative vocabulary; otherwise the original text is left untouched.
    """

    if not vocabulary:
        return text, []
    pattern = re.compile(
        r"(?P<left>[^,\n·@\[\]]+?\d)\s*,\s*"
        r"(?P<right>\d,\d-[^,\n·@\[\]]+)"
    )
    warnings: list[str] = []

    def replace(match: re.Match[str]) -> str:
        whole = match.group(0).strip()
        if whole in vocabulary:
            return match.group(0)
        left = match.group("left").strip()
        right = match.group("right").strip()
        if left not in vocabulary or right not in vocabulary:
            return match.group(0)
        warnings.append(
            "numeric_ingredient_boundary_split:"
            f"{normalize_identity(left)}->{normalize_identity(right)}"
        )
        return f"{left}\n{right}"

    return pattern.sub(replace, text), warnings


_EDGE_MARKERS = re.compile(
    r'''^(?:["'“”*+#†‡※]+\s*)|(?:\s*["'“”*+#†‡※.\u0300-\u036f]+)$'''
)
_TRAILING_BRACKET = re.compile(r"^(?P<base>.+?)\s*(?P<note>\[[^\]]+\])\s*$")
_TRAILING_PAREN = re.compile(r"^(?P<base>.+?)\s*(?P<note>\([^()]+\))\s*$")
_AMOUNT_UNIT = r"(?:%|ppm|ppb|iu(?:/g)?|mg|mcg|[μµ]g|ug|g|ml)"
_TRAILING_INLINE_AMOUNT = re.compile(
    rf"^(?P<base>.+?)(?P<note>\s*[*+#†‡※]*\s*[\d,.]+\s*{_AMOUNT_UNIT})\s*$",
    flags=re.IGNORECASE,
)
_SUSPICIOUS_ANNOTATION = re.compile(
    rf"[*#†‡※]|[\d,.]+\s*{_AMOUNT_UNIT}\)?\s*$",
    flags=re.IGNORECASE,
)


def _strip_token_annotations(
    fragment: str, vocabulary: IngredientVocabulary | None
) -> tuple[str, list[str]]:
    """Remove proven footnote/concentration annotations, preserving name syntax."""

    value = _clean_unicode(fragment).strip().replace("（", "(").replace("）", ")")
    warnings: list[str] = []
    if value != fragment.strip():
        warnings.append("unicode_format_normalized")
    if not value:
        return value, warnings

    # Observed functional-ingredient notation can carry both an approved
    # Korean name and an exact dictionary alias before the concentration:
    # ``에칠아스코빌에텔(3-O-에틸아스코빅애씨드)(1.8%)``.  Retain the outer
    # registered name only when both names independently exist; otherwise the
    # nested parentheses remain unresolved.
    if vocabulary:
        alias_amount = re.fullmatch(
            rf"(?P<base>[^()]+)\((?P<alias>[^()]+)\)"
            rf"\(\s*[\d,.]+\s*{_AMOUNT_UNIT}\s*\)",
            value,
            flags=re.IGNORECASE,
        )
        if (
            alias_amount
            and alias_amount.group("base").strip() in vocabulary
            and alias_amount.group("alias").strip() in vocabulary
        ):
            value = alias_amount.group("base").strip()
            warnings.append("dictionary_alias_annotation_stripped")

    # A trailing footnote marker is unambiguously metadata once a list
    # delimiter established this fragment's boundary.  Leading markers remain
    # conservative because they also introduce marketing notes.
    trailing = re.sub(r"\s*[" + re.escape("*+#†‡※") + r"]+$", "", value).strip()
    if trailing != value and re.fullmatch(r"[0-9A-Za-z가-힣/(),+_. -]+", trailing):
        value = trailing
        warnings.append("edge_annotation_stripped")

    stripped = _EDGE_MARKERS.sub("", value).strip()
    if stripped != value:
        annotated_base = re.sub(r"\([^()]+\)\s*$", "", stripped).strip()
        if (
            not vocabulary
            or stripped in vocabulary
            or annotated_base in vocabulary
        ):
            value = stripped
            warnings.append("edge_annotation_stripped")

    amount = _TRAILING_INLINE_AMOUNT.match(value)
    if amount and vocabulary:
        base = _EDGE_MARKERS.sub("", amount.group("base").strip()).strip()
        if base in vocabulary:
            value = base
            warnings.append("inline_concentration_annotation_stripped")

    for pattern, warning in (
        (_TRAILING_BRACKET, "bracket_annotation_stripped"),
        (_TRAILING_PAREN, "parenthetical_annotation_stripped"),
    ):
        while True:
            match = pattern.match(value)
            if not match or not vocabulary:
                break
            base = _EDGE_MARKERS.sub("", match.group("base").strip()).strip()
            note = match.group("note")
            explicit_annotation = bool(
                re.search(
                    rf"(?i)(?:vitamin|비타민|[\d,.]+\s*{_AMOUNT_UNIT}|iln|표시\s*:)",
                    note,
                )
            )
            amount_annotation = bool(
                re.fullmatch(
                    rf"\(\s*[\d,.]+\s*{_AMOUNT_UNIT}\s*\)",
                    note,
                    flags=re.IGNORECASE,
                )
            )
            plausible_unknown_base = bool(
                re.fullmatch(r"[0-9A-Za-z가-힣/,+_.-]+", base)
            )
            # Preserve MFDS names whose parentheses are part of their identity;
            # explicit concentration/footnote syntax is metadata even when an
            # alias containing it appears in a secondary vocabulary source.
            # A numeric amount is also unambiguous metadata on an unknown but
            # ingredient-shaped base (e.g. a newly registered extract).  This
            # strips only the amount; it never guesses or rewrites the name.
            if (value in vocabulary and not explicit_annotation) or (
                base not in vocabulary
                and not (amount_annotation and plausible_unknown_base)
            ):
                break
            value = base
            if base != match.group("base").strip():
                warnings.append("edge_annotation_stripped")
            warnings.append(warning)
    return value, warnings


def _split_dictionary_period_list(
    fragment: str, vocabulary: IngredientVocabulary | None
) -> tuple[list[str], list[str]]:
    """Split period-separated names only when every item is authoritative.

    One saved list uses ``토코페롤. 카프릴릴메티콘. ...`` instead of commas.
    A period also occurs in prose and decimal concentrations, so it is never a
    general delimiter.  The split is valid only when at least two pieces each
    reduce to an exact vocabulary identity.
    """

    if not vocabulary or not re.search(r"\.\s+", fragment):
        return [fragment], []
    parts = [part.strip() for part in re.split(r"\.\s+", fragment) if part.strip()]
    if len(parts) < 2:
        return [fragment], []
    for part in parts:
        base, _ = _strip_token_annotations(part, vocabulary)
        if base not in vocabulary:
            return [fragment], []
    return parts, ["dictionary_period_delimiter"]


def _strip_inline_list_prefix(
    fragment: str, vocabulary: IngredientVocabulary | None
) -> tuple[str, str | None]:
    """Remove a title ending in ``전성분:`` only before an exact first name."""

    if not vocabulary:
        return fragment, None
    match = re.match(
        r"^(?P<prefix>.*?(?:전성분|성분)\s*[-:：])\s*(?P<first>.+)$",
        fragment,
    )
    if not match:
        return fragment, None
    first, _ = _strip_token_annotations(match.group("first"), vocabulary)
    if first not in vocabulary:
        return fragment, None
    return match.group("first").strip(), match.group("prefix").strip()


def _is_component_label(label: str) -> bool:
    """Distinguish product/component section titles from formula-code notes."""

    value = label.strip().strip("[]").strip()
    return bool(value) and not (
        re.fullmatch(r"(?i)ILN\d+", value)
        or re.fullmatch(
            r"(?i)Vitamin\s+[A-Z]\s+[\d,.]+%",
            value,
        )
    )


def _scan_component_labels(text: str) -> list[str]:
    """Collect explicit component headings before hard-wrap normalisation.

    This must run on the raw field.  Otherwise a newline immediately before
    ``[증정]`` can be joined to the preceding known ingredient and hide the
    deployment boundary.  A single product title is harmless; distinct labels
    mean several formulae were serialized into one article.
    """

    labels: list[str] = []
    for match in re.finditer(r"\[[^\]]+\]", text):
        label = match.group(0)
        if _is_component_label(label):
            labels.append(label)
    heading = re.compile(
        r"(?:^|[\n,/])\s*[■●#.-]*\s*"
        r"(?P<label>(?:수딩\s+)?(?:토너|크림|세럼|앰플|로션|에센스|미스트|"
        r"젤|아이크림|폼|패드|캡슐|솔루션|본품|증정|1제|2제))\s*[:：]",
        flags=re.IGNORECASE,
    )
    labels.extend(match.group("label").strip() for match in heading.finditer(text))
    return labels


def _protect_parenthetical_commas(text: str, sentinel: str) -> str:
    """Protect commas inside parentheses before list-level comma splitting."""

    output: list[str] = []
    depth = 0
    for char in text:
        if char in "(（":
            depth += 1
        elif char in ")）" and depth:
            depth -= 1
        output.append(sentinel if char == "," and depth else char)
    return "".join(output)


def _split_space_units(text: str) -> list[str]:
    """Split on whitespace outside parentheses/brackets only."""

    units: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char in "([（":
            depth += 1
        elif char in ")]）" and depth:
            depth -= 1
        if char.isspace() and depth == 0:
            if current:
                units.append("".join(current))
                current.clear()
            continue
        current.append(char)
    if current:
        units.append("".join(current))
    return units


def _token_is_allowed(
    token: str,
    vocabulary: IngredientVocabulary | None,
    *,
    low: int,
    high: int,
) -> bool:
    """Known standard names are allowed even when legacy length limits reject them."""

    if not token:
        return False
    return bool(vocabulary and token in vocabulary) or low <= len(normalize_identity(token)) <= high


def tokenize_ingredients_detailed(
    text: str,
    settings: Mapping[str, Any],
    vocabulary: IngredientVocabulary | None = None,
) -> TokenizationResult:
    """Split a raw ingredient list, reporting what could not be understood.

    Olive Young ships at least five separator conventions for the same field:
    comma, newline, ``·``, repeated ``@``, and repeated literal ``[]``.  Some
    products use no separator at all and rely on spaces, which cannot be split
    safely without knowing the names — ``세테아릴 올리베이트`` is one ingredient
    and ``실리카 페녹시에탄올`` is two.  Those lists are therefore segmented
    against ``vocabulary`` by longest match, and anything unmatched is reported
    instead of guessed.

    Without a ``vocabulary`` the space-only lists stay whole, which is the
    historical behaviour :func:`tokenize_ingredients` preserves.
    """

    if not text or not text.strip():
        return TokenizationResult(
            detected_format="empty",
            warnings=("ingredients_missing",),
            parse_complete=False,
        )

    # Parentheses can be part of an MFDS standard name.  Annotation removal is
    # therefore done per token and only when the base name is authoritative.
    cleaned_text = _clean_unicode(text)
    unicode_normalized = cleaned_text != text
    body = cleaned_text.replace("\r\n", "\n").replace("\r", "\n")
    component_labels = _scan_component_labels(body)
    delimiters = tuple(settings.get("delimiter_tokens", _DEFAULT_DELIMITERS))
    min_repeat = int(settings.get("delimiter_min_repeat", 3))
    header_patterns = tuple(settings.get("header_patterns", _DEFAULT_HEADER_PATTERNS))
    markers = tuple(settings.get("disclaimer_markers", _DEFAULT_DISCLAIMER_MARKERS))
    repairs = _exact_spelling_repairs(settings)
    space_config = _space_settings(settings)
    max_unmatched_run = int(space_config.get("max_unmatched_run_for_token", 1))

    detected: list[str] = []
    active_literals = [d for d in delimiters if body.count(d) >= min_repeat]
    detected.extend("empty_bracket" if d == "[]" else "at" for d in active_literals)

    # Comma, newline and ``·`` are list separators unless an authoritative name
    # proves that a newline is only a hard wrap.  The repeat threshold applies
    # only to ``@`` and ``[]``, which could plausibly sit inside prose.
    #
    # ``1,2-헥산다이올`` embeds a comma, so a comma between two digits is not a
    # separator.  ``카프릴릭/카프릭…`` and ``C12-15알킬…`` keep their / and -.
    if re.search(r"(?<!\d),|,(?!\d)", body):
        detected.append("comma")
    if "\n" in body:
        detected.append("newline")
    if "·" in body:
        detected.append("middot")

    working, wrap_warnings = _join_wrapped_names(body, vocabulary, repairs)
    working, comma_warnings = _repair_numeric_comma_typo(
        working, vocabulary, repairs
    )
    working, boundary_warnings = _split_numeric_ingredient_boundary(
        working, vocabulary
    )
    for literal in active_literals:
        working = working.replace(literal, "\n")

    # A comma between two digits belongs to the name (``1,2-헥산다이올``,
    # ``2-올레아미도-1,3-옥타데칸디올``).  Protecting it before the split is
    # exact, where splitting and rejoining only worked when the left half was
    # nothing but digits — which the second example is not.
    sentinel = "\x00"
    protected = _protect_parenthetical_commas(working, sentinel)
    protected = re.sub(r"(?<=\d),(?=\d)", sentinel, protected)
    pattern = settings.get("split_pattern", r"[,\n·]")
    raw_parts = [p.replace(sentinel, ",") for p in re.split(pattern, protected)]
    period_warnings: list[str] = []
    parts: list[str] = []
    for raw_part in raw_parts:
        if not raw_part.strip():
            continue
        expanded, notes = _split_dictionary_period_list(raw_part.strip(), vocabulary)
        parts.extend(expanded)
        period_warnings.extend(notes)

    low = int(settings.get("min_token_length", 2))
    high = int(settings.get("max_token_length", 40))

    tokens: list[str] = []
    unresolved: list[str] = []
    headers: list[str] = []
    disclaimers: list[str] = []
    warnings: list[str] = [
        *wrap_warnings,
        *comma_warnings,
        *boundary_warnings,
        *period_warnings,
    ]
    if unicode_normalized:
        warnings.append("unicode_format_normalized")
    used_space_segmentation = False

    for part in parts:
        fragment, cut = _strip_disclaimers(part, markers)
        if cut:
            disclaimers.extend(cut)
            warnings.append("disclaimer_stripped")
        if not fragment:
            continue

        fragment, list_prefix = _strip_inline_list_prefix(fragment, vocabulary)
        if list_prefix is not None:
            headers.append(list_prefix)
            warnings.append("inline_list_prefix_stripped")

        if _is_noningredient_annotation(fragment):
            headers.append(fragment)
            warnings.append("annotation_fragment_stripped")
            continue

        # A component label can share a line with the first ingredient
        # (``[토너] 정제수, …``), so stripping only whole-line headers leaves
        # ``[토너]`` to be scored as an ingredient.
        if settings.get("inline_bracket_label", True):
            while True:
                label = re.match(r"^\s*(\[[^\]]*\])\s*", fragment)
                if not label:
                    break
                headers.append(label.group(1))
                if _is_component_label(label.group(1)):
                    component_labels.append(label.group(1))
                warnings.append("inline_label_stripped")
                fragment = fragment[label.end() :].strip()
            if not fragment:
                continue

        if _is_header(fragment, header_patterns):
            headers.append(fragment)
            if re.fullmatch(r"\[[^\]]+\]", fragment) and _is_component_label(fragment):
                component_labels.append(fragment)
            warnings.append("header_stripped")
            continue

        fragment, pre_repair = _apply_exact_spelling_repair(
            fragment, repairs, vocabulary
        )
        if pre_repair:
            warnings.append(pre_repair)
        fragment, annotation_warnings = _strip_token_annotations(fragment, vocabulary)
        warnings.extend(annotation_warnings)
        fragment, spelling_warning = _apply_exact_spelling_repair(
            fragment, repairs, vocabulary
        )
        if spelling_warning:
            warnings.append(spelling_warning)
        if not fragment:
            continue
        collapsed = re.sub(r"\s+", "", fragment)
        # A delimiter established this boundary, so the fragment is one
        # ingredient even when the vocabulary has never seen it.
        if not re.search(r"\s", fragment.strip()):
            if _SUSPICIOUS_ANNOTATION.search(fragment) and not (
                vocabulary and fragment in vocabulary
            ):
                unresolved.append(fragment)
                warnings.append("unresolved_annotation")
                continue
            guarded_match = _guarded_near_match(fragment, vocabulary)
            if guarded_match is not None:
                unresolved.append(fragment)
                warnings.append(f"guarded_near_match:{guarded_match}")
                continue
            if (
                vocabulary
                and not detected
                and fragment not in vocabulary
            ):
                unresolved.append(fragment)
                warnings.append("unknown_single_token")
                continue
            if _token_is_allowed(collapsed, vocabulary, low=low, high=high):
                tokens.append(collapsed)
            elif collapsed:
                unresolved.append(fragment)
                warnings.append("token_length_out_of_range")
            continue

        # An explicit list delimiter already established this fragment's
        # boundaries.  If the whole spaced surface is an authoritative name,
        # accept it even when its words are also valid shorter names.
        if vocabulary and detected and fragment in vocabulary:
            tokens.append(collapsed)
            continue

        if (
            vocabulary
            and vocabulary.keys
            and bool(space_config.get("enabled", True))
        ):
            words: list[str] = []
            for word in _split_space_units(fragment):
                word, pre_word_repair = _apply_exact_spelling_repair(
                    word, repairs, vocabulary
                )
                if pre_word_repair:
                    warnings.append(pre_word_repair)
                cleaned_word, word_warnings = _strip_token_annotations(word, vocabulary)
                cleaned_word, word_repair = _apply_exact_spelling_repair(
                    cleaned_word, repairs, vocabulary
                )
                warnings.extend(word_warnings)
                if word_repair:
                    warnings.append(word_repair)
                if _is_noningredient_annotation(cleaned_word) or _is_header(
                    cleaned_word, header_patterns
                ):
                    headers.append(cleaned_word)
                    warnings.append("inline_annotation_fragment_stripped")
                    continue
                words.append(cleaned_word)
            if not words:
                continue
            segmented, leftover, notes = _segment_by_vocabulary(
                words, vocabulary, max_unmatched_run=max_unmatched_run
            )
            used_space_segmentation = True
            for token in segmented:
                if _token_is_allowed(token, vocabulary, low=low, high=high):
                    tokens.append(token)
                else:
                    unresolved.append(token)
                    warnings.append("token_length_out_of_range")
            unresolved.extend(leftover)
            warnings.extend(notes)
            continue

        if _token_is_allowed(collapsed, vocabulary, low=low, high=high):
            tokens.append(collapsed)
        elif collapsed:
            unresolved.append(fragment)
            warnings.append("token_length_out_of_range")

    if not detected:
        detected.append("space" if used_space_segmentation else "single_token")

    # Ingredient rows from several components cannot be scored as one product
    # until the main-product boundary is known.  Formula codes such as ILN are
    # excluded above; two distinct product labels, or even one gift-only label,
    # keep the row fail-closed.
    unique_component_labels = tuple(dict.fromkeys(component_labels))
    gift_only = any(
        re.search(r"(?:증정|추가구성)", label)
        and not re.search(r"본품\s*/\s*증정\s*동일", label)
        for label in unique_component_labels
    )
    if len(unique_component_labels) > 1 or gift_only:
        unresolved.append(
            "component_boundary:" + " | ".join(unique_component_labels)
        )
        warnings.append("component_boundary_unresolved")

    # Duplicates are kept.  ``catalog.py`` weights by position and divides by the
    # token count, so collapsing repeats here would silently rescore every
    # product in the catalogue.
    if not tokens:
        warnings.append("nonempty_zero_token")
    return TokenizationResult(
        tokens=tuple(tokens),
        detected_format="+".join(dict.fromkeys(detected)),
        warnings=tuple(dict.fromkeys(warnings)),
        unresolved_fragments=tuple(unresolved),
        dropped_headers=tuple(headers),
        dropped_disclaimers=tuple(disclaimers),
        parse_complete=bool(tokens) and not unresolved,
    )


def tokenize_ingredients(text: str, settings: Mapping[str, Any]) -> list[str]:
    """Split a raw ingredient list into individual ingredient tokens.

    Kept for callers that only need the tokens.  Without a vocabulary this
    behaves as it always has: space-separated lists stay whole and are dropped
    by the length filter.  Pass a vocabulary to
    :func:`tokenize_ingredients_detailed` to parse those safely.
    """

    return list(tokenize_ingredients_detailed(text, settings).tokens)


#: Shapes no standard ingredient name has.  ``catalog_frequency.jsonl`` records
#: whatever the tokenizer produced, so a previous parse of ``향료 *100,000ppm``
#: left ``향료*100`` behind as if it were a name.  Feeding that back in would
#: teach the segmenter to reproduce the very error it exists to fix.
_IMPLAUSIBLE_NAME = re.compile(r"[*™]|^\d+$|^[^0-9A-Za-z가-힣]+$")


def build_vocabulary(
    *,
    knowledge_base: Path | None = None,
    catalog_frequency: Path | None = None,
    axis_labels: Path | None = None,
    survey_config: Path | None = None,
    mfds_dictionary: Path | None = None,
    extra: Iterable[str] = (),
    max_words: int = 4,
) -> IngredientVocabulary:
    """Collect known ingredient names from the files the caller names.

    Every source is optional and explicit.  Nothing is discovered by walking the
    project, so two roots cannot contribute to one vocabulary by accident.

    ``mfds_dictionary`` is the authoritative standard-name list and the source
    that matters; it is gitignored, so feature worktrees fall back to the
    knowledge base's ``aliases``, which were built from it.

    ``catalog_frequency`` is accepted but **should normally be left unset**: it
    is produced *by* the tokenizer, so using it as ground truth is circular and
    can preserve artifacts from an older parser snapshot.  ``axis_labels`` is
    likewise an explicit compatibility input, not an authoritative default: a
    mistaken label key must not teach the parser that the key is an ingredient.
    Names that cannot be ingredient names are rejected whatever source they
    arrive from.
    """

    keys: set[str] = set()
    guarded_keys: set[str] = set()

    def add(value: Any, *, guarded: bool = False) -> None:
        key = normalize_identity(str(value or ""))
        if key and not _IMPLAUSIBLE_NAME.search(key):
            keys.add(key)
            if guarded:
                guarded_keys.add(key)

    def rows(path: Path) -> Iterable[dict[str, Any]]:
        """Yield JSON objects, skipping lines that do not parse.

        A vocabulary is a lookup aid, not a contract check.  Failing here would
        stop an audit from *reporting* a malformed store, which is precisely
        when the report is needed.
        """

        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield value

    if knowledge_base and knowledge_base.is_file():
        for row in rows(knowledge_base):
            add(row.get("korean_name"))
            for alias in row.get("aliases") or ():
                add(alias)

    if catalog_frequency and catalog_frequency.is_file():
        for row in rows(catalog_frequency):
            add(row.get("token"))

    if axis_labels and axis_labels.is_file():
        for row in rows(axis_labels):
            add(row.get("ingredient_key"))

    if survey_config and survey_config.is_file():
        survey = yaml.safe_load(survey_config.read_text(encoding="utf-8")) or {}
        for group in ("avoid_groups", "safety_exclusions"):
            for entry in (survey.get(group) or {}).values():
                for name in entry.get("ingredients", ()):
                    add(name, guarded=True)

    if mfds_dictionary and mfds_dictionary.is_file():
        with mfds_dictionary.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                add(row.get("INGR_KOR_NAME"))
                for alias in (row.get("INGR_SYNONYM") or "").split(","):
                    add(alias)

    for name in extra:
        add(name)

    return IngredientVocabulary(
        keys=frozenset(keys),
        max_words=max_words,
        guarded_keys=frozenset(guarded_keys),
    )


def resolve_alias(
    token: str,
    known: Mapping[str, str],
    settings: Mapping[str, Any],
) -> str | None:
    """Map a catalog token onto a knowledge-base key.

    Falls back to the longest known prefix so that suffixed variants such as
    ``세라마이드엔피`` resolve to ``세라마이드``.
    """

    if token in known:
        return known[token]
    if not settings.get("suffix_fallback", True):
        return None
    minimum = int(settings.get("suffix_min_stem_length", 4))
    best: str | None = None
    for candidate, key in known.items():
        if len(candidate) < minimum or not token.startswith(candidate):
            continue
        if best is None or len(candidate) > len(best):
            best = candidate
    return known[best] if best else None


def _column_index(cell_ref: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_ref)
    if letters is None:
        return -1
    index = 0
    for char in letters.group(1):
        index = index * 26 + (ord(char) - 64)
    return index - 1


def _cell_text(cell: ET.Element, shared: Sequence[str]) -> str:
    value = cell.find(f"{SPREADSHEET_NS}v")
    if value is None or value.text is None:
        inline = cell.find(f"{SPREADSHEET_NS}is")
        if inline is None:
            return ""
        return "".join(node.text or "" for node in inline.iter(f"{SPREADSHEET_NS}t"))
    if cell.get("t") == "s" and value.text.isdigit():
        index = int(value.text)
        return shared[index] if index < len(shared) else ""
    return value.text


def parse_xlsx_rows(payload: bytes, sheet_index: int = 0) -> list[dict[int, str]]:
    """Read an xlsx worksheet into column-indexed rows without openpyxl.

    ``openpyxl`` is not a project dependency, and an xlsx file is a zip of XML,
    so the sheet is parsed directly.  Cells omitted by the writer are absent
    from the XML, hence the column index is taken from each cell's ``r``
    reference rather than from its position.
    """

    with zipfile.ZipFile(payload if isinstance(payload, Path) else _as_buffer(payload)) as book:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = [
                "".join(node.text or "" for node in item.iter(f"{SPREADSHEET_NS}t"))
                for item in root.iter(f"{SPREADSHEET_NS}si")
            ]
        sheets = sorted(
            name
            for name in book.namelist()
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)
        )
        if sheet_index >= len(sheets):
            raise ValueError(f"worksheet index {sheet_index} is out of range")
        sheet = ET.fromstring(book.read(sheets[sheet_index]))

    rows: list[dict[int, str]] = []
    for row in sheet.iter(f"{SPREADSHEET_NS}row"):
        cells: dict[int, str] = {}
        for cell in row.findall(f"{SPREADSHEET_NS}c"):
            reference = cell.get("r")
            if not reference:
                continue
            cells[_column_index(reference)] = _cell_text(cell, shared)
        if cells:
            rows.append(cells)
    return rows


def _as_buffer(payload: bytes):
    from io import BytesIO

    return BytesIO(payload)


# --------------------------------------------------------------------------
# IO layer
# --------------------------------------------------------------------------


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Read the ingredient-knowledge configuration."""

    target = path or (CONFIG_DIR / "ingredient_knowledge.yaml")
    return yaml.safe_load(target.read_text(encoding="utf-8"))


def _read_aihub(config: Mapping[str, Any], root: Path) -> list[dict[str, str]]:
    spec = config["sources"]["aihub_knowledge"]
    archive = root / spec["archive"]
    with zipfile.ZipFile(archive) as bundle:
        payload = bundle.read(spec["member"])
    rows = parse_xlsx_rows(payload, int(spec.get("sheet_index", 0)))
    columns = spec["columns"]
    marker = spec.get("header_marker", "한글명")
    records: list[dict[str, str]] = []
    for cells in rows:
        korean = cells.get(columns["korean_name"], "").strip()
        if not korean or korean == marker:
            continue
        records.append(
            {
                "korean_name": korean,
                "inci_name": cells.get(columns["inci_name"], "").strip(),
                "efficacy": cells.get(columns["efficacy"], "").strip(),
                "product_props": cells.get(columns["product_props"], "").strip(),
                "chemical_props": cells.get(columns["chemical_props"], "").strip(),
                "solubility": cells.get(columns["solubility"], "").strip(),
            }
        )
    return records


def _read_mfds_dictionary(
    config: Mapping[str, Any], root: Path
) -> tuple[set[str], dict[str, set[str]]]:
    spec = config["sources"]["mfds_dictionary"]
    columns = spec["columns"]
    names: set[str] = set()
    synonyms: dict[str, set[str]] = defaultdict(set)
    with (root / spec["path"]).open(encoding=spec.get("encoding", "utf-8-sig"), newline="") as handle:
        for row in csv.DictReader(handle):
            korean = (row.get(columns["korean_name"]) or "").strip()
            if not korean:
                continue
            key = normalize_name(korean)
            names.add(key)
            for alias in (row.get(columns["synonym"]) or "").split(","):
                alias_key = normalize_name(alias)
                if alias_key and alias_key != key:
                    synonyms[key].add(alias.strip())
    return names, synonyms


def _read_mfds_restricted(
    config: Mapping[str, Any], root: Path
) -> dict[str, RestrictionFlag]:
    spec = config["sources"]["mfds_restricted"]
    columns = spec["columns"]
    flags: dict[str, RestrictionFlag] = {}
    with (root / spec["path"]).open(encoding=spec.get("encoding", "utf-8-sig"), newline="") as handle:
        for row in csv.DictReader(handle):
            name = (row.get(columns["standard_name"]) or "").strip()
            if not name:
                continue
            key = normalize_name(name)
            if key in flags:
                continue
            flags[key] = RestrictionFlag(
                regulate_type=(row.get(columns["regulate_type"]) or "").strip(),
                limit_condition=(row.get(columns["limit_condition"]) or "").strip()[:200],
            )
    return flags


def _read_catalog_frequency(
    config: Mapping[str, Any],
    root: Path,
    vocabulary: IngredientVocabulary,
) -> tuple[Counter[str], dict[str, list[int]]]:
    spec = config["sources"]["catalog_articles"]
    settings = config.get("normalization", {})
    path = root / spec["path"]
    counts: Counter[str] = Counter()
    positions: dict[str, list[int]] = defaultdict(list)
    if not path.exists():
        logger.warning("catalog articles not found: {}", path)
        return counts, positions
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # concurrent append may leave a partial trailing line
        parsed = tokenize_ingredients_detailed(
            row.get(spec["field"]) or "", settings, vocabulary
        )
        tokens = parsed.tokens
        for index, token in enumerate(tokens, start=1):
            # Parentheses can distinguish MFDS identities.  Collapsing them here
            # conflates C6-12/C6-14/C6-20 variants and feeds a truncated token
            # back into labelling priorities.
            key = normalize_identity(token)
            counts[key] += 1
            positions[key].append(index)
    return counts, positions


def _atomic_write_text(path: Path, payload: str) -> None:
    """Replace one derived UTF-8 artifact only after its full payload is durable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def build(config: Mapping[str, Any] | None = None, root: Path | None = None) -> dict[str, Any]:
    """Merge every source and write the knowledge base plus a frequency report."""

    settings = dict(config or load_config())
    project_root = root or PROJECT_ROOT
    norm = settings.get("normalization", {})

    aihub = _read_aihub(settings, project_root)
    mfds_names, mfds_synonyms = _read_mfds_dictionary(settings, project_root)
    restricted = _read_mfds_restricted(settings, project_root)
    mfds_spec = settings["sources"]["mfds_dictionary"]
    vocabulary = build_vocabulary(
        survey_config=project_root / "config" / "survey.yaml",
        mfds_dictionary=project_root / mfds_spec["path"],
        extra=(record["korean_name"] for record in aihub),
        max_words=int(norm.get("max_words_per_name", 4)),
    )
    counts, positions = _read_catalog_frequency(settings, project_root, vocabulary)
    logger.info(
        "sources loaded: aihub={} mfds={} restricted={} catalog_tokens={}",
        len(aihub),
        len(mfds_names),
        len(restricted),
        len(counts),
    )

    known: dict[str, str] = {}
    for record in aihub:
        known.setdefault(normalize_name(record["korean_name"]), normalize_name(record["korean_name"]))

    entries: list[IngredientKnowledge] = []
    seen: set[str] = set()
    for record in aihub:
        key = normalize_name(record["korean_name"])
        if key in seen:
            continue
        seen.add(key)
        occurrences = counts.get(key, 0)
        where = positions.get(key, [])
        entries.append(
            IngredientKnowledge(
                ingredient_key=key,
                korean_name=record["korean_name"],
                inci_name=record["inci_name"],
                aliases=tuple(sorted(mfds_synonyms.get(key, set()))),
                efficacy_raw=record["efficacy"],
                product_props_raw=record["product_props"],
                chemical_props_raw=record["chemical_props"],
                solubility_raw=record["solubility"],
                in_mfds_dictionary=key in mfds_names,
                restriction=restricted.get(key),
                catalog_product_count=occurrences,
                catalog_mean_position=(sum(where) / len(where)) if where else None,
                has_efficacy_text=bool(record["efficacy"].strip()),
            )
        )

    out_kb = project_root / settings["output"]["knowledge_base"]
    ordered = sorted(entries, key=lambda e: (-e.catalog_product_count, e.ingredient_key))
    _atomic_write_text(
        out_kb,
        "".join(entry.model_dump_json() + "\n" for entry in ordered),
    )

    # Catalog tokens with no knowledge-base entry: the labelling coverage gap.
    unmatched: list[dict[str, Any]] = []
    for key, occurrences in counts.most_common():
        if resolve_alias(key, known, norm) is not None:
            continue
        unmatched.append(
            {
                "token": key,
                "product_count": occurrences,
                "in_mfds_dictionary": key in mfds_names,
            }
        )
    out_freq = project_root / settings["output"]["frequency_report"]
    _atomic_write_text(
        out_freq,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in unmatched),
    )

    total_occurrences = sum(counts.values())
    matched_occurrences = total_occurrences - sum(r["product_count"] for r in unmatched)
    summary = {
        "knowledge_entries": len(ordered),
        "with_efficacy_text": sum(1 for e in ordered if e.has_efficacy_text),
        "seen_in_catalog": sum(1 for e in ordered if e.catalog_product_count > 0),
        "restricted_entries": sum(1 for e in ordered if e.restriction is not None),
        "catalog_unique_tokens": len(counts),
        "catalog_unmatched_tokens": len(unmatched),
        "occurrence_coverage_pct": round(
            (matched_occurrences / total_occurrences * 100) if total_occurrences else 0.0, 2
        ),
        "knowledge_base_path": str(out_kb.relative_to(project_root)),
        "frequency_report_path": str(out_freq.relative_to(project_root)),
    }
    logger.info("ingredient knowledge base written: {}", summary)
    return summary
