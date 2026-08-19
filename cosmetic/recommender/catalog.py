"""Small request-time product model restored from the frozen SQLite catalog."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cosmetic.settings import AXIS_KEYS


def position_weight(index: int, bands: Sequence[Mapping[str, Any]]) -> float:
    for band in bands:
        limit = band.get("max_index")
        if limit is None or index <= int(limit):
            return float(band["weight"])
    return 0.0


@dataclass(frozen=True, slots=True)
class Product:
    product_id: str
    name: str
    brand: str
    category: str
    price: int | None
    url: str
    axes: tuple[float, ...]
    ingredient_keys: frozenset[str]
    labeled_ratio: float
    notable: tuple[tuple[str, int, tuple[float, ...]], ...]
    ingredient_parse_complete: bool = True
    ingredient_parse_warnings: tuple[str, ...] = ()
    unresolved_ingredient_fragments: tuple[str, ...] = ()

    def score(self, weights: Mapping[str, float]) -> float:
        return sum(
            value * weights.get(axis, 0.0)
            for axis, value in zip(AXIS_KEYS, self.axes)
        )


def category_group(category: str, config: Mapping[str, Any]) -> str | None:
    for group, members in config["output"]["category_groups"].items():
        if category in members:
            return group
    return None
