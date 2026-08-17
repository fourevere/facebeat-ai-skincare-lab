"""Tiny standard-library compatibility helpers for Jetson Python 3.10."""

from __future__ import annotations

try:
    from enum import StrEnum as StrEnum
except ImportError:  # pragma: no cover - exercised on the Jetson Python 3.10 runtime.
    from enum import Enum

    class StrEnum(str, Enum):
        """Python 3.10 equivalent for this project's explicit string enums."""

        def __str__(self) -> str:
            return str(self.value)
