"""Compatibility wrapper for the canonical Olive Young crawl command.

Use ``python -m cosmetic.cli crawl --help`` for the maintained interface.  This
file keeps older local invocations working without duplicating crawler logic.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from cosmetic.cli import app


def main(argv: Sequence[str] | None = None) -> None:
    """Forward arguments while fixing the only approved source explicitly."""

    forwarded = list(sys.argv[1:] if argv is None else argv)
    app(args=["crawl", "oliveyoung", *forwarded], prog_name="crawl-oliveyoung")


if __name__ == "__main__":
    main()
