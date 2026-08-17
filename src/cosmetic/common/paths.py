"""Canonical project paths with no import-time filesystem mutations."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]

CONFIG_DIR: Path = PROJECT_ROOT / "config"
CONFIG_FILE: Path = CONFIG_DIR / "config.yaml"
OLIVEYOUNG_CONFIG_FILE: Path = CONFIG_DIR / "oliveyoung.yaml"
GITHUB_DIR: Path = PROJECT_ROOT / "github"

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RAW_OLIVEYOUNG_DIR: Path = RAW_DATA_DIR / "oliveyoung"
RAW_HWAHAE_DIR: Path = RAW_DATA_DIR / "hwahae"
RAW_SAMPLES_DIR: Path = RAW_DATA_DIR / "_samples"
INTERIM_DATA_DIR: Path = DATA_DIR / "interim"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SRC_DIR: Path = PROJECT_ROOT / "src"
PACKAGE_DIR: Path = SRC_DIR / "cosmetic"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
TESTS_DIR: Path = PROJECT_ROOT / "tests"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

ALL_PROJECT_DIRS: tuple[Path, ...] = (
    CONFIG_DIR,
    RAW_OLIVEYOUNG_DIR,
    RAW_HWAHAE_DIR,
    RAW_SAMPLES_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    NOTEBOOKS_DIR,
    SCRIPTS_DIR,
    TESTS_DIR,
    OUTPUTS_DIR,
    DOCS_DIR,
)


def ensure_project_directories() -> tuple[Path, ...]:
    """Create known project directories and return them in deterministic order."""

    for directory in ALL_PROJECT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
    return ALL_PROJECT_DIRS
