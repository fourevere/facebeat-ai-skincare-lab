"""Tests for stable src-layout path discovery."""

from pathlib import Path

from cosmetic.common.paths import CONFIG_FILE, PROJECT_ROOT, RAW_SAMPLES_DIR


def test_project_root_and_paths() -> None:
    expected_root = Path(__file__).resolve().parents[1]
    assert PROJECT_ROOT == expected_root
    assert CONFIG_FILE == expected_root / "config" / "config.yaml"
    assert RAW_SAMPLES_DIR == expected_root / "data" / "raw" / "_samples"

