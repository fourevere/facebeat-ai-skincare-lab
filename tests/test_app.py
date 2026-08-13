from __future__ import annotations

import os
import tempfile
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path


TEST_DIR = tempfile.TemporaryDirectory()
os.environ["PET_DB_PATH"] = str(Path(TEST_DIR.name) / "pet.sqlite3")
os.environ["FACE_MODEL_DEVICE"] = "cpu"

import app  # noqa: E402


class AssetAndIdParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.assets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.append(str(values["id"]))
        if tag == "link" and values.get("href"):
            self.assets.append(str(values["href"]))
        if tag == "script" and values.get("src"):
            self.assets.append(str(values["src"]))


class LumiAppTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.app.test_client()

    def test_health_and_model_status(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json["face_expression_model"]["exists"])
        status = self.client.get("/api/face-yoga/status")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(
            set(status.json["classes"]),
            {"neutral", "lip_pucker", "big_o", "brow_raise", "cheek_lift", "other"},
        )

    def test_html_ids_and_assets(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        parser = AssetAndIdParser()
        parser.feed(response.get_data(as_text=True))
        duplicates = [key for key, count in Counter(parser.ids).items() if count > 1]
        self.assertEqual(duplicates, [])
        for asset in parser.assets:
            with self.subTest(asset=asset):
                response = self.client.get(asset)
                self.assertEqual(response.status_code, 200)
                response.close()

    def test_pet_hatch_and_raid_rewards(self) -> None:
        for key in ("cleanse", "sunscreen", "moisturize"):
            response = self.client.post("/api/pet/checkin", json={"key": key})
            self.assertEqual(response.status_code, 200)
        result = self.client.post(
            "/api/pet/yoga-complete",
            json={"score": 1234, "actions": 8, "victory": True},
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["stage"], "pet")
        self.assertEqual(result.json["best_score"], 1234)
        self.assertGreater(result.json["reward"]["xp"], 0)
        self.assertIn("boss_slayer", result.json["achievements"])


if __name__ == "__main__":
    unittest.main()
