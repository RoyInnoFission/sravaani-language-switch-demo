"""Release tests that run without downloading any assets."""

import json, os, unittest
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import prepare_tdt15 as setup


class TdtRelease(unittest.TestCase):
    def test_profiles(self):
        profiles = json.loads(
            (setup.ROOT / "tdt15/number_profiles.json").read_text("utf8")
        )
        self.assertEqual(set(profiles), {"bn", "hi", "en"})
        for p in profiles.values():
            self.assertEqual(len(set(p["words"])), 101)
            self.assertTrue(all(p["words"][1:]))

    def test_selection_and_rollback(self):
        with (
            TemporaryDirectory() as d,
            patch.object(setup, "ROOT", Path(d)),
            patch.dict(os.environ, SRAVAANI_VERSION="auto"),
        ):
            self.assertFalse(setup.use_tdt())
            (Path(d) / "models/sravaani15").mkdir(parents=True)
            self.assertTrue(setup.use_tdt())
            with self.assertRaises(RuntimeError):
                setup.ensure("sravaani15")
            os.environ["SRAVAANI_VERSION"] = "1.0"
            self.assertFalse(setup.use_tdt())

    def test_page_modes(self):
        from tdt15 import mic

        with (
            TemporaryDirectory() as d,
            patch.object(mic, "ROOT", Path(d)),
            patch.object(mic.ls, "PLAYER", None),
            patch.dict(
                os.environ, SRAVAANI_CLASSIC_MIC="on", SRAVAANI_ADAPTIVE_CALLER="on"
            ),
        ):
            for research in (True, False):
                with patch.object(mic, "USE_REUSE", research):
                    mic.page(19000)
                    html = mic.ls.PLAYER.read_text("utf8")
                    self.assertEqual("/api/enhance" in html, research)
                    self.assertIn("X-Task", html)
                    self.assertIn("One number", html)
                    self.assertNotIn("/api/reference", html)
