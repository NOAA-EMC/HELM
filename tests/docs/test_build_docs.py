"""Check that staged guides are refreshed and rewritten safely."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import build_docs  # noqa: E402


class GuideStaging(unittest.TestCase):
    def test_rewrite_skips_code_fences_images_and_missing_targets(self):
        source = build_docs.ROOT / "libs" / "axis" / "README.md"
        text = "\n".join(
            [
                "See [AXIS](README.md).",
                "![logo](assets/logo.png)",
                "[![Badge](https://img.shields.io/badge/x)](README.md)",
                "```",
                "[inside](README.md)",
                "```",
                "Missing [link](does-not-exist.txt).",
            ]
        )

        rewritten = build_docs.rewrite_guide_links(text, source)

        self.assertIn("https://github.com/NOAA-EMC/HELM/blob/develop/libs/axis/README.md", rewritten)
        self.assertIn("![logo](assets/logo.png)", rewritten)
        self.assertIn("[inside](README.md)", rewritten)
        self.assertIn("Missing link.", rewritten)
        self.assertNotIn("[link](", rewritten)

    def test_stage_guides_removes_stale_files(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            stale = target / "axis" / "stale.md"
            stale.parent.mkdir(parents=True)
            stale.write_text("stale", encoding="utf-8")

            build_docs.stage_guides(target, root=build_docs.ROOT)

            self.assertFalse(stale.exists())
            self.assertTrue((target / "axis" / "index.md").is_file())
            self.assertTrue((target / "amio" / "index.md").is_file())


if __name__ == "__main__":
    unittest.main()
