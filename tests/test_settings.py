"""Tests for configuration loading and validation."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from config.settings import load_settings


class SettingsTests(unittest.TestCase):
    def test_load_settings_defaults_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text(
                "PORT=9001\nEMBEDDING_MODEL=all-MiniLM-L6-v2\nCHUNK_SIZE_CHARS=500\nCHUNK_OVERLAP_CHARS=100\n",
                encoding="utf-8",
            )
            saved = os.environ.copy()
            try:
                for key in ("PORT", "EMBEDDING_MODEL", "CHUNK_SIZE_CHARS", "CHUNK_OVERLAP_CHARS"):
                    os.environ.pop(key, None)
                settings = load_settings(project_root=root)
                self.assertEqual(settings.port, 9001)
                self.assertEqual(settings.embedding_model, "all-MiniLM-L6-v2")
                self.assertEqual(settings.chunk_size_chars, 500)
                self.assertEqual(settings.chunk_overlap_chars, 100)
                self.assertEqual(settings.documents_dir, (root / "policies").resolve())
            finally:
                os.environ.clear()
                os.environ.update(saved)

    def test_invalid_chunk_overlap_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            saved = os.environ.copy()
            try:
                os.environ["CHUNK_SIZE_CHARS"] = "100"
                os.environ["CHUNK_OVERLAP_CHARS"] = "100"
                with self.assertRaises(ValueError):
                    load_settings(project_root=root)
            finally:
                os.environ.clear()
                os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()
