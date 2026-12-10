"""Tests for scripts/ingest.py user-facing error and success reporting."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

import scripts.ingest as ingest
from app.errors import KnowledgeBaseError
from app.models import IndexMetadata


METADATA = IndexMetadata(
    kb_version="abcdef1234567890",
    embedding_model="stub-embedder",
    embedding_dimension=4,
    chunk_count=7,
    doc_hashes={"01_leave": "hash"},
    created_at="2026-01-01T00:00:00+00:00",
)


class IngestScriptTests(unittest.TestCase):
    def test_missing_documents_prints_safe_error_and_returns_1(self) -> None:
        created = []

        class FailingPipeline:
            def __init__(self, settings=None) -> None:
                self.closed = False
                created.append(self)

            def ensure_ready(self, force_rebuild: bool = False) -> IndexMetadata:
                raise KnowledgeBaseError(
                    "No non-empty Markdown documents found in /srv/private/policies",
                    user_message="No policy documents are available yet. Please contact the administrator.",
                )

            def close(self) -> None:
                self.closed = True

        with (
            patch.object(ingest, "load_settings", return_value=object()),
            patch.object(ingest, "RAGPipeline", FailingPipeline),
            patch.object(sys, "argv", ["ingest.py"]),
            patch("builtins.print") as mock_print,
        ):
            code = ingest.main()

        printed = " ".join(str(call.args[0]) for call in mock_print.call_args_list)
        self.assertEqual(code, 1)
        self.assertIn("No policy documents are available yet.", printed)
        self.assertIn("Details:", printed)
        self.assertTrue(created[0].closed)

    def test_success_prints_index_summary_and_closes(self) -> None:
        created = []

        class WorkingPipeline:
            def __init__(self, settings=None) -> None:
                self.closed = False
                self.force_rebuild = None
                created.append(self)

            def ensure_ready(self, force_rebuild: bool = False) -> IndexMetadata:
                self.force_rebuild = force_rebuild
                return METADATA

            def close(self) -> None:
                self.closed = True

        with (
            patch.object(ingest, "load_settings", return_value=object()),
            patch.object(ingest, "RAGPipeline", WorkingPipeline),
            patch.object(sys, "argv", ["ingest.py", "--force"]),
            patch("builtins.print") as mock_print,
        ):
            code = ingest.main()

        printed = " ".join(str(call.args[0]) for call in mock_print.call_args_list)
        self.assertEqual(code, 0)
        self.assertIn("Index ready: documents=1, chunks=7", printed)
        self.assertIn("model=stub-embedder (4d)", printed)
        self.assertTrue(created[0].force_rebuild)
        self.assertTrue(created[0].closed)


if __name__ == "__main__":
    unittest.main()
