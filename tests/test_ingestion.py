"""Tests for Markdown loading, section extraction, chunking, and KB versioning."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.ingestion.chunker import chunk_documents
from app.ingestion.kb_version import compute_kb_fingerprint, normalize_for_quote_check, scan_markdown_hashes
from app.ingestion.markdown_loader import load_markdown_directory, parse_markdown_document


SAMPLE_POLICY = """# Business Travel Policy

Employees travelling on company business must follow these rules.

## 1. Purpose
This policy governs domestic and international work travel.

## 4. Accommodation
Domestic hotels: maximum **NGN 80,000 per night**.

### 4.1 Exceptions
Exceptions require written approval from Finance.

```markdown
## 99. Not a real heading inside code block
```

## 5. Meals
Daily meal allowance is NGN 15,000.
"""


class IngestionTests(unittest.TestCase):
    def test_parse_preserves_top_level_sections_and_ignores_code_fence(self) -> None:
        doc = parse_markdown_document("04_business_travel_policy", SAMPLE_POLICY)
        self.assertEqual(doc.doc_id, "04_business_travel_policy")
        self.assertEqual(doc.title, "Business Travel Policy")

        section_nums = [s.section_number for s in doc.sections]
        self.assertEqual(section_nums, ["0", "1", "4", "5"])

        sec4 = next(s for s in doc.sections if s.section_number == "4")
        self.assertIn("NGN 80,000 per night", sec4.content)
        self.assertIn("Exceptions require written approval", sec4.content)
        self.assertNotIn("99", section_nums)

    def test_chunk_documents_preserves_raw_text_and_metadata(self) -> None:
        doc = parse_markdown_document("04_business_travel_policy", SAMPLE_POLICY)
        chunks = chunk_documents([doc], chunk_size=120, chunk_overlap=25)
        self.assertGreaterEqual(len(chunks), 4)
        self.assertTrue(all(c.doc_id == "04_business_travel_policy" for c in chunks))
        sec4_chunks = [c for c in chunks if c.section == "4"]
        self.assertTrue(any("NGN 80,000 per night" in c.raw_text for c in sec4_chunks))
        self.assertTrue(all("Exceptions require written approval" in c.parent_section_text for c in sec4_chunks))

    def test_kb_fingerprint_changes_when_document_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "01_leave.md").write_text("# Leave\n\n## 1. Days\n20 days.", encoding="utf-8")
            (d / "empty.md").write_text("   \n", encoding="utf-8")

            docs = load_markdown_directory(d)
            self.assertEqual(len(docs), 1)

            hashes_v1 = scan_markdown_hashes(d)
            fp_v1 = compute_kb_fingerprint(hashes_v1)

            (d / "01_leave.md").write_text("# Leave\n\n## 1. Days\n25 days.", encoding="utf-8")
            hashes_v2 = scan_markdown_hashes(d)
            fp_v2 = compute_kb_fingerprint(hashes_v2)

            self.assertNotEqual(fp_v1, fp_v2)

    def test_normalize_for_quote_check_strips_markdown(self) -> None:
        a = "Domestic hotels: maximum **NGN 80,000 per night**."
        b = "Domestic hotels: maximum NGN 80,000   per night."
        self.assertEqual(normalize_for_quote_check(a), normalize_for_quote_check(b))

    def test_bold_numbered_heading_and_chunk_offsets_remain_inside_section(self) -> None:
        md = (
            "# Policy Manual\n\n"
            "## **4. Accommodation**\n"
            "First sentence is long enough to force splitting across chunks.\n"
            "Second sentence continues the same paragraph across a line break. "
            "Third sentence finishes the accommodation rule cleanly.\n\n"
            "## 5. Meals\n"
            "Third sentence finishes the accommodation rule cleanly.\n"
        )
        doc = parse_markdown_document("04_travel", md)
        sec_nums = [s.section_number for s in doc.sections]
        self.assertEqual(sec_nums, ["4", "5"])

        chunks = chunk_documents([doc], chunk_size=110, chunk_overlap=20)
        sec4 = next(s for s in doc.sections if s.section_number == "4")
        for ch in [c for c in chunks if c.section == "4"]:
            self.assertGreaterEqual(ch.start_char, sec4.start_char)
            self.assertLessEqual(ch.end_char, sec4.end_char)
            self.assertTrue(doc.raw_text[ch.start_char : ch.end_char].strip())


if __name__ == "__main__":
    unittest.main()
