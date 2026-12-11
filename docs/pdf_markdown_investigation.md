# PDF-to-Markdown investigation

## Scope

Four source PDFs were compared with their matching Markdown conversions. The sources are private
contract documents, so they are referred to by neutral labels here:

| Label | Document type | Pages |
|---|---|---|
| A | Learner enrolment agreement | 61 |
| B | Enrolment agreement | 6 |
| C | Summary of terms | 6 |
| D | Frequently asked questions | 6 |

This is an implementation investigation, not a claim that the application reads PDF files.
The application still discovers only top-level `*.md` files.

## Method

1. Read PDF page counts with `pdfinfo`.
2. Extract layout-preserving text with `pdftotext -layout`.
3. Normalise both sides to lowercase alphanumeric word sequences.
4. Compare word counts and sequence similarity with `difflib.SequenceMatcher`.
5. Inspect Markdown heading structure for conversion artefacts.
6. Check PDF paragraphs whose first eight normalised words do not appear in the Markdown.

Reproduction commands:

```bash
for f in /path/to/source/*.pdf; do
  pdftotext -layout "$f" "/tmp/$(basename "$f" .pdf).txt"
done
```

The comparison script used for this report is not committed because it depends on local,
private source files and the `pdftotext` binary.

## Results

| Document | Pages | PDF words | Markdown words | Similarity | Numeric-only Markdown headings | Repeated running-header lines |
|---|---:|---:|---:|---:|---:|---:|
| A (enrolment agreement) | 61 | 20,612 | 20,602 | 0.992 | 60 | 60 |
| B (enrolment agreement) | 6 | 2,129 | 2,127 | 0.997 | 6 | 0 |
| C (summary of terms) | 6 | 2,926 | 2,919 | 0.828 | 6 | 0 |
| D (FAQ) | 6 | 1,802 | 1,806 | 0.999 | 0 | 0 |

### What was preserved

- Ordinary narrative clauses, definitions, FAQ answers, and enumerations survived with
  near-identical word counts.
- Differences in the "PDF-only" word lists were dominated by page numbers, list markers, and
  spacing artefacts, not missing clauses.
- The FAQ conversion was effectively text-equivalent (0.999 similarity, no missing paragraph
  probes).

### What degraded

- **Tables and multi-column layouts.** Document C (summary of terms) has the lowest similarity
  (0.828). Its two-column key-term table becomes many small headings and fragments; the
  first-eight-word probe misses table rows such as `Key Term / What the Agreement Says /
  Reference`.
- **Pagination artefacts.** Document A contains 60 numeric-only headings and 60 occurrences of the
  same running header: an all-caps organisation/document reference string (omitted here) repeated
  on every page. Both are conversion artefacts, not document sections.
- **Signature/check-box blocks and programme tables.** Form-like rows with `☐ Yes / ☐ No` and
  `[●]` placeholders become detached fragments.
- **Structural inference.** All-caps party names, `BETWEEN`, `AND`, and table cell text can be
  interpreted as headings. The loader therefore produces more sections than the legal document's
  actual clause hierarchy.

## Parser hardening applied

The Markdown loader now:

- ignores headings whose entire text is a page number (`1`, `2`, `42`);
- ignores unnumbered headings repeated at least three times, which removes page running headers;
- keeps numbered headings and real section titles.

This removes pagination noise without rewriting source text. It does **not** reconstruct tables or
repair a broken conversion. Repeated legitimate headings that occur three or more times would also
be suppressed; that trade-off is intentional for PDF-converted documents and should be reviewed if
the source collection contains genuinely repeated section titles.

## Attribution of failures

| Stage | Finding |
|---|---|
| PDF extraction | `pdftotext -layout` preserves narrative text but loses table structure and form semantics. |
| Markdown conversion | The primary quality loss. Table rows, check boxes, and multi-column blocks become fragments. |
| Parser | Page-number and running-header noise is now suppressed. Table fragments and all-caps lines remain ambiguous. |
| Chunking | Small table fragments can be separated from their headers, so a retrieved chunk may lack the row label needed to interpret it. |
| Retrieval | No evidence of a retrieval-specific PDF failure was found; the main risk is that malformed chunks do not contain a coherent answer. |
| Generation | Generation is only as good as the retrieved fragment. No PDF-specific generation behaviour exists. |

## Format-support conclusion

The application does not support PDF ingestion. A PDF must be converted to Markdown outside the
application before it can be indexed. For the four documents above, narrative content survives
conversion, but tabular and form-like content is not reliably usable. If PDF input becomes a hard
requirement, the correct next step is a dedicated extraction stage with table detection and
conversion validation, not simply accepting raw `pdftotext` output as Markdown.
