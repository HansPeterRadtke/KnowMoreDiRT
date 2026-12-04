# Optional original PDF claim-and-qualification context bundle

The read-only `scripts/raspi_verified_original_pdf_bundle.py` command
combines two distinct questions about one already approved, acquired
publisher PDF. One question may locate a reported result; the second may
locate its experimental population, assumptions, negation, limitations,
or other governing qualification. This is a source-navigation step,
not a new corpus-wide semantic search or an automatic answer verifier.

For example, on Raspi, choose an exact catalogued relative PDF path and
an existing private search-audit directory:

```sh
python3 -B scripts/raspi_verified_original_pdf_bundle.py \
  --original-path 'EXACT_APPROVED_RELATIVE_PDF.pdf' \
  --query 'What improvement is reported and how is it measured?' \
  --query 'What assumptions, limitations and comparison conditions apply?' \
  --top 3 --neighbor-radius 1 --page-budget 18 \
  --separate-probable-references \
  --output /data/var/knowmoredirt/knowledge-library/search-audit/EXISTING_PRIVATE_DIR/result.json
```

Use the shared resource broker before substantial or concurrent searches.
Both searches use the existing full-extracted-original lexical reader,
not generated summaries or a new model. Each query retains its own
ranking and source evidence. When probable bibliography separation is
explicitly enabled, the unfiltered original reader results are also
retained, and page anchors refer to ranks within the primary result list.
The existing original reader's physical-page proof is required for every
expanded center; unverified hits are not silently promoted.

The helper reopens the original physical PDF, checks every anchor's
layout digest and exact whitespace-normalized position, expands at most
one page each side, and deduplicates overlapping page contexts. Repeated
page reads must agree. Distinct center pages take priority over neighbors;
a return budget too small for all verified centers is rejected. Neighbor
omissions, unavailable pages, and queries without verified centers are
explicit. Page text is not clipped to conceal missing qualifiers. The
physical pages remain separate rather than being spliced into a quote.

Complete-page layout and alternate text now fail closed on Unicode
replacement characters and invalid non-layout control glyphs, including
a single damaged glyph. A damaged center cannot supply complete textual
context; a damaged neighbor remains an explicit unavailable page with
its physical number and extraction digest. A clean layout remains usable
if only the alternate reading order fails. The verified bundle and
reading-order window validators also refuse a stale or injected damaged
text body even when its digest is internally consistent. This conservative
policy does not establish that all remaining glyphs or formulas are correct,
and may withhold a page that deliberately prints a replacement character.
Use original visual inspection for the affected content. Native indexing,
metadata navigation and ordinary original-file search are unchanged.

For multi-column documents, `--include-reading-order` optionally retains
a separate Poppler default-reading-order extraction of each returned
usable layout page. It rechecks the same physical page and layout digest
before adding the alternate projection, never substitutes alternate
offsets for the original anchor, and reports unavailable alternate pages.
The collective original/derivative/native revision check follows all
alternate reads. Default layout-only behavior is unchanged. This option
adds up to eighteen single-page rechecks, each using the existing bounded
extractor, so its I/O and context cost are higher. An alternate reading
order is not visual correctness or claim-entailment proof.

The operation is bounded to two queries, at most three primary results
per query, six center context calls and eighteen returned distinct
physical pages. The explicit return-page budget does not reduce the
underlying neighbor extraction bound. Each page uses the existing
18,000-character layout display limit, including its documented
horizontal-padding-only compaction. Alternate complete text uses the same
character limit. The original size limit defaults to
the existing 64 MiB streamed hash bound; `--max-original-mib` is an
explicit existing-reader opt-in, not permission to increase the derived
FTS memory bound. There are no new persistent indexes or service changes.

Before the output is written, the complete approved original and current
derivative, native FileDB identity, catalog and acquisition ledger are
checked again. Any observed revision or digest mismatch refuses the
bundle. This is not an immutable cross-store transaction; concurrent
changes can still cause refusal. Physical extraction does not establish
visual correctness of figures or tables, semantic entailment, factual
truth or permission to redistribute publisher text. Output is a new
private mode-0600 JSON receipt; existing evidence, original files,
workers, and default search behavior are unchanged.

Run the focused synthetic regression suite without model access:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests/filesystem_database \
  python3 -B -m unittest test_verified_original_pdf_bundle -v
```

The tests exercise the real local FTS and SQLite source identities with
synthetic physical-page fixtures, including duplicate anchors, budget
limits, unavailable text, mismatched source revisions, and changed
physical-page proof. Actual approved-source acceptance remains private
in the project's evidence store; do not commit source excerpts or
private acquisition receipts. No held-out answer-accuracy or
equal-compute superiority claim is made by this operator.
