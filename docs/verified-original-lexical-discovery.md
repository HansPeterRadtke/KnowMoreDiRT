# Source-verified, read-only lexical discovery over current native summaries

This is an **optional complementary search** for the existing offline
Knowledge Library. It does not replace the native semantic search, original
folder/grep access or verified source-passage inspection.

An original may be genuinely relevant to a plain-language question but absent
from the semantic reader's first five matches. This tool searches the titles
and generated summary roots already in the canonical KnowMoreDiRT FileDB,
using a temporary in-memory SQLite FTS5 index. For **each returned candidate**,
it then independently checks its approved original-file bytes, the derived
text bytes and its complete native summary/embedding tree. A generated summary
is a *discovery hint*, never evidence that the scientific claim is true.

The tool never writes to the original files, approved acquisition ledger,
source map, canonical native database, existing summaries or embedding vectors.
It does not download anything, use a language model, create a persistent
second index or change the running indexing workers.

## One-shot use on Raspi

Run in /data/src/github/KnowMoreDiRT with a fresh private output filename:

~~~bash
umask 077
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. nice -n 10 python3 \
  scripts/raspi_source_verified_summary_discovery.py \
  'How can an agent recover from malicious instructions in a tool result?' \
  --top 5 \
  --private-output \
  /data/var/knowmoredirt/knowledge-library/search-audit/UNIQUE-DISCOVERY.json
~~~

A requested publisher edition is a **hard source boundary**. For example,
add the following argument when only the archived Blender four-point-five
manual is permitted:

~~~bash
--publisher-url-prefix 'https://docs.blender.org/manual/en/4.5/'
~~~

This is an exact HTTPS URL **directory** prefix, including the final slash.
It is compared to the canonical source-map publisher URL before generated
summary ranking, and checked again after each returned original has been
physically verified. A wrong or unavailable edition returns **zero** matches
instead of silently substituting a paper from another release or website.
The filter reuses the repository's established exact publisher-archive URL
validation rules, including rejection of encoded path escapes and URL ports.
For **actual passages from archived HTML manuals**, use the existing
source-verified article search instead:
`raspi_publisher_html_article_discovery.py`, documented in
`docs/publisher_html_article_discovery.md`. It indexes the full verified
original article, whereas this summary-only tool returns document-discovery
candidates. The scope does not navigate to the URL or download anything. It is not a
semantic filter on dates or versions inferred from the query alone: callers
must explicitly supply the needed publisher release. A source absent from
the archive is not evidence that it does not exist publicly.

Unicode-only tokenization can be selected with --unicode61; the default is
Porter stemming. Query text is passed as data to a bounded, escaped FTS
expression, not as raw SQL. At most five independently verified original
candidates are returned. New reports are private and never overwrite an
existing receipt.

The output reports the original path, full publisher and extracted-text SHA,
native summary metadata SHA, the source-tree verification count and the
lexical rank among currently completed native summary roots. It labels
scores as sorting values, **not confidence**. It never presents generated
summary prose as source-backed quotations or automatic factual answers.
To cite a claim, open the actual original or run an independently verified
source passage search with relevant governing context.

Only originals with **currently completed recursive summary roots** enter
the ephemeral ranking. With a publisher-directory restriction, the initial
in-memory index contains only matching stored publisher URLs; the returned
originals are checked against that same restriction again. An unscoped query
may otherwise surface *different archived versions* of an apparently identical
manual page, so do not use an unscoped result as an answer to a version-specific
question. Neither text similarity nor successful original-byte validation
alone establishes that the **right version** was selected. In-progress or unindexed originals may still contain
a good answer and will not appear here. The rest of the library remains
accessible through ordinary folder/grep and other permitted search methods.
The source/derived/native metadata of all candidate roots is revision
cross-checked; complete physical source+derived SHA and source/embedding
verification is performed **only for returned candidates**, not every
document scanned for words. A candidate that fails those checks is dropped.
Neither a missing result nor a low rank means that a source lacks the
information.

The optional summary-word discovery now uses bounded **query-only**
connections to the original source-map and native FileDB (twenty seconds
and one hundred twenty seconds respectively), and closes both connections
explicitly even after errors. The old default five-second SQLite reader
wait was too short for an occasional legitimate native summary commit.
A real disposable SQLite exclusive writer held longer than six seconds;
the read-only search connection resumed and read the correct original row.
A separately deliberately unending exclusive lock failed closed under a
test-only one-second bound. Neither test changes the live native databases,
restarts a worker, alters SQLite journal mode or proves a shared atomic
source revision. A real publisher-URL-scoped OWASP source lookup on the live
Raspi FileDB also retrieved the current original with complete source and
native graph SHA verification, with no writer or model request. The tested
isolated-lock result does not imply every possible production lock will
clear inside the wait bound.

### Exact reviewed generated-root text withholding

The adjacent native FileDB's private `summary-claim-exclusions.json` is
also applied to this optional lexical channel. The registry and its
protected original-review evidence are validated before ranking. Only a
matching original path, publisher SHA, derivative SHA, native
representation ID and generated root text SHA causes that root's text to
be withheld from the in-memory full-text index. A reviewed child alone
does not exclude a different root. A newly revised root with a different
digest is not hidden by a stale review. The original filename remains a
navigation candidate; an original-body search remains independently
available.

A returned title-only candidate identifies its ranking scope and attaches
the previously source-reviewed correction, rechecking the native
representation and its exact original identity. That correction is not
a fresh source-page quote, model answer or reproduction. Other roots
retain their normal lexical ranking inputs. Every accepted root's exact
native identity, original/derivative revision and acquisition receipt
are rechecked before return, and a changed or malformed review registry
fails closed. See `reviewed_root_texts_withheld_before_lexical_ranking`
in coverage, and `reviewed_root_text_withheld_title_only` on each
returned candidate.

This check is point-in-time. It does not pin an immutable cross-database
generation against another writer acting after verification. As with any
search over summaries, a relevant-looking result can be misleading, so read
and evaluate the actual original before relying on a claim.

## Evidence and limits

On November twenty-sixth, a three-question set was frozen before testing,
covering RecoverAgent, T1-Bench and multi-turn table-reasoning research.
Among those three **known supporting originals**, the installed native
semantic search returned one within five. A separate in-memory experiment
over the approximately ten thousand currently completed summary roots
placed all three known originals first using either Unicode or Porter
matching. The guarded, source-verified tool was then run on those same
frozen questions and also returned the three known originals first,
with the selected original bytes and native summary trees checked.

This is **not a general accuracy comparison**: three known positives are
not an unbiased sample of user searches, the lexical candidate population
excludes originals with incomplete summaries, and other retrieved papers
were not exhaustively relevance-labeled. There are no quality or latency
superiority claims. Before any automated/default ranking replacement,
evaluate broad independent queries and negative controls across all
document categories, source-version changes, latency and memory use.

The frozen private comparisons, source-hash checks and one-shot retrieval
receipts are kept under the existing restricted Raspi
/data/var/knowmoredirt/knowledge-library/search-audit tree. Do not commit
private original papers, owner transcripts or those receipts.

## Regression tests

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests/filesystem_database:. \
  python3 -m unittest -q \
  tests.filesystem_database.test_summary_lexical_discovery \
  tests.filesystem_database.test_recent_source_tree_audit
~~~

Tests include malicious query syntax, both tokenizers, bounded input, the
current native summary revision, a changed original, stale source-map
metadata, source-identity verification and clear separation of discovered
original candidates from original-passage factual proof.

## Opt-in full extracted-body PDF lookup before summary completion

The existing summary-root lexical reader above can only find words preserved
in a **completed generated summary**. For a narrowly specified research
question when the summary missed the relevant original, the separate
`scripts/raspi_broad_original_pdf_source_search.py` searches the extracted
body text of **already acquired approved publisher PDFs** across selected
library folders or the full library. It does not alter the native semantic
ranker, and it has no model dependency. Ordinary folder/grep search remains
available independently.

It first scans existing private `.pdf.txt` derivatives with bounded GNU grep
for one literal query term, optionally screens for a second term as a necessary
local-cooccurrence prerequisite, then evaluates a bounded proximity window in
the actual `[[SOURCE UNIT: ...]]` body. Generated KMD provenance headers and
file-title metadata are **not** evidence for its body score. This is
**lexical navigation**, not semantic equivalence, a relevance probability,
a correct answer or a claim about complete library recall. Overly broad
requests, too many candidate files, a source text revision mismatch, an
unexpected symlink or a missing publisher approval fail closed.

The search can return up to three separately ranked PDFs. For every selected
source, the existing KMD original-source reader rechecks the approved
acquisition rights and actual publisher PDF SHA, the entire extracted text
SHA, current source-map revision, native FileDB original identity and the
actual physical PDF page text for candidate excerpts. It performs current
source/derivative revision checks again after the complete query. A physical
page reported as unverified stays explicitly unverified. The original and
source-map and native SQLite stores are separate and do **not** offer an
atomic cross-database generation; this is not a safe live search cutover.

Usage on Raspi, after broker admission for a large whole-corpus read:

~~~bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  /data/src/github/KnowMoreDiRT/scripts/raspi_broad_original_pdf_source_search.py \
  --query 'agent goal hijack' --folder 'ai-agents/' \
  --top-originals 3 --top-passages 2 \
  --output '/data/var/knowmoredirt/knowledge-library/search-audit/NEW-PRIVATE-EVIDENCE.json'
~~~

The `--folder` value must be a literal pre-existing relative directory
prefix such as `graphics/` or `audio-video/`. An omitted folder searches
the full PDF-derived corpus. The default streamed publisher original cap is
64 MiB per selected document. A specifically approved previously acquired
large book can be inspected with explicit `--max-original-mib 384`; aggregate
selected publisher SHA input remains 640 MiB, each derived original is at most
24 MiB, and top results cannot exceed three originals with three excerpts
per original. The source map may contain valid non-PDF originals, extracted
sidecars for nonstandard OCR, and source files too large for these limits;
none are claimed covered by this PDF-only method. Every request creates a
distinct mode-0600 private receipt and never writes a native search index.

On November twenty-ninth a frozen four-positive/one-negative source-navigation
check selected the expected official OWASP agent-safety PDF, the ACL OctoTools
paper, a speaker-diarization boundary paper and Ray Tracing Gems II. Six,
five, six and six physical PDF-page **occurrences**, respectively, were verified
among the selected original results; repeated physical pages or excerpts
are not new independent documents or factual answers. The intentionally
irrelevant request returned zero verified excerpts. The unscoped
`tool cards visualization` case had three physically verified source
documents; its query took 85.339 seconds before, and 79.575 seconds after,
a secondary source-text prefilter, with the **same exact selected document
order and five physical page numbers**. This is a modest observed performance
improvement, not proven general speed superiority or a blind recall result.

Private frozen case IDs, source hashes, page evidence and current extraction
metadata are retained in the owner's restricted source-audit directory
`20261129-broad-original-lexical-discovery`. Publisher-original bytes,
private retrieval output, and licensed full text must not enter this Git
repository. Existing source workers, model endpoints, backend ranking and
download permissions remain unchanged.

### Separate likely table-of-contents matches from source passages

Original PDF search can correctly locate a physical page that is merely a
chapter contents listing. A verified location does not mean its text is
substantive evidence for an answer. The broad original-PDF reader now labels
each selected current extracted excerpt with a conservative **navigation
role**. This tests visible repeated dotted-leader, page-number lines and
optionally a contents heading. A recognized layout is only
\`probable_table_of_contents\`; everything else is
\`unclassified_original_text\`, **not** \`verified factual answer\`.

The default search keeps exactly the same source and passage order as
before, merely adding the clearly qualified role labels. For questions
where original chapter content rather than a contents listing is wanted,
append \`--separate-probable-toc\`. The reader considers one additional
publisher-verified candidate when the existing per-original limit permits
it, keeps non-TOC-looking passages in their original order, and moves
possible contents snippets into
\`possible_toc_navigation_excerpts_separate_from_source_passages\` with their
unchanged original-page proof. The original PDF and navigation results are
**never** deleted or replaced with different sources; the separate group
remains available for genuine table-of-contents questions. The main group
may be shorter than requested if only contents-style excerpts were
available. Both groups are location candidates, not independent factual
claim verification. A non-TOC label does not establish that the body
passage is relevant, true, not quoted or from the correct version.

Example on Raspi, after the normal local resource-broker admission:

~~~bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_broad_original_pdf_source_search.py \
  --query 'multiple importance sampling direct light estimation' \
  --folder 'graphics/' --max-original-mib 384 \
  --top-originals 3 --top-passages 2 --separate-probable-toc \
  --output /data/var/knowmoredirt/knowledge-library/search-audit/NEW-PRIVATE-CHECK.json
~~~

The frozen November twenty-ninth Ray Tracing Gems II query formerly
returned publisher physical PDF pages 368 and 9 in the same passage group;
page 9 is a table of contents with eleven visible page-number dot leaders.
With the optional separation, the current original and SHA-based identity
remain unchanged, ordinary page results are 368 and 370, and original
physical page 9 remains in the explicitly labeled navigation group. Five
other selected publisher originals were independently rehashed; an
unrelated speaker-diarization research query preserved its same original
source paths and six physical page numbers. The unrelated negative query
still returned no citations. All source identities and proof bytes remain
in a private acceptance receipt, never in this repository. Only one
recognizable TOC occurred in the previously frozen twenty-three verified
page *occurrences*; that is not representative corpus-wide accuracy,
recall, nor a guarantee of identifying all publisher contents layouts.

This optional step does **not** modify the installed default native search,
add a language model, alter writer processes or indexing, pin cross-store
atomic source-map/FileDB generation, or upgrade extracted text into a
scientifically verified claim. Regression checks include count consistency,
a mistaken PDF-page-proof flag, fragmentary TOCs, ordinary chapter prose,
a single dotted line, and preservation of genuine navigation evidence.

### Optional exact all-term source-body search

The full PDF discovery defaults to a deliberately broad lexical navigation
search: a candidate can match any two query content terms in a bounded
extracted-source window. A narrow technical question can explicitly require
**every unique content term** to occur in the *same original PDF SOURCE UNIT*
by passing `--require-all-terms`. The parser drops ordinary common connective
words, requires at most eight distinct remaining terms and refuses a longer
strict request rather than silently omitting a ninth word. This is a
source-word filter, **not semantic entailment**: paraphrases, equation-only
pages, alternate spellings, missing OCR, and differently worded legitimate
sources will not necessarily match. No document is called irrelevant merely
because it fails that strict query. An empty result is **not** evidence that
the corpus lacks the topic.

A caller can additionally provide `--anchor-term cards` where `cards` is
one literal content term from the query. Strict all-term search must find
every query term, so selecting which one to scan first does not relax that
filter. The default longer-term anchor remains unchanged when the option
is absent. The source lookup uses bounded fixed-term GNU grep over already
present PDF derivatives, optionally intersecting all candidate file names
before the private Python source-window check. Exact text/body hashes,
approved rights, native FileDB identity, physical publisher PDF page proof,
source revision and per-original byte limits remain in force. The strict
window stops at an original PDF source-unit/page boundary, preventing
a term from page one being combined with a different word on page two
and mistaken for an in-context passage. No other document type or model
is silently introduced.

For the already acquired local library, the optional entrypoint is
`scripts/raspi_broad_original_pdf_source_search.py`; for a fixed
technical term example, pass
`--query 'tool cards visualization' --require-all-terms --anchor-term cards`
and normal bounded `--top-originals`, `--top-passages` and `--output`
arguments. Large scans still require broker admission before running.
Outputs are private source receipts, never an automatic model answer.

When not opted in, original full-body, title, and summary search
rankings remain untouched. Separate probable table-of-contents navigation
is independently selectable; it neither claims factual evidence nor drops
publisher source locations. Distinguish exact-word lexical recall within
one original source unit, document identification, physical-page validation,
and the much harder task of a **correct answer**. Never transfer narrow
source-word success rates to general question-answering accuracy.


Regression:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /data/venvs/home-hans-dev/bin/python -m pytest -q \
  tests/filesystem_database/test_broad_original_pdf_source_lookup.py \
  tests/filesystem_database/test_pdf_source_navigation.py
~~~


### Revalidate an archived original-PDF citation before reusing it

An archived original-PDF source-search receipt proves a prior source state,
not a permanent citation. The new `scripts/raspi_revalidate_original_pdf_receipt.py`
re-checks the **current** approved original publisher file, extracted text,
source-map revision, acquisition rights, publisher URL/title, native FileDB
original ID and every previously verified original PDF page. The returned
private attestation contains only source identity hashes and physical page
numbers; it does not replace the saved source-search receipt or redistribute
original publisher excerpts.

Every selected publisher PDF and extracted original is fully rehashed. The
original extracted source-unit boundary, saved character offsets, excerpt
SHA, context and page proof must agree. The original publisher PDF pages
are re-extracted independently, and their page-text checksums, page numbers,
excerpt coordinates and location basis must still match the archived proof.
A previously unverified location remains unverified even if a later reader
can locate it. Selected original/source-map/native identities are verified
again *after* page reads. Any changed original, extracted content, rights
or URL/title, native identity, page proof or saved source interval is
rejected. The tool fails closed and does not create a falsely verified
replacement citation.

Typical Raspi invocation, using a broker lease before large PDF verification:

~~~bash
PYTHONDWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_revalidate_original_pdf_receipt.py \
  --receipt /data/var/knowmoredirt/knowledge-library/search-audit/OLD_PRIVATE_PDF_SEARCH.json \
  --output /data/var/knowmoredirt/knowledge-library/search-audit/NEW_PRIVATE_REVALIDATION.json
~~~

The revalidator supports **three established original-PDF search receipt
formats**: one explicitly selected original, an explicit two- or three-book
comparison, and broad original-PDF discovery with optional strict terms or
separately retained contents navigation. Other publisher-report, generated
answer and arbitrary JSON schemas are not silently accepted as evidence.
An older, pre-navigation full-text search receipt was also independently
revalidated, without changing the protected original.
An older direct Adobe original PBR guide revalidated three PDF page
occurrences; a separate two-book Ray Tracing Gems comparison revalidated
four original physical page occurrences.

This one-shot tool accepts at most three original PDFs, six passage
locations per original, 384 MiB of each original, 640 MiB total original
bytes, and 48 MiB of derivative text. Existing originals are SHA-streamed;
only a bounded derivative enters memory. The input and output remain in the
private source-audit tree, and previous receipt bytes are preserved.

On November twenty-ninth, three earlier saved searches independently
revalidated six current original PDFs and thirteen original physical PDF
page occurrences, including a contents listing kept in a separate
navigation group. A deliberately forged copy of one previous PDF-page
text checksum was refused and no falsely verified output was created.
The real originals were untouched. Isolated tests reject stale original
bytes, altered extracted text, revoked/changed rights and URLs, changed
native identities, corrupted saved excerpts, cross-page fragments and
mid-verification source changes.

This is **not** an immutable atomic source generation across separate
source-map/native SQLite stores, a factual answer validator, a guarantee
of future source stability or proof that an empty old search means the
current library lacks the answer. Standard folder/grep and source-text
search remain independently available.

Regression:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests/filesystem_database   /data/venvs/home-hans-dev/bin/python -m pytest -q   tests/filesystem_database/test_frozen_original_pdf_receipt_check.py
~~~


### Optional bibliography navigation safeguarding

A publisher PDF can have a **verified physical page** while its matched text
contains bibliography entries rather than experimental evidence or the
author's explanation. The original-PDF body reader now conservatively labels
some excerpt locations as `probable_bibliography` when at least three
numbered author-style reference entries and multiple publication-format
cues occur in the excerpt, or a genuine reference-list heading accompanies
two such entries. Bracketed citations inside a technical paragraph do not
by themselves qualify. The heuristic may miss unusual references and a
mixed references/body page deliberately remains unclassified. An
unclassified passage is **not** considered a verified factual answer.

Additional conservative detection covers interleaved numbered
bibliographies in two-column PDF layout with only one publication-format
cue in a short excerpt. It requires at least four author-shaped numbered
entries, at least two distinct publication years and at least one
consecutive pair of reference indices. These combined clues are only a
probable-reference navigation hint, never certain author intent. In-text
bracketed citations by themselves do not qualify.

The **default** source discovery retains the same original ranking, passage
order, original SHA, native FileDB identity and independently checked
physical PDF pages. It adds a clearly qualified reference-navigation
label but does not automatically hide, replace or discount any excerpt.
For technical questions whose answer is likely in the paper's methods or
results rather than its cited works, use the explicitly opt-in
`--separate-probable-references` flag. It keeps bibliography-looking
excerpts and their unchanged original-page proofs in
`possible_bibliography_navigation_excerpts_separate_from_source_passages`,
while allowing one additional already-source-verified passage to fill the
normal list within the existing per-PDF limit. The original publisher
bibliography remains discoverable, especially for bibliography questions.
This is an optional *display and excerpt-selection safeguard*, not a
new global reranker, source migration, bibliographic attribution engine,
or truth classifier. It can be combined with the separate
`--separate-probable-toc` option; both navigation groups remain distinct.

For the current locally approved 2026 ISCA original
`Modeling Overlapped Speech with Shuffles`, a frozen search returned
publisher PDF pages ten and nine. Page ten contains multiple separately
numbered bibliography entries, whereas page nine mixes acknowledgments
and references and page six contains overlap experiments. The new
opt-in result preserves the **same original rank-one document** but lists
pages nine and six as ordinary source excerpts and retains page ten in
the separate bibliography group. A second original with a bibliography
match similarly kept its source identity and moved the reference page
to navigation. Three different publisher originals supplied six checked
non-bibliographic page locations and two separately retained
bibliography locations. The source and page checks were independently
repeated using the existing later-revalidation operator. This
comparison exposes one additional candidate per original when the
filter is enabled, so it is **not** an identical-budget top-two
retrieval superiority claim or a blind corpus-wide accuracy estimate.

Run a fresh private one-shot evidence lookup on Raspi after normal broker
admission:

~~~bash
PYTHONDWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_broad_original_pdf_source_search.py \
  --query 'overlapped speech shuffles speaker diarization error recognition experiments' \
  --folder 'audio-video/interspeech-2026-new-professional-speech-multispeaker_overlap_and_diarization/' \
  --top-originals 3 --top-passages 2 --separate-probable-references \
  --output /data/var/knowmoredirt/knowledge-library/search-audit/NEW_PRIVATE_REFERENCE_SAFETY.json
~~~

Source-unit hashes, rights-approved originals, source-map revisions,
native FileDB identifiers and current physical PDF page text are
preserved. Old reports with no bibliography-role field remain readable
and may be revalidated against the same publisher bytes. A new
reference-navigation group must have an explicit opt-in flag, valid
count, exact original-source excerpts, and retained physical-page
evidence; a forged role or changed original fails closed. Neither the
original work nor the private source excerpts are committed to Git.
This is not an atomic shared source generation, OCR replacement, model
inference, complete library index, or scientific conclusion validation.


### One approved large PDF: separate references and contents navigation

The separate single-original approved original PDF source search,
scripts/raspi_large_original_pdf_source_search.py, now offers explicit
opt-in flags --separate-probable-references and --separate-probable-toc.
Neither changes the default source document, original-passage ranking,
publisher bytes, extracted units, acquisition rights, source-map revision,
native FileDB source identity, or original PDF page verification.

Opt-in requests one to three *primary* original passages. The reader may
check one additional independently publisher-verified candidate per
enabled navigation group, with no more than five overall. Bibliography
and contents pages are retained in separately identified navigation
groups with their exact verified PDF page proofs, rather than discarded
or falsely reclassified as scientific method evidence. Default --top one
through five remains completely unchanged; opt-in with --top above
three or excessive source excerpts refuses before searching. The
comparison has an increased source-selection budget when filtering,
so it is not evidence of same-budget top-two retrieval superiority.

In a current-approved RSS 2026 original, Visual Verification Enables
Inference-time Steering and Autonomous Policy Improvement, the
predeclared original-source query returned physical publisher PDF pages
eleven, two and one. Page eleven contains multiple interleaved
bibliography entries. Opt-in navigation retained pages two and one
as normal passages, while preserving the original reference page
eleven as a separate, physically verified bibliography source.
An independent current 2026 3D original, CUPID: Generative 3D
Reconstruction via Joint Object and Pose Modeling, remained on
method-related publisher pages one and eight and had no bibliography
page wrongly separated. Complete approved original and derivative
SHA, acquisition receipts, source-map and unique native FileDB IDs
were rechecked, and synthetic negative tests verified the retained
source and page identities. These are two deliberately selected
source-known examples, not general factual-answer accuracy or a
blind corpus benchmark.

After registering an approved local broker CPU job and its exact
owner lease, run a new *private* one-shot source search, for example:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data/var/knowmoredirt/semantic-venv/bin/python -B scripts/raspi_large_original_pdf_source_search.py --original-path robotics/rss-2026-official-peer-reviewed-papers/p079.pdf --query "How can visual verification steer decisions during inference and improve autonomous robot policies?" --top 2 --separate-probable-references --output /data/var/knowmoredirt/knowledge-library/search-audit/NEW_UNIQUE_PRIVATE_SOURCE_ROLE.json

The inner command does not obtain resource-broker admission by itself.
Never overwrite a prior private source receipt. An original PDF page
location is not an independent proof of a scientific claim, and a
probable-reference label is not guaranteed to capture every unusual
bibliography. A native SQLite lock under live source indexing must be
recorded as unverified, not bypassed by stopping a resident worker.

### Author-year reference lists in publisher PDF pages

Some **original scholarly books and papers** use author-year bibliographies
rather than bracket-numbered reference lists. A search can therefore match
real source words in a bibliography page ahead of the author's own
experiments. The opt-in bibliography safeguard now additionally recognizes
**at least four** author-year title leads such as a four-digit year,
optional lowercase suffix, period, then an uppercase title lead, from
**at least two distinct years**, combined with **at least three**
publication-venue format cues (for example ICLR, CoRR, Proc., IEEE,
or arXiv). **At least three distinct capitalized surname-like leads**
must immediately precede the years; isolated sentences such as
"In 2025. Results..." do not qualify even if a results paragraph
also names ICLR, CoRR and IEEE. This extra author-context requirement
was added after an adversarial technical paragraph reproduced a
false bibliography classification in the earlier version.
It still requires the independent original-PDF SHA, current
source-map/native revision checks and physical publisher-page verification.

In the approved 2026 ACL paper *RAG-on-a-Diet: A Reinforcement Learning-Based
Dynamic Resource Optimization Framework for RAG*, the frozen original search
selected physical PDF pages **eleven, seven and sixteen**. Page eleven
contained author-year references, while pages seven and sixteen contained
actual model latency/ablation and numerical comparison text. Under optional
bibliography separation, the same approved original retained **pages seven
and sixteen** in the ordinary passage group and **page eleven** in the
separate navigation group. A fresh independent later receipt verification
rehashed both current original and derivative source bytes, checked the
canonical native FileDB ID and revalidated all three physical original-page
text proofs. The previous source receipt remained unchanged.

A **predeclared six-page owner-private role set** (this ACL paper plus
the earlier ISCA overlap-speech paper) and adversarial synthetic cases
verify that mixed acknowledgements, actual result tables, in-prose bracket
citations, and source text with too few author-year leads are not
misclassified in the tested samples. Prior numbered-reference and
table-of-contents patterns keep their earlier classifications. Old private
receipts genuinely predating the author-year rule, with earlier
`unclassified_original_text` annotations, can still be revalidated if their
exact original and page proofs remain current; the older role is **not**
retrospectively described as an original author-year finding. A newly
forged role annotation with current-vintage author-year fields is refused.

An explicit `--separate-probable-references` selection is still mandatory
to move anything out of the primary passage group. The default search
returns its old passage order, and an unfamiliar or mixed citation style
remains unclassified. A verified physical page is not a verified
interpretation of a scientific result. These small preselected examples
do **not** establish corpus-wide false-positive rates, semantic answer
accuracy, improved global rank or equal-budget top-k accuracy.

### Opt-in native passage plus approved-original title fallback

The command scripts/raspi_verified_dual_original_navigation.py adds one
**read-only, broker-admitted, optional** parallel navigation view. It calls
the unchanged installed Raspi original-passage E5 reader, then the existing
approved-original title/filename catalog. It preserves their independent
native *passage* rank and acquired *document title* rank, and lists
catalog-only candidates after native originals without pretending their
scores are comparable. A catalog-only result is an **original document
locator**, not a quote, correct answer or publisher PDF page citation.
The normal original files, grep and current installed native search remain
unchanged.

After both independent searches, the operator reopens source-map and
FileDB query-only and verifies every displayed original against the
completed acquisition/rights receipt. It rehashes the whole original
publisher file, whole current extracted derivative when available and
checks the unique native FileDB entry. For each displayed native passage,
it also rechecks the exact current native chunk ID, original file ID,
character offsets and complete passage SHA against its **actual source
backing** after both channels finish. Direct chunks use the current
extracted publisher text; older staged-overview chunks use the exact
current SHA-attested original source-unit file and its original-source
identity. Earlier importers sometimes removed up to four leading spaces
(or deterministic source indentation under two hundred fifty-six chars)
without advancing the stored native offsets. The checker accepts only
the installed reader's same bounded whitespace shifts when the
*entire passage SHA-256 matches exactly*, not fuzzy similarity or
arbitrary offset search. A changed
original revision, extracted derivative SHA, native chunk/source span,
extraction state, original ID, catalog/receipt revision, untrusted
publisher metadata or over-budget original fails closed.
Queries are bounded to ten results per channel and an explicit streamed
source size per displayed file (default ninety-six MiB; allowed up to
two hundred fifty-six MiB). A locked native database causes a **failed**
request rather than an unverified fallback.

Run this *only* as a broker-registered CPU/model job with an approved,
private, not-yet-existing output path, for example:

~~~bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data/var/knowmoredirt/semantic-venv/bin/python -B \
  scripts/raspi_verified_dual_original_navigation.py \
  --query 'What indicators reveal that a lengthy tool-using AI agent run appears polished but still has not resolved its task?' \
  --top 5 --max-original-mib 96 \
  --output /data/var/knowmoredirt/knowledge-library/search-audit/NEW_UNIQUE_PRIVATE_NAVIGATION.json
~~~

The inner command does **not** reserve resources by itself. The caller
must use the documented Raspi resource-broker-job admission before launch,
verify the exact running owner job and lease, and release only its own
unused secure reservation after proven job exit. Preserve the two ongoing
original summary workers and other local model consumers. The result
contains *no source passage prose* and is private; use separately
physically verified original PDF pages for research claims.

In the November twenty-ninth current-approved original test, an earlier
fixed question about a seemingly finished but unresolved long-horizon
agent had **no matching source in the top five native passages**. The
optional approved-title fallback returned its original *Polished but
Unresolved* at metadata rank one. Five independently native-verified
passage originals plus five independently acquired catalog-title
originals were rechecked after both queries: ten unique source SHA,
derivative and native FileDB IDs passed. It is one preselected
source-navigation example, **not** a blind corpus accuracy estimate,
cross-database atomic snapshot, full-source scientific attribution,
new global ranker or license to download unauthorized books.

The live native FileDB still uses a rollback (DELETE) SQLite journal,
while the separately updated source map uses WAL. A concurrent source
writer can lock the native database, particularly during long global
foreign-key scans. A failed read cannot be counted as completed database
integrity verification. Do not change the live journaling mode or stop
resident workers merely to force this optional search.

### Source-verified publisher PDF pages for one approved catalog-only original

The **raspi_verified_dual_original_navigation.py** command normally returns
two independent document lists: native original **source-passage ranking**
and approved **title catalog ranking**. An approved title can recover the
right original when the native first five miss it, but a metadata-only
document is not an original quotation or physical publisher PDF page.

The opt-in **--catalog-only-pdf-pages 1** flag adds one source-evidence
stage when the chosen approved-catalog **PDF** is absent from native
passage candidates, has approved acquisition rights, and its extracted
publisher source is current. The default examines only approved title
**rank one**. If the user first inspects the current independent
catalog results and chooses a different recorded title, the new explicit
**--catalog-only-pdf-rank N** flag selects exactly that catalog rank,
from one through the existing **--top** limit. Rank two or later is
invalid without **--catalog-only-pdf-pages 1**. It never silently
scans lower-ranked papers or takes one from a different edition.
It verifies up to three passages from the selected paper with original
and extracted SHA, current native FileDB ID, and actual original
publisher PDF page checks. Up to two primary publisher source passages
are retained, while probable bibliography passages remain separately
identified, never discarded.

This opt-in source proof never promotes a metadata title into native
semantic rank, changes the existing catalog rank or decides factual
answer truth. Every selected native original and its exact source
passages are independently rehashed again **after** this additional
original PDF scan to detect concurrent source revisions. A source ID
change or failed publisher PDF page proof fails closed, without creating
a partial private citation. Original files and source workers are
unmodified.

The default flag value is zero, retaining the existing fast behavior
and requiring neither an extra PDF search nor a second full native
source revision check. Opt-in can consume substantial CPU, RAM and
original-file reads; register a normal approved resource-broker job
before invoking the CLI. A lower-ranked approved-catalog paper is
scanned only after the user explicitly selects its current catalog
rank; an unreadable PDF, unapproved original, or already native-ranked
paper is never automatically scanned. A wrong selected rank returns
no citation rather than guessing. No downloads, OCR, new vectors,
permanent databases, or journal-mode changes are authorized.

After the required owner resource-broker admission, use a new private
evidence output path, for example:

~~~bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data/var/knowmoredirt/semantic-venv/bin/python -B \
  scripts/raspi_verified_dual_original_navigation.py \
  --query 'Which robotics method retrieves fine-grained contact part priors and affordance related distributions to synthesize dexterous grasps for unseen object categories?' \
  --top 5 --catalog-only-pdf-pages 1 \
  --output /data/var/knowmoredirt/knowledge-library/search-audit/NEW_PRIVATE_APPROVED_ORIGINAL_SOURCE_PAGES.json
~~~

If an original publisher research paper is rank four in the approved
title channel but missing from the native first five, inspect that
catalog source identity and run the **same frozen question** with:

~~~text
--top 5 --catalog-only-pdf-pages 1 --catalog-only-pdf-rank 4
~~~

This is a requested single-document citation lookup, not an automatic
promotion of the fourth title to first rank. The retrieved original SHA,
derived SHA, unique native FileDB ID, physical PDF page and all displayed
native chunk revisions are revalidated before any result is saved.

An original can also be absent from both the native and approved-title
top five. Before concluding that no source exists, consider the
separate **raspi_paired_original_discovery.py --include-source-firstunit**
operator with its own broker admission. Its third, ephemeral source-
first-unit channel searches original-extracted opening passages from
already approved publisher originals and keeps the native, generated-
summary lexical, and original-first-unit candidate ranks independent.
It is not a global answer truth detector. A source-first-unit excerpt
is an extracted-original text candidate, not automatically an original
physical PDF page quote. Opt-in physical page verification may be
requested separately within its strict budget. The source-original
SHA, current derivative and native identity are still checked.

For a source-known question about social reasoning in video generation,
native passage top five and approved title top five omitted the
original **SVBench**, whereas the pre-existing, independently
source-verified original-first-unit channel found it at rank one. The
same-query broad PDF-body reader did not produce usable verified evidence
in that run and was not replayed. This selected source-known example
shows complementary coverage, not random heldout recall accuracy,
automatic source refutation, or equivalent query budgets.

The original native and title navigation lists still lack physical
PDF citation proof by themselves; only the separately source-reverified
original passage has it. A verified PDF page is not evidence of a
scientifically true statement, a deployed robot, or complete global
retrieval recall. A deliberately false statement may retrieve the
original paper that refutes it. Do not claim cross-database atomic
source generation across the native FileDB and SQLite source-map.
Ordinary file and grep search remain usable.

## Final returned-source verification for standalone first-unit batches

The standalone read-only operator
\`scripts/raspi_publisher_firstunit_discovery.py\` accepts one query or an
explicit bounded JSON batch (up to 32 questions). Its independent
literal, Porter, and optional metadata-only ranking channels and their
per-hit verification remain unchanged. After the last ranked query,
the reader now closes its initial SQLite connections, opens fresh
read-only source-map and native FileDB connections, and reloads the
completed acquisition ledger. It verifies every distinct returned
original against the exact initially returned source-map revision,
native file ID, completed receipt, and full original and derivative
SHA-256. Repeated occurrences of the same original are physically
hashed once in this final pass. An already-returned source that changes
during later queries or channels causes the entire batch to fail
before any result is emitted; it is not silently dropped, reranked,
or presented as a successful no-match result.

The final pass preflights a one-GiB total byte budget for all distinct
returned original/derivative pairs, with the existing per-file
512-MiB limit. It hashes only the preflighted bytes from an opened
regular-file descriptor and rejects a replaced, expanded, truncated,
or otherwise changed file. After the full group hashes it checks the
selected current receipt/source-map/native IDs and file identities
again. Narrow the question batch or top limit if the final budget is
exceeded. The additive
\`final_current_returned_source_revision_check\` field identifies
returned occurrences, distinct rehashed originals, exact byte totals,
and each original/derivative SHA and native ID. Zero returned sources
does not establish that a phrase is absent from the complete corpus.

The final proof is a bounded current-source recheck, not an atomic
immutable generation across files and separate databases, a new
physical-page citation, or factual answer verification. This changes
only the standalone first-unit batch reader; it neither rewrites the
native index nor changes the separate paired-discovery ranking or
ordinary folder search. No new publisher rights or source acquisition
is inferred. A regression with real disposable source files and
SQLite rows reproduced stale output when acquisition status,
original/derivative bytes, source-map title or native ID changed
after an initial hit; the corrected reader refuses the whole output.
A second regression changes an earlier source after its final hash
and verifies the last group identity check also refuses it.

A December 10 read-only acceptance on the actual Raspi corpus replayed
the same eighteen frozen first-unit questions. All 36 independently
ranked channel lists were identical to the earlier run. The new final
gate deduplicated 180 returned occurrences into 130 publisher originals
and rehashed 617,925,171 original/derivative bytes. A separately
implemented readback independently verified those same source bytes,
catalogue, completed acquisition receipt, source-map and native file
identities. The bounded shared-CPU candidate run took 146.124 seconds.
This is source-provenance acceptance on the test checkout, not a new
retrieval-accuracy benchmark or deployment into the occupied canonical
worker checkout. 119 distinct relevant first-unit, paired and
complete-section regression tests passed. Private source evidence is
retained in the Raspi Knowledge Library search-audit receipt for this
turn; no source text or original documents enter Git.
