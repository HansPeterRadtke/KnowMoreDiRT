# Paired original-source discovery without unverified score fusion

This is an **optional, read-only** KnowMoreDiRT search. It gives a worker two
different ways to discover an already archived original in one operation,
without hiding either channel's individual ranks or pretending their scores
have the same meaning.

The first channel is the existing source-verified native passage search. It
uses the installed local E5 query encoder and returns bounded exact native
passages, with verified publisher-original and extracted-text revisions. The
second channel is the separate **current native-summary lexical** search. It
finds possible original documents by words in generated summary roots, then
rehashes publisher and derivative bytes and independently verifies the native
recursive summary graph for returned documents.

The union retains each native result in its unchanged native order, followed
by any additional lexical candidates, capped at ten distinct originals.
Repeated originals are recorded with **both original channel ranks** and must
have matching original source revisions. This is **not** an interleaved
top-ten ranking, a new ensemble confidence score, a new permanent index, a
model-generated answer or a claim that each retrieved document is relevant.

After both searches finish, the original and extracted source files of
**every distinct returned document** are fully SHA-rehashed again against the
approved acquisition ledger, current source map and native FileDB identity.
The source-map revision and approved acquisition receipt are checked again
after the complete physical file hashing, so a concurrent revision change
during that final proof is rejected instead of accepted. This still is not
an atomic transaction across independently updated stores.
The native scanner intentionally leaves its file-content SHA blank on some
large originals. The paired checker accepts that documented skipped-large
case **only after independently verifying the complete original bytes**.
Any contradictory stored SHA, missing original, changed derivative, receipt
or native ID aborts the response. Publisher-original hashing is streamed
with a maximum of one hundred twenty-eight mebibytes per file; extracted
source text has a separate, stricter sixty-four-mebibyte bound. The combined
physical source-read budget remains two hundred fifty-six mebibytes across
all returned files. These independent bounds are necessary because actual
accepted publisher PDFs can exceed sixty-four mebibytes even though their
text derivatives are much smaller. A search exceeding those limits fails
closed; use the existing narrower original-search commands instead. Only a
known read-only SQLite busy/locked error in the native query receives a
single bounded retry. Other errors are never retried automatically, and
the active indexing workers remain untouched.

The paired second-channel source-map and FileDB readers now use the
same bounded query-only SQLite connections as standalone original
summary-word discovery: twenty seconds for source-map imports and one
hundred twenty seconds for the native FileDB's legitimate background
summary transactions. The previous twenty-five-second native reader budget
could report a healthy source unavailable during a longer normal import.
Both connections now close explicitly on normal completion **and** rejected
source evidence. Disposable real-SQLite tests held an exclusive writer for
more than six seconds and verified recovery, while an unending writer lock
still failed under a test-only one-second bound. Paired-specific test fixtures
also verified both database handles close on successes and exceptions.
This does not alter a writer, suppress a native data error, change journal
mode, pin an atomic cross-store source generation or guarantee every future
lock clears before the bounded wait ends.

## Run a single query on Raspi

From /data/src/github/KnowMoreDiRT:

~~~bash
umask 077
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_paired_original_discovery.py \
  'How can an agent recover after a malicious tool response?' \
  --top 5 \
  --private-output \
  /data/var/knowmoredirt/knowledge-library/search-audit/NEW-PAIRED-QUERY.json
~~~

This uses the existing local CPU embedding runtime, not an external model
API. The script does not download documents, change summaries, modify the
canonical source map/FileDB, change embeddings, start a persistent search
server, restart the two live indexers or alter global search rankings.
A new, owner-only JSON receipt stores the two complete independently verified
search results, original hashes, distinct document IDs, separate ranks and
the final physical-source recheck. The console shows only high-level counts
and the receipt path. Existing receipts are never overwritten.

The output includes original passage evidence **only on the native channel**.
A lexical-only candidate is a verified original *identity*, not a verified
passage establishing a particular claim. Use the existing original-file
inspection or the verified source-evidence operator to inspect the actual
topic and qualifications before writing a factual answer. Neither semantic
nor lexical similarity proves the requested statement.

By default paired discovery is **unscoped**. Naming a publisher or release
in the question alone does not establish its edition. When the user wants
only one publisher or version, explicitly supply the **optional** strict
HTTPS directory argument for both independent channels:

~~~bash
--publisher-url-prefix 'https://genai.owasp.org/'
~~~

The source-map publisher URL must match this directory before a native
original enters the paired result and **again after** all selected original
and derivative bytes and native file IDs have been verified. The summary-
word channel already restricts publisher URL before its ephemeral ranking
and rechecks its scope after source verification. An out-of-scope native
hit is dropped, never shown as a substitute. A wrong or missing edition
can return **no result**; do not weaken the requested source constraint.
When the archive contains between one and five hundred and twelve current
approved originals, the native passage channel now restricts its *source
candidates before semantic ranking*. The whitelist is built from the current
source-map publisher URL directory and the completed original acquisition
ledger. A source with a different edition, changed source SHA, incomplete
acquisition or malformed path never enters the native ranking. Returned
source passages still require the installed native full-source and derivative
SHA checks, and the final paired proof rechecks original bytes, native IDs
and publisher URLs. Unlike the previous filter applied only after the
global native top five, a relevant archived original can now be ranked
within the requested publisher even when other publishers outrank it
globally. This is an *optional source restriction*, not a calibrated new
global ranking model or scientific truth check.

The original rank for these results is **within the requested publisher's
current allowed native candidate set**, not a new global top-five position.
The independent summary-word rank is also within the selected publisher,
and the two scores are never fused. A publisher directory with more than
five hundred and twelve approved originals is rejected rather than
silently widened; supply a narrower directory or use standalone verified
summary-word discovery. For a nonexistent publisher version with no approved
originals, the old native global top is examined and excluded after source
checking, producing an empty result without substituting another edition;
that empty fallback is explicitly marked as *not pre-ranked*. This is not a
claim of exhaustive coverage of all documents at a publisher, since native
passages may not yet be indexed for every original. The full-corpus
first-unit channel currently **cannot** be combined with strict scope,
and the CLI rejects this combination before model use. A changed original
or derivative fails the source proof rather than weakening the filter.

This explicit filter does not change the default unscoped query behavior,
original source rights, independent ranks or underlying native embeddings.
If no publisher is supplied, neither query text nor a retrieved title is
sufficient to claim an exact release. The source-verified archived HTML
article search is preferable when the question requires an exact original
chapter, rather than discovery of a matching document.

## When the general native ranking misses an archived original

The three-channel optional `scripts/raspi_paired_original_discovery.py`
can run the existing native original-passage reader, the current source-
verified native-summary-word reader, and (only with the explicit
`--include-source-firstunit` option) the full offline original-document
**first source unit** reader. It preserves the three independent ranks
and rehashes every returned original and derivative against the approved
acquisition receipt, source map and unique native FileDB identity *again
after joining*. There is no shared calibrated score, global native ranking
change, invented factual answer or atomic cross-store source-generation
claim. This is an opt-in navigation expansion, not a new search default.

A reproducible previously frozen material-roughness question exposed
a genuine native summary ranking gap: neither of the two separately
source-confirmed PBRT and Epic original HTML references appeared
in the native semantic top ten. The independent, global first-source-unit
lexical search across **seventeen thousand seven hundred and fifteen**
approved existing originals found both at ranks one and two of each
lexical channel, with separate literal/Porter order. A real paired
three-channel run of the *unchanged* question returned both as **original
first-unit-only candidates**: neither was found in the five current
native-passage candidates or the five source-verified generated-summary
lexical candidates. The final original/derived SHA and native identity
proof covered all thirteen returned documents, and no source content
or native index was changed.

To reproduce a single research question, after normal Raspi resource
broker approval for the local E5 query encoder and ephemeral original
source previews:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_paired_original_discovery.py \
  'How do physically based rendering references describe roughness effects on surface reflections, including microscopic imperfections and physically meaningful material parameter values?' \
  --top 5 --include-source-firstunit \
  --private-output '/data/var/knowmoredirt/knowledge-library/search-audit/NEW-PRIVATE-THREE-CHANNEL.json'
~~~

The previously missing Blender normal-map edition was independently
rechecked against its original publisher HTML source, current extracted
derivative and unique native FileDB ID, then retrieved at **rank eight**
of the wider source-summary lexical view. Its other known relevant
Blender edition remained at **rank two**. The fresh opt-in
three-channel result returned both originals, with 17 distinct source
documents having complete final original/derived byte rechecks. Across
the **five genuinely executed** frozen multi-positive questions, the
existing five-per-channel paired approach returned ten of eleven
predeclared source references. Reusing the four existing current
read-only source receipts and replacing only the formerly missing
Blender result with this opt-in wider view returned **all eleven**.
A separate independent readback rehashed every one of those original
publisher files and derivatives, checked their current source-map/native
IDs and exactly matched predeclared original labels. No production
default, source summary, native embedding or ranking weight was changed.
This is an unranked **source-presence** result, not recall@10 of one
combined model, proof of factual answer correctness or a guarantee
about other topics.

The default five candidates per channel remain unchanged. A newly
available **optional** `--summary-lexical-top 10` widens only the
independently verified current generated-summary-word channel (not
the native-passage limit or source-first-unit limit), because a
previously frozen Blender normal-map source occurred at **eighth**
place in current summary-word ranking although the old default
paired five-source view missed it. Up to fifteen original identities
from the first two independent source channels and up to five more
from the explicitly selected first-source-unit channel can be
returned. A total physical-byte SHA validation budget remains in
force. Source records outside the requested bounded count are not
called irrelevant. More candidates cost more original-file reads
and do not establish higher factual correctness. If a source byte
limit or a concurrent source revision prevents full proof, the
query must fail rather than silently return a partial set.

For repeatable source-retrieval QA, two **already frozen** local
populations were measured together: twenty-seven earlier
independent one-source questions and five multi-positive
questions covering eleven separately verified relevant originals.
These are **not newly unseen blind** holdouts. The original
first-source-unit lookup processed all seventeen thousand seven
hundred and fifteen approved source previews through bounded RAM
FTS, without downloads or vector writes. The independent
full-byte publisher/source-map/native-ID validator found,
at a lexical top ten, **twenty of twenty-seven** known originals
in the older independent questions and **ten of eleven** known
source labels in the five multi-positive questions. The label
set is non-exhaustive: an unlabelled result is NOT assumed
irrelevant or false. Results are candidate-source coverage, not
source-entailment or accuracy probabilities.

The reusable frozen validation command is
`scripts/raspi_frozen_original_firstunit_recall.py`. It requires
the complete **previously saved** original-gold SHA for each
immutable input population, a matching thirty-two-question
read-only first-unit source report, and a **new owner-private**
output path. It rehashes all known-positive current publisher
original and derived bytes, verifies completed acquisition
receipts, current source-map revisions and unique native
FileDB original IDs, and refuses changes to the original
frozen question population, altered source snippets, wrong
original IDs or factually misleading source-proof flags.
The optional `--current-native-multi-report` takes the
separately source-attested five-question native result and
reports only *presence in either independent reader*; it
**never invents one ranked top ten for their union**.
It is safe to run this validator again against a NEW actual
source report and the SAME predeclared gold, not to regenerate
or rewrite the gold after seeing rankings. Current source
hashes, evidence and exact re-run commands are preserved
privately in the Raspi source-audit tree; no raw original
paper or private owner recording belongs in Git.

The first-source-unit reader necessarily misses distant
source sections, PDF figures, and other image-only knowledge.
Before citing any scientific assertion, follow the original
source passage and verify physical PDF page or actual
publisher HTML evidence. Current index writers must not be
stopped or modified merely to improve a benchmark score.

## Small, literal-folder first-unit search when global vectors miss the source

The existing `scripts/raspi_publisher_firstunit_discovery.py` has an
**opt-in** `--path-prefix` for the canonical original-source directory
(for example `graphics/photorealism-guides-2026/blender45-original-material-render-nodes/`).
It must end with a slash. This is an **exact string prefix**, not a
search over untrusted URLs, not a glob, and not SQLite `LIKE`: folder
names containing `%` or `_` are literal. Unsafe or empty folders fail
closed rather than report that the requested research topic has no answer.

Run this directly on Raspi for one question, or supply a batch file
containing independently selected `{"queries":[{"id":"...","query":"..."}]}`
records to reuse one small, temporary in-memory first-unit index:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /data/var/knowmoredirt/semantic-venv/bin/python   scripts/raspi_publisher_firstunit_discovery.py   --query 'An RGB image makes the mesh seem bumpy without changing its geometry'   --path-prefix 'graphics/photorealism-guides-2026/blender45-original-material-render-nodes/'   --top 10
~~~

The optional folder filter is evaluated **against current source-map
original paths before any derived file reading or FTS insertion**. The
existing literal and Porter stemmed channels remain independent; only
current retrieved candidates have their complete publisher original,
complete derivative, approved download receipt and unique native FileDB
identity checked. Original files, summaries, embeddings, global rankings
and indexing workers are never changed. The output states which folder
was inspected, how many extracted originals were eligible, how many first
units were usable, and whether every returned source stayed within it.
This is not a complete full-document or multi-folder search; facts that
occur after the first indexed unit, in figures, or outside the chosen
folder may be missed. The matched source excerpt is current derived text,
not automatically an independently verified physical PDF page.

A November twenty-eighth **frozen source-identity** check covered five
predeclared Blender material questions within twenty-seven available
originals. The Porter channel found all five intended originals within
ten results (four ranked first, one eighth); the separate literal
channel found four of five within ten. A different, previously frozen
ten-question Unity group searched 575 original documentation files:
the union of the two untouched lexical lists found four known sources
within ten, and missed six. No query terms, source labels, weights, or
channel scores were tuned to these questions. The older global native
summary search had found only one of the first four Blender originals
within ten; this is a **limited scope-specific discovery gain**, not a
general accuracy claim or a complete holdout. Retrieved documents still
require actual original passage inspection before any factual answer.

## Optional local semantic discovery on the original publisher HTML

The **separate** original publisher-HTML article command,
`scripts/raspi_publisher_html_article_discovery.py`, accepts an explicit
`--include-local-semantic` opt-in. Its original two independent literal
and Porter-lexical channels and every default output remain unchanged.
The opt-in adds **two additional, separately ranked candidate lists**:
`semantic_article` embeds the **current original publisher article**
after selecting its unique closed HTML `article` or `main` container;
`semantic_catalog_title` embeds source-map **metadata titles** and must
never be quoted as publisher prose. Both use the existing pinned, offline
multilingual E5 small ONNX model on Raspi with no network inference API.

The full original normalized article is divided into complete, word-aligned
windows that each fit within four hundred model tokens including source and
catalog-title labels. This is below the model's trained five-hundred-twelve
token limit, and the full set must cover every original article word exactly
once. A source requiring more than thirty-two windows, a scope requiring
more than two thousand forty-eight windows, an unnormalized source, an
oversized model query or a nonfinite embedding **fails closed** instead of
silently truncating the source. The model embeds only extracted original
article text and an explicitly labeled title, not generated summarizations,
a PDF interpretation or third-party web responses.

For an **authorized, broker-admitted** one-off read-only scan, choose a
single explicit official version/topic URL directory that fits the
existing limits, for example:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_publisher_html_article_discovery.py \
  --publisher-url-prefix \
  'https://docs.unity.com/en-us/engine/6000.3/manual/visual-effects/' \
  --query 'How do I attach a scene object to a live particle graph?' \
  --include-local-semantic --top 5
~~~

**First use the Raspi resource broker** for CPU and RAM admission; the
optional E5 inference is a model workload. Do not launch it unadmitted
or as a generic fallback for a blocked lease. For a batch of at most
thirty-two questions in the **same** publisher directory, use
`--queries-file`. The directory scope must still be bounded by the
preexisting HTML-original record and byte limits; the entire Unity manual
at once is larger than those limits. Keep each official publisher topic
in a separate query rather than using an artificially wide or guessed
scope. This does not create a new persistent index.

Every returned model candidate uses the original publisher-URL/edition
scope, current acquisition receipt, **full publisher-original SHA**,
current extracted-source revision, unique native KnowMoreDiRT FileDB
identity, exact normalized original article span and its own SHA.
The final full-original/derivative and fresh metadata checks are applied
across **all channels** after every question, as in the preexisting
lexical command. The title-only channel returns a publisher-article
preview but **its ranking came from metadata**, not that passage.
Original HTML containers and E5 vectors never become source-authoritative
claims. Every returned excerpt remains a normalized original-article
passage rather than literal original HTML bytes, and no semantic score
or similarity establishes a factual answer. Neither this scheme nor the
older lexical scan pins an immutable atomic generation across both
SQLite stores and filesystem originals; retain that explicit limitation.

### Measured research pilot and operating cost

A November 28 private single-CPU-only **research pilot**, using the
same pinned local E5 family but not the final independently source-verified
operator, evaluated ten previously frozen Unity documentation questions
across four separately approved publisher topic scopes. It covered 383
publisher HTML articles and 1,477 complete original article windows.
The separate article and catalog-title semantic top-ten lists together
located **eight of ten known supporting originals**; the independently
run older first-unit and full-article lexical lists together located
**five of ten**. Two original documents were still missed by the
semantic top-ten union. Each retrieved known original was independently
checked against its full publisher original, extracted derivative and
native FileDB source identity after the pilot. The pilot did **not**
independently certify every non-gold candidate's source excerpt, and
cannot establish factual answer correctness, exhaustive relevant
documents or general retrieval accuracy.

The cold single-core run consumed approximately eighteen and a half
minutes on Raspi, most of it from the larger Unity interface chapter.

A **separate live read-only operator acceptance** used the actual
`--include-local-semantic` CLI, the installed pinned E5 model,
and complete post-query publisher-original/derived SHA proofs on three
scope batches: Unity visual effects (four archived originals), Unity
lighting (forty-eight), and the **independently frozen prior Blender 4.5
holdout** (twenty-seven). All six predeclared known supporting originals
ranked within ten in both semantic channels; Blender's four expected
sources ranked at article positions **one, one, two, one**. The
acceptance independently rehashed forty-two unique returned originals
and derivatives across the three disjoint scope batches, reconstructed
every returned normalized publisher article excerpt and SHA, rechecked
source-map/complete acquisition receipts and unique native FileDB IDs,
and left all sources and vectors untouched. The original two lexical
channels remain byte-compatible without opting in; synthetic and
real-original revision-change tests continue to reject stale sources.
This establishes a tested **optional discovery channel**, not calibrated
accuracy, semantic truth, a new default ranker or atomic cross-store
generation pinning.
Do not silently promote this expensive on-demand method to default
search or promise quick results over hundreds of publisher documents.
Use short, explicitly chosen source scopes and a query batch when
worth the expense; a future source-revision-pinned vector cache or
native FileDB integration requires separate design and validation,
not a shadow semantic database. The source-indexing workers, original
documents and existing vectors were left untouched.

## Extended Unity six-point-three source manual — bounded original article search

The current original Unity six-point-three manual archive contains **five
hundred seventy-four** approved, already acquired original HTML pages,
totaling about **two hundred seventy-nine megabytes**. The default strict
publisher-article source reader intentionally admits at most five hundred
twelve source files and one hundred twenty-eight mebibytes of originals.
That is not evidence the remaining original pages are missing, and the
default guard is **not** raised automatically.

A new **explicit, local-only** `--extended-approved-scope` switch permits
at most seven hundred sixty-eight already approved first-party
HTML originals and three hundred eighty-four mebibytes of source-byte
reads. The per-file eight-mebibyte limit, owner-approved acquisition
ledger, same HTTPS publisher version directory, safe HTML-article
structure, source-map revision, full original and derivative SHA, native
FileDB original ID and final source-byte reread protections remain in
force. Unknown source documents do not become valid because the
scope limit increased. There is no fallback to an older manual edition,
cross-origin search, download, export or persistent index write.

Before a resource-intensive real scan, obtain and register the owner
project's Raspi resource-broker CPU and memory admission. This example
searches the ENTIRE already archived Unity six-point-three manual
in one ephemeral read-only source-text index, not a preselected
gold-source folder:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_publisher_html_article_discovery.py \
  --publisher-url-prefix 'https://docs.unity.com/en-us/engine/6000.3/manual/' \
  --extended-approved-scope \
  --query 'Find examples of registering and handling UI Toolkit event callbacks.' \
  --top 10 \
  --output '/data/var/knowmoredirt/knowledge-library/search-audit/UNIQUE-PRIVATE-UNITY-ORIGINAL-SEARCH.json'
~~~

The November twenty-eighth real five-question benchmark used five
**previously frozen** Unity source questions that were all absent from
both global first-source-unit lexical top tens; each source URL,
question SHA, original file SHA and native ID was locked before the
new entire-manual result. The enlarged original-article reader
parsed **all five hundred seventy-four** current approved Unity
source HTML pages with **zero skipped**, and returned two of those five
predeclared known original references in its separate top ten
literal/Porter channels: the Shader Graph source and the Running Tests
source. The other three sources remain present and source-SHA-valid,
but did **not** rank in the article top tens. This is a bounded
publisher-specific source-candidate discovery improvement, not
a promise of global native retrieval or factual answer truth.

A separately precommitted, broader *topic-scoped* original HTML
lookup of the approved Unity `lighting-overview/` directory
(48 sources) retrieved the previously missed reflection-probe
source at **literal rank two / Porter rank five**. The
separately precommitted `analysis/` and `uitoolkits/`
broad-topic scans did **not** recover their missing originals
within their top tens. That is a useful navigation route,
not a global search result. The existing unchanged native
summary-vector search returned four of the five original
Unity references within its own first ten positions: URP
GPU Resident Drawer **eighth**, Shader Graph **fourth**,
Running Tests **first**, and UI event examples **third**.
The reflection-probe source was absent from that native
ten, but independently present in the lighting topic.
The current native UI-event query was initially **unavailable
due to an ordinary live SQLite writer lock**, not a
negative ranking; it returned the same source at rank three
on one separately broker-approved read-only pass after
the writer conflict subsided.

The existing source-verified generated-summary-word search
found three of those five current originals in its
separate top ten: URP source **second**, Shader Graph
**second**, and Running Tests **fifth**. The final
independent provenance audit rehashed all five approved
publisher originals and their current extracted derivatives,
checked unique native FileDB identities, and found all
**five** immutable original references in **at least one**
of these separately requested, current original/native or
topic-scoped source readers. These independent source
rank lists must **NEVER** be fused into a fabricated
five-of-five global top-ten ranking, and source presence
is not proof that the document factually answers a
question. The old native/global model score and original
corpus remain unchanged.

A second private independent source proof rehashed every
original publisher HTML and extracted source derivative (all
five hundred seventy-four pairs), verified every source's unique
native FileDB identity, and matched the displayed normalized
source-text excerpts in sixty-one selected originals to exact
current article positions. The source files were not changed.
Publisher HTML source excerpts are not literal HTML bytes or
browser-rendered code/figures, and word matches do not establish
that an answer is complete or correct.

**Important separate model limit:** `--extended-approved-scope`
permits only the larger **lexical original-HTML** input. It is
*not* authority to exceed the pinned E5 model's separate
five-hundred-twelve-original and two-thousand-forty-eight-window
source safety limits. A genuine entire-Unity local semantic
trial exceeded the existing semantic-window capacity and was
**not accepted**. The program now refuses a known over-limit
extended manual with `--include-local-semantic` **before loading
the local model**. Do not raise that safety cap or shard/retry
the refused request merely to manufacture a semantic result.
The local native KMD summary-vector query remains an
independent existing search, not a substitute for the rejected
full-original semantic workload.

Source identities and source-related limitation flags stay
in private Raspi audit reports; never commit the actual original
Unity articles, private owner content or source excerpts to Git.
The extended tier is opt-in and the previous smaller lookup
retains its exact original source coverage rules.

## Original PBRT fourth-edition book chapters — first-party PreTeXt layout

The current optional publisher-scoped archived-HTML reader now supports
the **actual original structure of Physically Based Rendering, fourth
edition**, in addition to the previous strict one-article/one-main HTML
layouts. The PBRT publisher chapters are not wrapped in an HTML
`<article>` or `<main>`. Each contains exactly one
`div.maincontainer`, with sibling `div.pretext-layout-root` text/math
sections. Chapter overviews use one `h1`; their interior chapter
sections use one `h2`. The old reader skipped *all* of these original
documents as having no eligible article container.

The alternative parser is admitted only when the **already approved
source-map publisher URL** belongs to the precise
`https://pbr-book.org/4ed/` directory. No external fetching or
version guessing occurs. Its explicit main-container, distinct
non-nested fragment, correct top-level heading and bounded-structure
checks fail closed on malformed, hidden, ambiguous, wrong-edition or
unsupported HTML. Navigation menus, footers, scripts and hidden
markup remain excluded. Every accepted page is read from the
**current original publisher HTML bytes** and checked against the
approved completed acquisition ledger, source map and derivative
SHA. Each *selected* source is checked again with its unique
native FileDB document ID and exact normalized original article
excerpt offsets. Extracted HTML text is not a browser-rendered
view or a literal byte quotation from the HTML file; do not
infer figure layout or substantive scientific correctness.

For the complete currently archived book on Raspi, under a
resource-broker-admitted bounded CPU run where appropriate:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_publisher_html_article_discovery.py \
  --publisher-url-prefix 'https://pbr-book.org/4ed/' \
  --query 'How does microscopic surface roughness affect material reflections?' \
  --top 10 \
  --output '/data/var/knowmoredirt/knowledge-library/search-audit/NEW-PRIVATE-PBRT-REFERENCE-SEARCH.json'
~~~

For one PBRT section only, supply its narrower complete publisher
directory such as `https://pbr-book.org/4ed/Reflection_Models/`.
There is **no out-of-scope fallback** or cross-publisher rank fusion.
The separate Epic Games original PBR material reference must be
searched in its own approved publisher scope.

A real November twenty-eighth full-byte source test admitted
**all seventy-one** already archived fourth-edition publisher HTML
documents: sixty original book sections and eleven chapter overviews.
The direct HTML source reader previously admitted **none**.
The real bounded publisher-book search processed about twenty
megabytes of currently approved original HTML and verified all
seventy-one parsed chapter sources. It recovered the formerly missed
*Roughness Using Microfacet Theory* chapter at **rank one in both
independent lexical channels**, even with the entire archived
fourth-edition book in scope. An independent source-byte and native
identity readback verified this chapter, the whole book's original
source and derived hashes, and the corresponding Epic first-party
material reference in its separate publisher scope.

The exact *predeclared* five-question, eleven-source multi-positive
benchmark was also rerun against the **unchanged native summary
ranking**. It went from five of five questions with at least one
known original in the top ten to four of five; the rendering-roughness
question now returned neither of its two independently verified
supporting references in that global native top ten. The old result
had one of the two. This indicates genuine **native retrieval
discoverability drift**, not deleted publisher originals and not
proof that unrelated retrieved references are factually wrong.
The scoped source search returned the PBRT roughness chapter at
rank one and the separate Epic PBR reference at rank one in
their own respective publisher subsets. Do **not** combine the two
rank-one positions into an invented global native rank or claim
global semantic recall is repaired.

The earlier frozen benchmark runner also required a backwards-
compatible **hash-only historical baseline reader**: existing
reports intentionally store the question SHA and exact known
relevant original identities rather than exposing full question
text. Comparison now requires their complete matching frozen
gold-file SHA, question SHA, identical ordered source labels and
entire case population. No changed gold query, missing positive or
unlabeled negative can be silently accepted. Historical and
current top-ten and mean known-source recall deltas are separate
comparisons, not calibrated scientific confidence measures.

No source acquisition, third-party upload, model training, vector
rebuild, native score-weight change, live FileDB/source-map update
or interruption of the active summary workers was performed.
The live native multi-source ranking regression still requires
an independently evaluated semantic remedy; meanwhile the
approved original PBRT book is findable through this explicit
read-only publisher search.

## Approved publisher breadcrumb navigation without rank inflation

The original publisher-article search also accepts the **independent**
`--include-approved-parent-links` opt-in. For up to four questions in
one explicitly selected archived publisher URL topic, it preserves the
existing literal and Porter rank lists unchanged (and any separately
opted-in local semantic channels). It follows original publisher
`<article>` or `<main>` **explicit breadcrumb anchors** from their
currently returned technical articles only when the destination is a
proper path-segment ancestor URL within the same declared publisher
scope and has an already completed approved original and derivative
in the current KnowMoreDiRT source-map and native FileDB.

An archived breadcrumb can be inside an HTML `<nav>` subtree **within
the selected original publisher article**. Ordinary article link
discovery intentionally excludes such navigation. The new separate
opt-in reads those explicit source breadcrumbs even without word
overlap, after first checking the complete parent article SHA.
It does **not** traverse site-wide navigation, cross-version source
URLs, off-site destinations, sibling/partial URL aliases, unapproved
files, simulated article content or arbitrary redirects. These links
are not model-generated related pages, not new original semantic ranks,
not factual claims and not evidence that a page is better than an
already-ranked detailed answer.

Every linked overview destination is separately checked using the
existing approved source catalog/receipt, full original publisher
file SHA, derived source SHA and unique current native FileDB original
identity, then **reopened and checked again together** with the
original ranked sources after the entire batch. This detects observed
source changes but does not create an atomic cross-store generation
across separate writer databases. Invalid or incomplete archived
destinations are excluded and the scanned source population's
coverage remains explicitly visible. The unranked breadcrumb appears
only in a separate `approved_original_article_parent_breadcrumbs`
list with the parent evidence and original linking article; neither
the existing rank order nor calibrated score is altered.

Example, only for already archived Unity 6.3 materials articles:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. /data/var/knowmoredirt/semantic-venv/bin/python   scripts/raspi_publisher_html_article_discovery.py   --publisher-url-prefix   'https://docs.unity.com/en-us/engine/6000.3/manual/materials-and-shaders/'   --query 'Avoid stutters while mesh and texture data load from disk'   --top 10 --include-approved-parent-links
~~~

The **real Unity 6.3 source-byte acceptance on November twenty-eighth**
reopened two previously frozen indirect questions. The child article
"Texture and mesh loading" was still ranked fifth/sixth in the separate
legacy lexical lists, and the separate "Introduction to visual
elements and visual tree" technical page was still eighth in one
list. Their expected parent overviews were **not** top-ten ranked
sources. With the breadcrumb opt-in, each ranked child explicitly
linked the correct, already archived **same-version parent overview**
inside the original publisher article navigation. Each parent/child
original and extracted text was independently full-SHA checked with
the approved acquisition receipt, source-map and unique native FileDB
identity. The lexical ranked path lists were independently compared
against their previous results and remained **identical**. Both
overview parents were returned as separately labeled source
navigation, **not** new ranked retrieval hits or validated answers.

Unity documentation may include hundreds of unrelated navigation
anchors embedded in the article layout. The new optional reader
first reduces candidate links to actual **proper original URL
ancestors** from the selected original article, then enforces the
existing hard two-hundred-reference limit. It does not relax the
limit or follow irrelevant same-origin siblings, unapproved pages
or different publisher editions. A hidden or CSS-affected publisher
layout has **not** been independently browser-rendered: the proof is
an original HTML anchor, not visual positioning or user-interface
accessibility.

A breadcrumb link must **not** be promoted into the top ten or
misreported as a new semantic search hit. Compare actual relevant
original paragraphs and the user's objective, not a single labeled
overview, to judge factual answer sufficiency. This explicit
navigational recovery also shows why a benchmark using only one
expected overview source per question can incorrectly penalize an
accurate, more detailed technical article.

The same two frozen Unity questions had **three additional
supporting original article passages** that became evident only after
reading the full ranked publisher documents: the asynchronous
texture-and-mesh loading explanation, the UI Builder visual element
hierarchy explanation, and the independent visual-tree technical
introduction. A *separate, explicitly post-hoc* evidence check
rehashed those three publisher originals, current extracted texts,
exact governing passages and native original FileDB identities. Adding
these as supporting alternatives, **without editing the frozen
single-gold source labels**, changed the old ten-question known-source
top-ten diagnostic from five to **seven** for the existing first-unit
and original-article lexical channels combined, and from eight to
**ten** for the separate optional E5 article/title channels combined.
These are **not blind holdout accuracy results**: the extra labels
were recognized after inspecting search outputs, and neither
completeness of all relevant documents nor factual sufficiency of
the retrieved context was adjudicated. Their practical implication
is that a narrow one-expected-overview benchmark can overstate
the need for a costly new semantic model when the old search
already finds a more directly helpful original technical page.

## Original complete PDF source-section search for later pages

The separate `scripts/raspi_original_fullsection_fts.py` tool provides a
**bounded, opt-in, RAM-only** lexical search over the complete currently
extracted source sections of an explicitly selected folder of already
downloaded PDFs. The existing native vector index, recursive summaries,
original files, first-unit search, and ordinary `grep` remain unchanged.
It is useful when the sought material is on a later page rather than
in an original's opening, particularly while large-library recursive
summary coverage is still incomplete.

Supply an exact **literal subdirectory** ending in `/`, at most eight
questions in one folder, and an unused owner-private JSON output path.
This reader admits no more than sixty-four existing approved PDF
originals, sixteen megabytes of complete extracted UTF-8 source text,
and six thousand bounded page/section windows. It indexes every usable
extracted source unit with independent literal and Porter FTS5 rankings;
long text units use exact-offset overlapping windows. Every scanned
derivative is complete-SHA checked against the current source map.
**Only returned candidates** are full-SHA checked against their
publisher original, current extracted derivative, completed acquisition
receipt and unique native FileDB original identity; they are
reopened and checked again after all the queries. There is no
persistent second database, model load, source download or native write.

Example from the canonical KnowMoreDiRT repo on Raspi (obtain resource
broker admission first when the chosen source scope is large):

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
      /data/var/knowmoredirt/semantic-venv/bin/python \
      scripts/raspi_original_fullsection_fts.py \
      --path-prefix 'ai-agents/2026-evidence-and-grounding/' \
      --query 'computational buffer factual priming' --top 5 \
      --output '/data/var/knowmoredirt/knowledge-library/search-audit/UNIQUE-OWNER-PRIVATE-OUTPUT.json'

For batch queries, use the existing `--queries-file` format, including
an optional `require_source_phrase`. The exact phrase must occur in
the returned current original-derived **body**, not just the title,
a model summary or a different PDF. Returned excerpts have exact
derived-source character coordinates and SHA hashes; a matched
source excerpt is not a verified factual answer or literal PDF-byte
quotation. Source-unit page labels reflect the existing extraction,
not proof of a physical publisher PDF page or actual figure content.
Use the independent PDF original-page verifier when page attribution
matters. Pages with NUL-corrupted extracted glyphs are **explicitly
listed as omitted**. The reader does not claim complete PDF coverage
if any such page was skipped, and never silently incorporates invalid
page text or patches the original.

The November twenty-eighth functional test scanned fifty-five
previously archived research PDFs and 2,812 derived-text source
windows. Three manually preselected phrases from **later original
source pages** were absent from the source-firstunit reader's
restricted results. Complete-section FTS found all three expected
source originals at rank one in **both** independent channels.
All fifty-five scanned extracted derivatives were SHA checked,
and each returned publisher original, derivative, native FileDB
identity and text excerpt was rechecked. Fifteen NUL-corrupt
extracted source units were excluded and disclosed. Two phrases
were independently verified on the original physical PDF pages,
and the third on its physical publisher page by using the
**publisher's actual uppercase figure-caption text** instead
of the query's lowercase spelling. The query inputs remained
unchanged. This is **not** a blind general recall or model
truthfulness benchmark, and a figure-caption match does not
validate the information inside the figure.

The original-PDF physical page count check also runs for each selected
source before its evidence is returned. It compares the actual
publisher-PDF physical page count to the maximum source-unit label
from the current, fully SHA-verified extracted text. If any label
exceeds the original physical page count, the returned original is
**flagged as having invalid cached page labels**, while its verified
source excerpt remains a retrieval candidate. Such labels must
**never** be used as physical-page citations. For example, the
SHA-verified paper *Beyond Logits: Coherent Hallucination Mitigation via
Attention Contrastive Decoding* has **thirty-eight** physical PDF
pages but its current extracted source labels reach **fifty-two**.
The new reader independently exposes this mismatch instead of
silently reporting page fifty-two as a physical publisher page.
Matching page counts are only a boundary check, **not** an independent
verification of any particular physical page or figure. The existing
Poppler original-PDF page verifier remains the separate authority
for a physical-page quote.

Source-map and FileDB are distinct writer-managed stores:
the repeated read-only selected-source checks detect observed
revision changes but cannot atomically pin both stores. Use
the original document when consequential, preserve license and
acquisition rights, and never infer a missing passage from an
omitted corrupted or unverified physical page.

## Read-only original physical PDF glyph search without an earlier stage

The new **raspi_current_original_pdf_glyph_search.py** operator also searches
an already acquired, approved publisher original PDF that has *no previous
private physical-page repair staging receipt*. It complements, but does
not replace, the existing staged-only source-page alternate reader and
ordinary first-page/full-PDF/native search.

The caller names one exact approved original relative PDF path, **one
actual physical publisher PDF page**, a short query and a NEW private
output path. The reader verifies its current complete source-map revision,
completed acquisition receipt, full original publisher PDF bytes and SHA,
complete extracted derivative SHA, unique native FileDB original ID and
actual original physical page count. It checks all of these again after
the source-specific page search. It preserves the separately recorded
publisher publication landing-page URL and raw PDF download URL, which
can legitimately differ. Cached derived page labels are *not*
assumed to be actual publisher PDF page numbers.

The bounded local Ghostscript text is a **provisional candidate**.
A separate Poppler extraction of the SAME verified publisher PDF physical
page can corroborate a literal bounded excerpt, or else a shorter exact
fragment. Such proof verifies only those source characters on that
specific original page. It never verifies the entire machine-extracted
page, visual charts, mathematical layout or scientific conclusions.
A non-corroborated machine excerpt is explicitly provisional, never
an authoritative quotation. The private report has boolean verification
statuses and exact original/derivative SHA; one matching sentence cannot
confer authority on its surrounding machine text. No model, OCR, source
download, source-index change, native write or live repair cutover occurs.

Example in the KnowMoreDiRT repository on Raspi, with resource-broker
admission for the bounded Ghostscript/Poppler CPU task:

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  /data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_current_original_pdf_glyph_search.py \
  'per instance surprisal information gain matched context' \
  --original-path 'ai-agents/2026-evidence-and-grounding/icml-2026-wu26am.pdf' \
  --physical-page 19 \
  --output '/data/var/knowmoredirt/knowledge-library/search-audit/UNIQUE-PRIVATE-PHYSICAL-PAGE-RESULT.json'
~~~

During a source-specific read-only comparison, a previously archived
research PDF with thirty-eight true physical pages had already been
privately staged with correctly numbered page units, despite its old
cached source map reaching label fifty-two. The existing stage still
has damaged physical pages twenty-three and twenty-four. A separate
twenty-page approved original has physical page nineteen damaged in
its text layer, with no earlier repair stage. A bounded original-PDF
Ghostscript preview yielded **candidate text** for all three.
Independent same-page Poppler corroborated a complete selected excerpt
on physical page twenty-four, and an exact short fragment on
physical page twenty-three; the third page remains **provisional**
without source-confirmed words. All original and current extracted
source hashes and native document identities were rechecked before
and after, with no index mutation or external publication.

The source-attestation parser also now returns a literal JSON boolean
for a successful independent same-page verification. Previously it
leaked a Python regular-expression Match object on successful checks,
which made saving the actual source evidence fail. Regression tests
cover both the positive full-excerpt and short-fragment cases.
This is a narrow source-presence discovery and safer provenance
interface, not an independent retrieval-accuracy or visual-fidelity
benchmark. Any persistent repaired derivative still requires a
separate source-version-pinned coordinated authorization.

## Optional third channel: the original publisher first source unit

The earlier two-channel command remains the default. When a query is phrased
using terms **present in a paper's opening** but omitted from its generated
summary, add `--include-source-firstunit` to that same command. It reuses the
existing `FirstUnitRAMIndex` and approved source map to scan a bounded prefix
of **every completed original**, including originals with no generated
summary. It then physically hashes each chosen publisher original and its
full extracted derivative, checks the acquisition receipt and unique native
FileDB document identity, and preserves the independent Porter rank.

Example (single question, with an original-source excerpt included separately):

~~~bash
umask 077
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/data/var/knowmoredirt/semantic-venv/bin/python \
  scripts/raspi_paired_original_discovery.py \
  'How do album-understanding benchmarks use trips and wedding photos?' \
  --top 3 --include-source-firstunit \
  --private-output \
  /data/var/knowmoredirt/knowledge-library/search-audit/NEW-THREE-CHANNEL.json
~~~

Returned first-unit candidates also contain a `literal_query_coverage_review_only`
measurement. It displays exact question-word matches in the attested
first-source-unit excerpt separately from matches in catalog title metadata.
This is useful when a nonsense or weakly relevant OR query returns
candidates; it does not filter them or classify whether a document truly
answers the question. Porter stemming and synonyms can retrieve real sources
with few exact literal words, so absence is not proof of irrelevance.

The separate `raspi_publisher_firstunit_discovery.py` command additionally
offers `--require-source-phrase 'AgentMemRec'` as an *explicit* precision mode.
A batch can use each question's optional `require_source_phrase` key to
check several independent names during one RAM-only corpus scan. This is a
bounded, source-byte-SHA-verified first-unit phrase gate, **not** a
document-wide proof of absence, a relevance classification, or a replacement
for either normal search channel. It never silently changes the ranker, and
a phrase only in the catalog title or on an unsearched later page is
intentionally insufficient. Under concurrent index writes, a persistent
SQLite lock aborts the whole bounded phrase query rather than mislabeling
the original as absent. With this phrase requirement, the existing
`--verify-pdf-previews 1` option can also confirm the **exact matched phrase
and its source context** against the publisher PDF's original physical text
page. The old no-required-phrase mode remains unchanged, and no method
silently claims semantic truth or a verified original image. See
`docs/filesystem_database.md` for usage, limits and source-span evidence.

This option is **significantly slower at cold start**. On the current Raspi
archive it sampled approximately 274 megabytes of original-derived first-unit
text across 17,715 originals before ranking. Its selected excerpts are
SHA-linked to the **current extracted source text** and marked separately
from verified original publisher PDF bytes; physical PDF page verification
requires an additional explicit original-page tool. A generated summary
remains only an optional search hint; a candidate is never an answer to the
research question by itself.

The result keeps the native-passage, summary-root and publisher-first-unit
ranks **independent**, without reranking or inflating a confidence estimate.
At most five sources per channel and fifteen unique originals can be
returned. Every distinct returned original and derivative is physically
rehashed again, and an overlapping original must have identical source
and derivative revisions and native identity. A different revision, missing
approved receipt or document outside the original byte budget causes refusal.
Large PDFs are SHA-streamed as documented above. For multiple questions,
use the existing `raspi_publisher_firstunit_discovery.py --queries-file`
interface instead to amortize its initial first-unit index build; this
three-channel command currently runs a fresh source scan for each query.

A November twenty-sixth original-source comparison used thirteen already
frozen known-positive research questions. The existing two-channel candidate
union contained eleven known original documents among its two top-five
lists. Independently running the existing Porter publisher-firstunit search
found eleven of thirteen, including **both** originals the two-channel union
missed. Counting the *union across those separately executed read-only
searches* therefore covered thirteen of thirteen known supporting documents.
On a separate five-question, eleven-label multi-relevant set, the existing
two-channel union identified eight labels, while publisher-firstunit search
found ten. These are **not** same-snapshot three-channel query tests and
should not be described as a measured unified ranker improvement or
exhaustive relevance evaluation. Two actual live three-channel calls also
verified the previously missing album and overlapping-speech research
originals, including exact original/source SHA, native identity, and final
excerpt offsets. Their original physical PDF first-page passages were
independently checked in separate read-only receipts.

The real single-query cold start was considerable: the archive prefix index
sampled roughly two hundred seventy-four megabytes for 17,715 sources, and
the two actual live three-channel queries required approximately sixty-six
and eighty-three seconds. Do not use it by default for time-critical
questions. Batch original-first-unit questions with its existing batch
interface, or use direct native search or source-name lookup when enough.
Two deliberately unanswerable-looking queries nevertheless produced other
OR-matched candidates; a populated result alone is not an answer.

If a physical PDF page is needed, the **same third-channel query** accepts
`--verify-firstunit-pdf-pages 1` (up to three). This asks the existing
publisher-PDF verifier to independently read the ranked PDF originals and
compare the selected page excerpt to the physical page. It reports the number
actually confirmed and leaves other pages explicitly unverified. A correct
physical page citation is still **not proof** that the paper entails the
requested factual proposition. This check is optional and adds work; when
omitted, the first-source-unit page label remains derived-text-only.

The original first-unit text can miss important facts on later pages, tables,
figures and images. It is a **bounded original-source discovery complement**,
not a full-document search or proof that the source entails a suggested answer.
Nonsensical queries containing common words can still return other documents
because independent lexical candidate discovery uses an OR search; an empty
or populated candidate set is **not** a verified unanswerability judgment.

## Current evidence and limitations

On November twenty-sixth an **independent thirteen-question, source-verified
known-positive set** created November twentieth was replayed against both
current search readers. Both the native source-verifying search and the
Porter summary lexical search contained the known source among their first
five for **nine of thirteen** questions. Their combined sets contained
the known source for **eleven of thirteen**. This demonstrates useful
complementarity, not superior relevance ranking, universal completeness,
or an unbiased factual-answer-quality estimate. Other retrieved originals
were not exhaustively judged irrelevant, and a larger union shows more
candidates at the cost of inspection and additional physical hashing.

The full paired end-to-end replay separately verified **all thirteen**
frozen queries against the real current source archives. It returned the
previously known original in eleven of thirteen cases, with every one of
the one hundred twenty-one distinct returned original-document instances
independently rehashed after both channels. The first run recorded three
real failures: a transient read-only SQLite writer lock and two publisher
PDFs over the former sixty-four-mebibyte original-file limit. The bounded
SQLite read retry and independent streamed original limit fix were tested,
and exactly those three previously failed queries were rerun without erasing
the first failure receipts. The repaired results have their own private
frozen-query and publisher-revision-verified evidence report.

A further **older** multi-relevant-original set, frozen before this paired
tool existed, has five questions and eleven known supporting original
labels. The native-only channel returned seven of those eleven labels,
the separate summary-lexical channel eight, and the union eight. All thirty-
six returned original-document instances were independently byte-checked.
This demonstrates no universal gain from combining the channels and
shows that both can miss relevant material. In particular, a materials
roughness question missed both previously verified originals. This is a
specific remaining discovery-quality gap, not proof that the papers were
absent or irrelevant. It is important to preserve the distinction between
**candidate recall among predeclared originals** and genuine verified
answers, and between the union of two top-five lists and one fused top-five
ranking.

These results and the source checks are retained privately under Raspi's
restricted search-audit tree, not committed with the project source.

No immutable, atomic source-generation snapshot is pinned across the
separate canonical SQLite stores. Verification is fresh at response time,
but later writer changes remain possible. This is a point-in-time
original-source discovery tool and is **not approved** to replace the
installed default search path without a broader held-out relevance,
incorrect-source and edition-scope evaluation.

## Reproducible tests

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests/filesystem_database:. \
python3 -m unittest -q \
  tests.filesystem_database.test_paired_original_discovery \
  tests.filesystem_database.test_summary_lexical_discovery \
  tests.filesystem_database.test_recent_source_tree_audit
~~~

The fixtures cover two-channel rank preservation, complementary source
identities, duplicate/contradictory SHA rejection, real original and
derivative byte changes, source-map revision changes during the final hash,
ledger changes, native FileDB identity mismatch,
intentionally skipped native hashes for independently rehashed large
files, distinct original streaming/derivative limits, one known SQLite busy
retry, no retry for unrelated database errors, and unsafe path rejection. The actual corpus replay is separate from
the synthetic tests and must not be described as running merely because
they pass.
