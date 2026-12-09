# Read-only source-linked claim review for recursive summaries

The offline Knowledge Library uses recursive summaries to **find originals**.
Those generated summaries are not guaranteed factual evidence. A review of the
SciNet research paper found a real failure mode: a task-qualified low percentage
was generalized to all tasks, an author-reported percentage lost its experiment
conditions, and a *predicted* GPU benefit was phrased as a measured improvement.

This diagnostic adds source-linked **review candidates**, not automatically
corrected science or a replacement summarizer. It makes the original passages
quick to inspect while preserving all native summary vectors and worker state.
It does **not** need an Internet connection, LLM request, new publication,
new source ingestion, database copy, new indexing job or service restart.

## Run on the existing Raspi files

On Raspi, from /data/src/github/KnowMoreDiRT:

~~~bash
umask 077
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. nice -n 10 python3 \
  scripts/raspi_summary_claim_evidence.py \
  --all-nodes \
  --original-path 'ai-agents/agent-reliability-and-automation/2026-scinet-evaluating-ai-agents-in-relation-aware-scientific-literature-retrieval-0acf27acce.pdf' \
  --output '/data/var/knowmoredirt/knowledge-library/search-audit/SCINET-CLAIM-REVIEW-UNIQUE.json'
~~~

Use a **fresh** private output path each time; an existing file is rejected.
The output file has restrictive owner-only permissions. The default review excerpts include up to two thousand characters around each matched original-source anchor so a figure and its nearby experimental setup can be read together. Use --context-chars to request a shorter review between one hundred and sixty and two thousand characters; this changes context shown, not the original source or summary. The CLI prints only
where it saved the review and how many candidates need inspection. The full
source excerpts and source identity hashes are in the private JSON file.
For independently constructed fixtures, the original-root, derived-root,
source-map, native-db, and completed-ledger arguments are explicit overrides.

By default, only the **document-root** summary is screened. The optional
--all-nodes flag also screens each current child and parent summary against
**only that node's exact original-text interval**, retaining global source
character positions and SHA digests. This exposes where a dropped qualifier
first entered the recursive summary chain. At most sixty-four nodes are
admitted by default; if the current tree has more, the command rejects
rather than silently reporting a partial review. The explicit
--maximum-reviewed-nodes parameter may be set up to one hundred and twenty-eight.

The program checks (and then checks again) the approved publisher-original
SHA, current extracted-text SHA, native FileDB document identity, every
summary node and embedding, complete recursive parent-child spans, and the
exact current root summary revision. It uses read-only SQLite connections
and refuses symlink/path-escape source paths. This is a point-in-time check:
another worker may update an index or original **after** the review finishes.

## Interpret review candidates, not scores of correctness

The numeric locator distinguishes **four** source-text forms. An
**exact_percent_text** match includes the same percent-sign literal as a
generated claim. A **numerically_equivalent_percent_text** match has the
same numeric value with different decimal precision, such as `0%` and
`0.0%`. A **spelled_percent_unit** match occurs when the publisher writes
`39.5 percent` or `39,5 per cent` but a generated summary uses `39.5%`.
The percent word must be complete, immediately follow the numeric value
apart from whitespace, and have the same decimal value: an unrelated
`139.5`, `39.5 percentile`, or number on another summary-node interval is
not a percent-unit match. The source locator reports the existing cautious
`different_numeric_format_same_percent_value_verify_context` status,
with the new explicit field
`source_percent_word_unit_present_at_matched_value: true`. This removes
false **missing-unit** review alarms from correctly spelled academic prose;
it does **not** prove the same subject, sample, metric, denominator, or
experiment was described. The `source_percent_symbol_present_at_matched_value`
field remains false for spelled units, because the publisher printed a word.

A **percentage_point_unit** match explicitly distinguishes
a publisher's `39.3 pp` or `39.3 percentage points` from a generated
`39.3%` rate. It has a separate
`percentage_point_unit_not_percent_rate_review` status and high-priority
`original_percentage_points_vs_percent_metric_review` cue.
The bounded numeric locator accepts equivalent decimal spellings, requires a
complete unit token within the same original summary-node source interval,
and will not infer units from a later paragraph or unrelated page. An actual
percent sign or spelled-out percent rate takes precedence if also found in
that node, but a coincident percentage elsewhere still does not prove that
the generated metric has correct attribution. This is **not** an automatic
error verdict, summary suppression, or a conversion from percentage
points to retention rates.

The direct approved publisher example is *When Charts Deceive Web Agents*.
Its physical PDF page fourteen, Table 4, prints an absolute difference
in clean versus misleading-chart success of 39.3 percentage points for
Default and 40.0 percentage points for Playbook, with numerators of
112/140 versus 57/140 and 116/140 versus 60/140, respectively. On
physical page fifteen the authors discuss this gap and state that the
paired comparison found no statistically reliable change. A current
generated source-summary node incorrectly calls these figures clean-success
**retention percentages**. The read-only review flags the unit for separate
metric and denominator validation without rewriting or deleting the
original machine summary. Keep its current private source-review evidence
and publisher physical-page proof in the KMD search-audit historical index.

A **bare_number_no_unit** match remains only a number without a percent
sign *or* spelled percentage unit, sometimes because a PDF table prints
its unit in the column heading. Such numbers still require extra
table-heading, row, subject, unit and experiment review. All four match
kinds remain **source-navigation candidates only**, never factual approval
of a generated summary. Values absent from text may occur solely in a
publisher figure and remain unresolved, not automatically false. Source
positions, SHA hashes and node-span boundaries remain unchanged.

The quantified_summary_claim label means a generated summary contains a
percentage. The reviewer locates identical numeric text in the verified
extracted original and shows nearby words and page/source-unit labels.
A matching number **does not** establish that the task, metric, model,
control, sample size or attribution is the same. In particular, an
abstract's number can require qualifications from another section or
from a rendered figure.

### Optional original-table row attribution check

For a particular paper with an explicitly confirmed model or subject label,
add `--focus-subject-label 'AgentMemRec'` to the read-only command above.
Use the `--all-nodes` option to inspect child summaries as well as the root.
This **does not infer a label automatically** from a model output or a paper
title. It uses the reviewer-supplied string as literal text and only
screens quantified claims that contain that same focus label.

For a PDF table numeric cell without a percent sign, the extra
`original_extracted_table_row_attribution_candidates` records the closest
actual extracted-source line around the matched number, its original
character offsets, exact content SHA and physical page *label*. It also
indicates whether the focus label appeared immediately **before** that
number on the same extracted line. If not, the result is a prompt for
checking the source table's row and column labels—not proof of an error.
A table can have several side-by-side columns, wrapped rows, or a missing
text layer. Even seeing the label nearby does not establish the right
metric, unit or experiment; a complete original PDF layout review is
required for a consequential scientific statement.

This check exposed a real case in the already archived research paper
*Agent Memory as Recommendation*: a generated child summary associates
**80.3% LoCoMo accuracy** with AgentMemRec, but the original paper's
Table 2 (physical page eight) places the copied 80.3 result on **T-Mem's**
row. The paper reports **77.0** for AgentMemRec with optional write-time
records and **77.4** for its T-Mem reproduction, while **83.2** is its
LongMemEval-S result on all five hundred questions. These numbers are
paper-reported results, not tests on the owner's agent. The review now
locates the numerical values and distinct row text without ever replacing
the live native summary. The verified source-specific correction and exact
publisher-document SHA are retained in the private evidence index.

The new hints are **not** false-claim classifications: a row whose subject
is missing from the local line can be valid because of table formatting,
and a matching string can be unrelated in a parallel column. The output
always retains `automatic_truth_verdict: NONE`. The program leaves the
canonical FileDB, source-map, generated summaries and embedding vectors
unchanged and never accesses a remote language model.

The possible_forecast_reported_as_result label is narrower: an unqualified
GPU performance sentence has a nearby original mention of improving
throughput **conditionally**. It flags an important comparison for review,
but never asserts that the paper has no other measured GPU result. A source
that merely uses a GPU for training or embeddings is not necessarily
evidence of faster relational retrieval.

If a percentage is not found in the extracted text, the status is
not_found_in_extracted_text_check_original_figures, **not** "false".
When the original text near a matched number uses an explicit qualifier,
the output now supplies a short, separately hashed and offset-linked
**possible_missing_qualification_review_cues** array. These are lexical
review hints, not assertions that the summary lost a meaningful condition.
The cue must be within two hundred and forty source characters of the
specific match, even when the displayed evidence has a larger context.
This proximity limit is a review heuristic, not semantic attribution.
For direct numeric bounds such as "up to", "at most", and "at least",
the reviewer now checks the specific percentage occurrence: only a bound
immediately before that original number becomes a direct-prefix cue, and
its literal preservation is checked at the corresponding summary number.
A bound on another number in the same sentence does not satisfy this
check. Repeated equal values retain distinct summary offsets. Other
nearby qualifiers remain context-review hints. Equivalent wording and
metric attribution still require interpretation of the original.

Compact new-completion review receipts preserve qualification locator
offsets and hashes without copying private source phrases or generated
claim text. The direct numeric qualification count counts review cues,
not distinct false facts; its scope is lexical and the underlying
numeric occurrence status remains separate. These checks do not modify
existing summary text, search rankings, or original files.

The original PDF may present the number only in a figure, table or
illustration. Source-unit labels are taken from the marker containing the
actual matched anchor, not merely from the beginning of a cross-page
excerpt. PDF page markers are not automatically verified against rendered
page images. For a consequential claim, inspect the actual original,
including figures, and retain the human or agent review separately.

The library never changes native summaries, original files, source-map
rows, embeddings, rankings, source permissions or acquisition rights in
this command. Flags do not silently suppress search results or make claims
of certainty. The still-unfinished work is a separately validated,
provenance-preserving way to *improve generation itself* without
invalidating an already active prompt-versioned summary index.

## Tests and repeatable verification

~~~bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python3 -m unittest -q \
  tests.filesystem_database.test_summary_claim_evidence \
  tests.filesystem_database.test_recent_source_tree_audit
~~~

The synthetic tests include exact source-row attribution candidates, literal
reviewer-supplied subject labels, child-span isolation, correct quantified
observations, conditional GPU claims, missing figure-only numbers, original-byte changes, untrusted
source instructions, decimal percentages, bounded output, exact excerpt
SHAs and correct page labels. The real SciNet run may identify multiple
**candidates**; the independent PDF semantic audit remains necessary to
judge actual drift. The program is a source-linked triage tool, not a
full-corpus accuracy estimate.

Recent private comparative evidence is kept in the existing Raspi
/data/var/knowmoredirt/knowledge-library/search-audit tree. Do not commit
publisher PDF bytes, private owner recordings, raw private research text
or the review JSON files to the code repository.

## Publisher-original physical PDF metric row review

A generated research summary can assign the correct-looking percentage to
**the wrong model**. This was observed in the already approved original
*Agent Memory as Recommendation*: a current native child summary claims
`AgentMemRec ... LoCoMo (80.3% accuracy)`. The published paper's original
physical PDF Table 2, page eight, prints **T-Mem∗ 80.3** under LoCoMo,
**AgentMemRec† 77.0** under LoCoMo, and **T-Mem, reprod. 77.4**. Its separate
LongMemEval-S column prints **AgentMemRec 83.2**. Copied figures, reproduced
figures and the authors' write-time-record protocol differ. The generated
child summary's numeric match alone was therefore insufficient evidence.

The optional source-byte-pinned table reviewer reports the **actual word
coordinates from the physical PDF text layer**, rather than accepting a
similar number anywhere in the extracted document as support. This gives
agents a reproducible source document and model-to-number review cue **before
repeating a scientific performance claim**. On Raspi, run from the canonical
KnowMoreDiRT repository:

~~~bash
umask 077
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python3 \
  scripts/raspi_physical_pdf_metric_claim_review.py \
  --original-path 'money-and-business/ai-agent-business-research-2025-2026/ai-sales-marketing-and-conversion/2026-agent-memory-as-recommendation-recommender-system-design-for-long-term-memory-of-llm-agent-2610-34673.pdf' \
  --physical-page 8 \
  --focus-model 'AgentMemRec' \
  --other-model 'T-Mem' --other-model 'T-Mem, reprod.' \
  --metric-heading 'LoCoMo' --metric-heading 'LongMemEval-S' \
  --comparison-number 77.0 --comparison-number 77.4 \
  --output '/data/var/knowmoredirt/knowledge-library/search-audit/MY-UNIQUE-OWNER-ONLY-NUMERIC-REVIEW.json'
~~~

The output path must be a **new private JSON file** and is created with
restricted permissions; do not replace an existing review. For each current
numeric claim containing the explicitly named focus model, the tool ties
that text to the exact current **native summary-node ID, native summary SHA,
original-source span, publisher-original SHA and derived-source SHA**. It
checks the whole current recursive native source graph, independently rehashes
the approved original using the same open file description that Poppler reads
and scans one bounded **physical PDF page**. It then checks the original/native
graph **again** after the page scan and refuses to save evidence if the
revision moved. It never changes the live database, embeddings, original,
summary, worker, model or underlying search ranking; the only write is the
requested owner-only evidence file.

The physical page is represented as individual word bounding boxes with a
page-size and text-layer hash. The `source_geometry_review_cue` identifies
whether a reported percentage has a nearby named model or another explicitly
named model on its **physical horizontal row**. Optional, explicitly supplied
`--metric-heading` names additionally look for the closest printed heading
**above** the numerical cell. The competing headings are retained so a
reader can detect ambiguities: duplicate mentions in the abstract are not
assumed to be the current column heading, and closeness does not establish
the experimental protocol. For the recorded Table 2 of *Agent Memory as
Recommendation*, both the physical **model row** and the likely **metric
column** are recoverable: AgentMemRec/LongMemEval-S/83.2,
T-Mem/LoCoMo/80.3, AgentMemRec/LoCoMo/77.0, and the reproduced
T-Mem/LoCoMo/77.4. These are readings of the current approved original
text layer, not independent reproduction of the paper's measurements. This is a **review cue**, not a
claim that the model, metric, exact method or statistical experiment is proven:
there may be several tables, parallel columns, formatting errors, repeated
numbers, footnote qualifications and image-only text. A number printed too far
from a model gives the conservative cue
`named_model_only_far_left_same_horizontal_row_review_full_wide_table_and_metric_column`
instead of a false error judgment. For example, the independently reviewed
*LATMiX* original (physical page thirty-two) prints 99.49 for its LATMiX-LU
row near the far-right average recovery column. With
`--metric-heading Recovery` and `--metric-heading Accuracy`, the reader can
also identify the most plausible original column heading. It still only
exposes the distant same-row hint and does **not** automatically approve or
reject the corresponding generated summary. A correct source number can be
hundreds of PDF points away from its model in a wide table, and a different
model may share the same horizontal row in two side-by-side tables. Both paper-reported statements must still be
read with the original column headings, dataset, evaluation protocol and
source footnotes. Images, embedded figure lettering and scientific truth
cannot be established from a Poppler text layer alone.

The tool requires the already completed original in the owner-approved
acquisition ledger, a unique source-map original and unique native FileDB
identity, and a current complete source-linked native summary graph. It does
not search or acquire new papers. Supplying a wrong original path, unapproved
revision, symlink, altered source SHA, old native summary graph or non-PDF
source fails closed. Result status `NOT_ASSESSED` is intentional and must not
be silently converted to automatic true/false classifications or rewritten
summary vectors. A verified incorrect summary is **not yet corrected in the
live index**; any replacement must go through a separate versioned, safely
quiesced current-source summarization and vector update pipeline.

### Production library model access

The Raspi recursive summary workers explicitly require their enrolled
Knowledge Library project's shared Thor Q4 booking. Their systemd units set
`KMD_LIBRARY_Q4_BOOKED=1`; the transport accepts only the configured Q4
endpoint and permitted routes, reads the private current-generation
credential maintained by the Infra control-only service, and refuses stale
or wrong-project credentials, redirects, alternate endpoints, and retries
of uncertain booked transport calls. The worker's exact prompt token
accounting and full source coverage remain unchanged. Other generic KMD
deployments retain their existing configuration when the opt-in is absent.

### Access failure is not a source failure

A missing or stale credential may be awaited for a bounded interval
before dispatching a request. Explicit authentication refusals (HTTP 401
or 403) are recorded privately against the exact shared booking and its
generation; that generation is then fenced before any new model request.
The record contains no credential or source text. A worker pauses at the
document boundary rather than converting missing/refused access into
hundreds of unrelated document retry failures. Existing complete source
trees remain eligible for ordinary import, and original-source search
does not depend on the language-model grant. The controller does not
request a replacement merely to evade a refusal. A confirmed independently
admitted new generation is a separate grant. The broker owner must
verify any same-generation recovery before archiving the refusal evidence.
No legacy route, alternate model, or anonymous retry is permitted.

### Numeric glyph and decimal review

Signed and leading-decimal percentages retain their magnitude and sign.
An extracted `.99%` is numerically equivalent to `0.99%`, never to
`99%`. If an integer percentage lacks a same-value source-unit match,
a leading-decimal text-layer candidate with the same digits is prioritized
ahead of unrelated bare numbers in citations or tables. This is explicitly
a different-magnitude review cue, not numerical equivalence. Inspect the
rendered original page before changing or excluding any generated claim.
For example, the archived *Large Language Models in Cybersecurity*,
physical page 189, visibly prints 99%, although Poppler extracts .99%.
The visible publisher wording is an author statement, not an independently
replicated error-rate measurement. Source-interval boundaries, full-source
identity checks and the no-automatic-truth-verdict rule remain in force.

## Explicit-duration locator spelling and acronym safeguards

The optional root-duration scan recognizes spelling variants within
the same time unit (milliseconds, seconds, minutes, hours), with the
same printed numeric value and textual rate context, as a distinct
`same_numeric_value_equivalent_unit_spelling_and_rate_in_extracted_original`
status. The exact matched source substring digest and offsets are
retained. A spelling-equivalent match is not a byte-identical unit
literal or proof of experimental attribution. An exact unit spelling
takes priority when available. Rate differences remain review cues;
unit conversions and GPU-hour versus elapsed-hour distinctions remain
separate. The narrow uppercase SEC exclusion applies when a following
filing-related form or noun identifies the regulator, not to genuine
upper-case duration abbreviations in other contexts. This prevents
counts of SEC 10-K filings from being reported as seconds. The scanner
does not infer correctness of a video duration, generation runtime,
training cost or other quantitative claim from a number match.
