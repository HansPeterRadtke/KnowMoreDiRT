# Explicit source-evidence conjunction candidate

This opt-in Python helper addresses the representational limitation of
whole-claim source-local yes/no/unknown assessment. For a conjunction,
neither individual passage may establish the whole expression even when
the passages together establish every constituent claim.

The caller supplies **two to four fully scoped atomic claims**, joined by
AND, and one to four supplied evidence entries using the existing
source-claim-assessment source format. There is no automatic sentence
decomposition or quantifier, disjunction, implication, coreference,
temporal or nested-scope reasoning. A caller must separately establish
that the explicit conjunction faithfully represents the intended
question, including its subject, entity roles, units, metric, qualifier,
world, time and version. Do not split conditions out of their scope.

```python
import hashlib
from file_system_catalog.source_claim_conjunction import (
    prepare_conjunction, aggregate_conjunction,
)

def fixture(text):
    return {"kind": "synthetic_fixture", "title": "Synthetic example",
            "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}

atoms = [
    {"id": "metric", "claim": "Experiment R reported 86.1 percent."},
    {"id": "scope", "claim": "Experiment R excluded spontaneous speech."},
]
sources = {
    "p": fixture("Experiment R reported 86.1 percent."),
    "q": fixture("Experiment R excluded spontaneous speech."),
}
plan = prepare_conjunction("example", atoms, sources)

# These four labels are manually supplied demonstration data.
# A real caller must independently verify each claim/passage relation.
judgments = [
    {**cell, "relation": relation}
    for cell, relation in zip(
        plan["cells"], ["yes", "unknown", "unknown", "yes"], strict=True
    )
]
result = aggregate_conjunction("example", atoms, sources, judgments)
assert result["candidate_label"] == "supports"
assert result["support_evidence_ids"] == ["p", "q"]
assert not result["scope_and_semantic_judgments_independently_verified"]
assert not result["safe_to_cutover_live"]
```

The plan binds the case identifier, ordered exact atom text, sorted
evidence identifiers and source identity fingerprints. Publisher spans
include the original and derivative digests, exact physical page,
reading-order page digest, normalized offsets, URL, path, title and
exact supplied text digest. Synthetic entries remain synthetic. Each
matrix cell binds the plan and the two identifiers. All cells must be
returned exactly once, with a matching digest and an explicit valid
relation. Changed inputs, missing, stale, duplicate or out-of-scope
cells raise instead of silently turning into unknown. An exact repeated
source identity under two aliases is rejected. At most sixteen cells
and nine thousand source-text characters are admitted.

For AND, support requires at least one affirmative source for every
atom, and refutation requires an explicit incompatible assertion for
at least one atom. These two proof directions are retained separately.
If both are present the result is conflict; if neither is present it
is insufficient. Refutation of one conjunct refutes the conjunction
even if another is unknown; per-atom conflict and missing information
remain visible. The top-level support set is empty until every atom
has supporting evidence. The proof sets are unions of supplied
candidate witnesses, not minimal proof sets, vote counts or independent
corroboration. An identical source may support multiple atoms.

This is conditional evidence algebra, not validation of the judgments.
A digest is not a signature, an inference receipt, or a new live
source attestation. Verify publisher originals through the existing
read-only current-source attestation tool, and require separate
semantic assessment and review. A fabricated but correctly bound
judgment can still be wrong. A source may internally conflict or contain
both relevant and irrelevant material; the existing single-source
yes/no/unknown label cannot represent every such case. Do not use this
helper to suppress or rewrite contradictory original passages.

No model calls are made. No live search defaults, ranking, model
prompts, benchmark runner, database, index, or source file is modified.
Whole-claim pairwise assessment remains available unchanged. Compare
explicit composition with joint-context assessment on independent
article-disjoint labels, with exact source revisions and matched total
inference cost; count missing, invalid and conflicting cases. The
number of required source-local judgments grows with atoms times
sources, so no cost advantage is asserted.

Regression:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests/filesystem_database \
  python3 -B -m unittest test_source_claim_conjunction \
    test_source_claim_assessment test_source_claim_dataset_provenance -v
```
