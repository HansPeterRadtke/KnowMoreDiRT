"""Opt-in composition of an explicitly structured conjunction of source claims.

The caller supplies complete, fully scoped atomic claims; this is NOT a natural
language parser, semantic verifier, or source-byte attestation. Each judgment
is bound to the exact supplied claim and evidence revision. A matching digest
detects accidental input/revision mismatch, not malicious fabrication or proof
of a model call. No model, original file, database, or live retrieval is changed.
"""
from __future__ import annotations

import hashlib
import json

from .source_claim_assessment import (
    _identifier, _text, validate_sources,
)

_SCHEMA = "kmd.explicit_source_conjunction.v1"
_PDF_KEYS = (
    "source_path", "source_url", "original_sha256", "derived_sha256",
    "physical_page", "page_text_sha256", "start_char", "end_char",
)
_RELATIONS = ("yes", "no", "unknown")


def _hash(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _source_identity(source: dict) -> str:
    # validate_sources has already checked the exact text digest and metadata.
    # Include the title (which is presented to the semantic judge) and the
    # publisher revision and span; ignore unrelated caller annotations.
    fields = {k: source[k] for k in ("kind", "title", "sha256")}
    if source["kind"] == "publisher_pdf_reading_order_span":
        fields.update({k: source[k] for k in _PDF_KEYS})
    return _hash(fields)


def prepare_conjunction(case_id: str, atoms: list[dict], sources: dict) -> dict:
    """Return a deterministic bounded complete matrix of exact cell bindings.

    The expression is defined by the supplied atoms ANDed together, rather
    than by decomposing an arbitrary parent sentence. Every atom must itself
    preserve all relevant subject, metric, qualifier, world, version and time
    scope. The caller must independently verify original source bytes and
    semantic applicability before drawing any factual conclusion.
    """
    if not _identifier(case_id) or not isinstance(atoms, list) or not 2 <= len(atoms) <= 4:
        raise ValueError("expected an explicit conjunction of two to four atoms")
    ids = set()
    claims = set()
    clean_atoms = []
    for atom in atoms:
        if (not isinstance(atom, dict) or set(atom) != {"id", "claim"}
                or not _identifier(atom["id"]) or not _text(atom["claim"], 1000)
                or atom["id"] in ids or atom["claim"] in claims):
            raise ValueError("invalid or duplicate explicit conjunct")
        ids.add(atom["id"])
        claims.add(atom["claim"])
        clean_atoms.append({"id": atom["id"], "claim": atom["claim"]})
    if not isinstance(sources, dict) or not 1 <= len(sources) <= 4:
        raise ValueError("expected one to four supplied sources")
    validate_sources(sources)
    if sum(len(s["text"]) for s in sources.values()) > 9000:
        raise ValueError("unbounded evidence context")
    evidence = [{"id": k, "source_binding_sha256": _source_identity(sources[k])}
                for k in sorted(sources)]
    if len({s["source_binding_sha256"] for s in evidence}) != len(evidence):
        raise ValueError("duplicate exact source identity")
    plan = {"schema": _SCHEMA, "operator": "and", "case_id": case_id,
            "atoms": clean_atoms, "evidence": evidence}
    plan_sha = _hash(plan)
    cells = []
    for a in clean_atoms:
        for e in evidence:
            pair = {"atom_id": a["id"], "evidence_id": e["id"]}
            cells.append({**pair, "binding_sha256": _hash({
                "schema": _SCHEMA, "plan_sha256": plan_sha, **pair})})
    return {**plan, "plan_sha256": plan_sha, "cells": cells}


def aggregate_conjunction(case_id: str, atoms: list[dict], sources: dict,
                          judgments: list[dict]) -> dict:
    """Combine exact source-local candidate judgments, failing on missing cells.

    Conjunction support requires affirmative evidence for EVERY atom; one
    explicitly refuted atom is sufficient for refutation. Keep both proof
    directions when present, and retain every atom's unresolved/conflicting
    evidence. Missing or invalid judgments raise, whereas an explicitly
    returned 'unknown' is valid insufficient information. This algebra is
    conditional on correct, scope-matched atoms and judgments.
    """
    plan = prepare_conjunction(case_id, atoms, sources)
    expected = {(c["atom_id"], c["evidence_id"]): c["binding_sha256"]
                for c in plan["cells"]}
    if not isinstance(judgments, list) or len(judgments) != len(expected):
        raise ValueError("incomplete or oversized conjunction judgment matrix")
    relations = {}
    for j in judgments:
        if (not isinstance(j, dict)
                or set(j) != {"atom_id", "evidence_id", "binding_sha256", "relation"}
                or not _identifier(j["atom_id"]) or not _identifier(j["evidence_id"])
                or not isinstance(j["relation"], str) or j["relation"] not in _RELATIONS):
            raise ValueError("invalid conjunction judgment")
        key = (j["atom_id"], j["evidence_id"])
        if key not in expected or key in relations or j["binding_sha256"] != expected[key]:
            raise ValueError("duplicate, stale, or out-of-scope conjunction judgment")
        relations[key] = j["relation"]
    if set(relations) != set(expected):
        raise ValueError("incomplete conjunction judgment matrix")

    evidence_ids = [s["id"] for s in plan["evidence"]]
    per_atom = []
    for a in plan["atoms"]:
        aid = a["id"]
        yes = [e for e in evidence_ids if relations[aid, e] == "yes"]
        no = [e for e in evidence_ids if relations[aid, e] == "no"]
        unknown = [e for e in evidence_ids if relations[aid, e] == "unknown"]
        label = ("conflict" if yes and no else "supports" if yes else
                 "contradicts" if no else "insufficient")
        per_atom.append({"atom_id": aid, "candidate_label": label,
                         "support_evidence_ids": yes, "refutation_evidence_ids": no,
                         "unknown_evidence_ids": unknown})
    supported = all(a["support_evidence_ids"] for a in per_atom)
    refuted = any(a["refutation_evidence_ids"] for a in per_atom)
    support = [e for e in evidence_ids if supported and
               any(e in a["support_evidence_ids"] for a in per_atom)]
    refutation = [e for e in evidence_ids if
                  any(e in a["refutation_evidence_ids"] for a in per_atom)]
    return {
        "schema": _SCHEMA,
        "plan_sha256": plan["plan_sha256"],
        "candidate_label": ("conflict" if supported and refuted else
                            "supports" if supported else
                            "contradicts" if refuted else "insufficient"),
        "support_evidence_ids": support,
        "refutation_evidence_ids": refutation,
        "atoms": per_atom,
        "unestablished_atom_ids": [a["atom_id"] for a in per_atom
                                   if not a["support_evidence_ids"]],
        "scope_and_semantic_judgments_independently_verified": False,
        "original_bytes_reverified_by_composition": False,
        "safe_to_cutover_live": False,
    }
