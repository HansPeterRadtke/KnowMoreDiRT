"""Bounded provenance gates and review-only triage for NEW indexed originals.

Input is a previously SHA-verified incremental current source-completion
journal; conclusions are about current source identity and candidate
quantitative claims, not model answer truth, physics, visual figures or
complete retrieval accuracy. No document or native FileDB mutation.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import re

SOURCE_JOURNAL = "kmd.private_incremental_current_source_summary_provenance_cursor_batch.v1"
CURRENT_CLAIM = "kmd.current_original_root_claim_evidence_review.v1"
SUMMARY_SCHEMA = "kmd.private_new_completion_quantitative_source_qa.v1"
SHA = re.compile(r"[0-9a-f]{64}\Z")
MAX_ORIGINALS = 12
MAX_NODES = 64
MAX_CLAIMS_PER_NODE = 40
MAX_CLAIMS_TOTAL = 512

REVIEW_RISK = {
    "not_found_in_extracted_text_check_original_figures":
        "publisher_figure_or_missing_extracted_text_review",
    "number_without_percent_symbol_check_original_table_or_figure_unit":
        "original_table_unit_and_subject_review",
    "percentage_point_unit_not_percent_rate_review":
        "original_percentage_points_vs_percent_metric_review",
    "different_decimal_magnitude_check_original_render":
        "original_numeric_glyph_and_decimal_magnitude_review",
    "conditional_language_in_candidate_source_passage":
        "original_qualifier_or_forecast_review",
    "different_numeric_format_same_percent_value_verify_context":
        "percent_format_source_context_review",
    "exact_numeric_text_occurs_in_extracted_source":
        "numeric_literal_found_attribution_not_verified",
}


def _valid_sha(value: object) -> bool:
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _safe_original(path: object) -> bool:
    return (
        isinstance(path, str) and 1 <= len(path) <= 1400
        and not path.startswith("/") and "\\" not in path and "\x00" not in path
        and all(part not in ("", ".", "..") for part in path.split("/"))
        and path.endswith((".pdf", ".html", ".txt", ".md", ".xlsx", ".skill", ".zip"))
    )


@dataclass(frozen=True)
class FrozenCompletion:
    original_path: str
    original_sha256: str
    derived_sha256: str
    native_node_count: int
    source_event_cursor: str


def freeze_incremental_completion_receipts(
    receipts: list[dict], *, maximum: int = MAX_ORIGINALS
) -> tuple[FrozenCompletion, ...]:
    """Accept only complete, independently checked current source journal pages.

    Empty cursor pages do not establish an original and cannot falsely
    satisfy a QA milestone. Duplicated source revisions across pages are
    explicitly refused instead of double-counted.
    """
    if (not isinstance(receipts, list) or not 1 <= len(receipts) <= 4
            or type(maximum) is not int or not 1 <= maximum <= MAX_ORIGINALS):
        raise ValueError("unbounded original-completion journal or review request")
    selected: list[FrozenCompletion] = []
    observed_paths = set()
    for receipt in receipts:
        if (not isinstance(receipt, dict) or receipt.get("schema") != SOURCE_JOURNAL
                or receipt.get("all_selected_originals_verified") is not True
                or receipt.get("originals_acquisition_receipts_rechecked_against_current_source_map") is not True
                or receipt.get("source_map_native_and_publisher_file_views_not_atomic") is not True
                or receipt.get("publisher_original_files_and_derived_files_unchanged") is not True
                or not isinstance(receipt.get("checks"), list)
                or type(receipt.get("selected_completion_events")) is not int
                or receipt["selected_completion_events"] != len(receipt["checks"])
                or type(receipt.get("selected_unique_source_paths")) is not int
                or receipt["selected_unique_source_paths"] != len(receipt["checks"])
                or receipt.get("source_paths_duplicated_within_page") != 0
                or receipt.get("new_complete_originals_physically_verified") != len(receipt["checks"])):
            raise ValueError("invalid or incomplete source-linked original-completion receipt")
        for row in receipt["checks"]:
            if (not isinstance(row, dict) or row.get("status") != "verified"
                    or row.get("all_summary_nodes_source_spans_and_embeddings_reverified") is not True
                    or row.get("all_original_text_covered_by_recursive_summary_graph") is not True):
                raise ValueError("source-completion event is not a full verified summary tree")
            path = row.get("original_path")
            original = row.get("publisher_original_sha256_reverified")
            derivative = row.get("derived_original_sha256_reverified")
            nodes = row.get("current_native_summary_nodes_fully_verified")
            cursor = row.get("source_event_cursor")
            if (not _safe_original(path) or not _valid_sha(original) or not _valid_sha(derivative)
                    or type(nodes) is not int or not 1 <= nodes <= MAX_NODES
                    or not isinstance(cursor, str) or not 10 <= len(cursor) <= 1000
                    or path in observed_paths):
                raise ValueError("duplicate, malformed or unbounded publisher-original completion")
            observed_paths.add(path)
            selected.append(FrozenCompletion(path, original, derivative, nodes, cursor))
            if len(selected) > maximum:
                raise ValueError("source-completion cohort exceeds explicit review limit")
    if not selected:
        raise ValueError("no newly verified original-summary completions to review")
    return tuple(selected)


def summarize_current_native_claim_review(
    original: FrozenCompletion, checked: dict
) -> dict:
    """Return only bounded locators/claim hashes, never publisher passages.

    Missing numeric text or a matching percent in the wrong table is NOT a
    factual-error verdict. Publisher PDF physical geometry is not checked
    by the machine-text reviewer.
    """
    if (not isinstance(original, FrozenCompletion) or not isinstance(checked, dict)
            or checked.get("schema") != CURRENT_CLAIM
            or checked.get("original_path") != original.original_path
            or checked.get("original_sha256") != original.original_sha256
            or checked.get("derived_sha256") != original.derived_sha256
            or checked.get("original_and_native_tree_checked_again_after_review") is not True
            or checked.get("cannot_automatically_establish_factual_truth") is not True
            or not isinstance(checked.get("verified_complete_native_source_tree"), dict)
            or checked["verified_complete_native_source_tree"].get(
                "current_native_summary_nodes_fully_verified") != original.native_node_count
            or not isinstance(checked.get("all_native_node_claim_reviews"), list)
            or len(checked["all_native_node_claim_reviews"]) != original.native_node_count
            or not _valid_sha(checked.get("current_native_root_summary_sha256"))):
        raise ValueError("prior native/source review not proven current for this frozen original")
    counters: Counter[str] = Counter()
    cases = []
    count = 0
    for node in checked["all_native_node_claim_reviews"]:
        if (not isinstance(node, dict) or not _valid_sha(node.get("native_summary_sha256"))
                or not isinstance(node.get("claim_evidence"), dict)):
            raise ValueError("malformed native child/root review")
        evidence = node["claim_evidence"]
        claims = evidence.get("claims")
        if (not isinstance(claims, list) or len(claims) > MAX_CLAIMS_PER_NODE
                or evidence.get("schema") != "kmd.read_only_summary_claim_evidence_candidates.v1"
                or evidence.get("automatic_factual_accuracy_or_fidelity_verdict") != "NOT_PROVIDED"):
            raise ValueError("unexpected claim review shape or automatic truth assertion")
        if evidence.get("review_candidates") != len(claims):
            raise ValueError("claim review counters disagree")
        for claim in claims:
            count += 1
            if count > MAX_CLAIMS_TOTAL:
                raise ValueError("unbounded original source claim candidates")
            if (not isinstance(claim, dict)
                    or not _valid_sha(claim.get("claim_sha256"))
                    or claim.get("automatic_truth_verdict") != "NONE"):
                raise ValueError("unsupported or falsely authoritative numeric claim")
            kind = claim.get("review_kind")
            reason = claim.get("evidence_status")
            risk = REVIEW_RISK.get(reason)
            if (kind not in ("quantified_summary_claim",
                            "possible_forecast_reported_as_result")
                    or risk is None):
                raise ValueError("unrecognized source claim type: review parser revision")
            if kind == "quantified_summary_claim":
                val = claim.get("matched_value")
                if (not isinstance(val, str)
                        or re.fullmatch(r"-?[0-9]{1,3}(?:\.[0-9]{1,3})?%", val) is None):
                    raise ValueError("numeric claim missing bounded percent")
            else:
                val = None
            source_candidates = claim.get("source_evidence")
            if not isinstance(source_candidates, list) or len(source_candidates) > 6:
                raise ValueError("unbounded original-source anchors")
            anchors = []
            for source in source_candidates:
                if (not isinstance(source, dict) or
                        not _valid_sha(source.get("excerpt_sha256"))
                        or type(source.get("start_char")) is not int
                        or type(source.get("end_char")) is not int
                        or source["start_char"] < 0
                        or source["end_char"] <= source["start_char"]):
                    raise ValueError("malformed publisher source text locator")
                cues = source.get("possible_missing_qualification_review_cues", [])
                if not isinstance(cues, list) or len(cues) > 12:
                    raise ValueError("unbounded source qualification review locators")
                qualification_locators = []
                for cue in cues:
                    if (not isinstance(cue, dict)
                            or not _valid_sha(cue.get("original_phrase_sha256"))
                            or type(cue.get("source_start_char")) is not int
                            or type(cue.get("source_end_char")) is not int
                            or not source["start_char"] <= cue["source_start_char"] < cue["source_end_char"] <= source["end_char"]
                            or cue.get("semantic_relevance_to_claim") != "NOT_ASSESSED"
                            or type(cue.get("phrase_occurs_in_summary_sentence")) is not bool):
                        raise ValueError("invalid bounded source qualification locator")
                    binding = cue.get("qualification_binding", "nearby_context")
                    at_number = cue.get("phrase_occurs_at_matched_summary_number")
                    if (binding not in ("nearby_context", "direct_numeric_prefix")
                            or (binding == "direct_numeric_prefix" and at_number is not False)
                            or (binding == "nearby_context" and
                                (at_number is not None or cue["phrase_occurs_in_summary_sentence"]))):
                        raise ValueError("inconsistent source qualification locator")
                    qualification_locators.append({
                        "original_derived_start": cue["source_start_char"],
                        "original_derived_end": cue["source_end_char"],
                        "original_phrase_sha256": cue["original_phrase_sha256"],
                        "qualification_binding": binding,
                        "phrase_occurs_in_summary_sentence": cue["phrase_occurs_in_summary_sentence"],
                        "phrase_occurs_at_matched_summary_number": at_number,
                        "semantic_relevance_to_claim": "NOT_ASSESSED",
                    })
                anchors.append({
                    "extracted_source_unit_label_not_physical_page_proof":
                        source.get("source_unit_label"),
                    "original_derived_start": source["start_char"],
                    "original_derived_end": source["end_char"],
                    "source_excerpt_sha256": source["excerpt_sha256"],
                    "qualification_review_locators": qualification_locators,
                })
            number_offsets = {}
            if "summary_number_start_char" in claim or "summary_number_end_char" in claim:
                a, b = claim.get("summary_number_start_char"), claim.get("summary_number_end_char")
                if (kind != "quantified_summary_claim" or type(a) is not int
                        or type(b) is not int or not 0 <= a < b
                        or not claim.get("claim_start_char", -1) <= a < b <= claim.get("claim_end_char", -1)):
                    raise ValueError("invalid generated numeric occurrence offsets")
                number_offsets = {"summary_number_start_char": a, "summary_number_end_char": b}
            counters[reason] += 1
            cases.append({
                "node_summary_sha256": node["native_summary_sha256"],
                "generated_claim_sha256": claim["claim_sha256"],
                "value": val,
                "review_kind": kind,
                "source_evidence_status": reason,
                "review_priority_label": risk,
                "source_anchor_locations": anchors,
                **number_offsets,
                "direct_numeric_qualification_review_candidates": sum(
                    q["qualification_binding"] == "direct_numeric_prefix"
                    for anchor in anchors for q in anchor["qualification_review_locators"]
                ),
                "matching_text_never_means_factual_attribution": True,
            })
    return {
        "original_path": original.original_path,
        "original_sha256": original.original_sha256,
        "derived_sha256": original.derived_sha256,
        "native_node_count_source_sha_graph_reverified": original.native_node_count,
        "native_current_root_summary_sha256": checked["current_native_root_summary_sha256"],
        "current_native_source_graph_verified_before_and_after_review": True,
        "new_source_claim_candidate_count": count,
        "candidate_status_counts": dict(sorted(counters.items())),
        "unattributed_or_unlocated_numeric_review_candidates": sum(
            n for label,n in counters.items()
            if label in (
              "not_found_in_extracted_text_check_original_figures",
              "number_without_percent_symbol_check_original_table_or_figure_unit",
              "percentage_point_unit_not_percent_rate_review",
              "different_decimal_magnitude_check_original_render",
              "conditional_language_in_candidate_source_passage"
            )
        ),
        "claim_locators": cases,
        "direct_numeric_qualification_review_candidates": sum(
            case["direct_numeric_qualification_review_candidates"] for case in cases
        ),
        "no_publisher_excerpts_or_native_generated_claim_text_copied": True,
        "factual_accuracy_not_automatically_determined": True,
    }
