"""Bounded same-original, multi-query physical PDF context; no answer inference.

Keep each query's original-reader rankings, independently verify every selected
layout anchor, deduplicate pages, and recheck the complete source revision and
native identity after context extraction. Never replace a missing source with
another one or silently truncate the governing page.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
from pathlib import Path
import re

from .approved_original_catalog_discovery import _read_only, verify_original_identity
from .large_original_source_lookup import (
    MAX_ORIGINAL_BYTES, MAX_EXTENDED_ORIGINAL_MIB, _approved_exact_source,
    search_large_original_source,
)
from .pdf_source_navigation import role_annotated_publisher_result
from .source_review_audit import safe_file, sha_file
from .verified_pdf_neighbor_context import (
    PhysicalPdfPageContextUnavailable, verified_page_neighbors, has_unreadable_pdf_glyphs,
)

MAX_QUERIES = 2
MAX_RESULTS_PER_QUERY = 3
MAX_CONTEXT_PAGES = MAX_QUERIES * MAX_RESULTS_PER_QUERY * 3
_SHA = re.compile(r"[a-f0-9]{64}\Z")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_sha(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _validate_request(queries, top, radius, page_budget, snippet_characters,
                      separate_probable_references, max_original_mib, include_reading_order):
    if (not isinstance(queries, (tuple, list)) or len(queries) != MAX_QUERIES
            or any(not isinstance(q, str) or not 3 <= len(q.strip()) <= 600
                   or any(ord(c) < 32 or ord(c) == 127 for c in q) for q in queries)
            or len({q.strip() for q in queries}) != MAX_QUERIES
            or type(top) is not int or not 1 <= top <= MAX_RESULTS_PER_QUERY
            or type(radius) is not int or radius not in (0, 1)
            or type(page_budget) is not int or not 1 <= page_budget <= MAX_CONTEXT_PAGES
            or type(snippet_characters) is not int or not 160 <= snippet_characters <= 2000
            or type(separate_probable_references) is not bool
            or type(include_reading_order) is not bool
            or (max_original_mib is not None and
                (type(max_original_mib) is not int
                 or not 1 <= max_original_mib <= MAX_EXTENDED_ORIGINAL_MIB))):
        raise ValueError("invalid bounded two-query original PDF context request")


def _selected_anchors(results, expected, queries, top):
    """Validate identities and retain ranking separately; round robin by rank."""
    if len(results) != len(queries):
        raise ValueError("missing query result")
    groups = {}
    by_query = []
    for query_index, (result, query) in enumerate(zip(results, queries), 1):
        if (not isinstance(result, dict)
                or result.get("schema") != "kmd.readonly_full_extracted_approved_original_pdf_search.v1"
                or result.get("query_sha256") != _digest(query)
                or result.get("original_path") != expected["original_path"]
                or result.get("original_sha256") != expected["original_sha256"]
                or result.get("derived_sha256") != expected["current_derivative_sha256"]
                or result.get("native_filedb_original_id") != expected["native_original_file_id"]
                or result.get("complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query") is not True
                or result.get("retrieved_passage_not_proof_of_factual_answer") is not True
                or result.get("cross_store_atomic_immutable_source_generation_pinned") is not False):
            raise ValueError("query result lacks matching current original, derivative or native identity")
        rows = result.get("source_excerpt_candidates")
        if (not isinstance(rows, list) or len(rows) > top
                or result.get("returned_extracted_source_passage_candidates") != len(rows)):
            raise ValueError("invalid bounded ranked source candidates")
        selected = []
        verified_count = 0
        for rank, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                raise ValueError("invalid original excerpt record")
            proof = row.get("physical_PDF_page_validation")
            text = row.get("original_derived_excerpt")
            if (not isinstance(proof, dict) or proof.get("status") not in ("verified", "unverified")
                    or not isinstance(text, str) or not text.strip() or len(text) > 2000
                    or row.get("original_derived_excerpt_sha256") != _digest(text)
                    or row.get("factual_answer_verified") is not False
                    or row.get("independent_physical_PDF_page_verified") is not (proof["status"] == "verified")):
                raise ValueError("invalid or mutated original excerpt proof")
            if proof["status"] == "unverified":
                continue
            verified_count += 1
            page = proof.get("page")
            start, end = proof.get("start_char"), proof.get("end_char")
            normalized = " ".join(text.split())
            if (type(page) is not int or not 1 <= page <= 100000
                    or not _is_sha(proof.get("page_text_sha256"))
                    or proof.get("basis") not in ("derivative_label_confirmed", "unique_across_pdf")
                    or type(start) is not int or type(end) is not int
                    or not 0 <= start < end or end-start != len(normalized)):
                raise ValueError("physical anchor has invalid page, hash or offset")
            anchor = {"query_index": query_index, "rank": rank, "page": page,
                      "layout_page_sha256": proof["page_text_sha256"],
                      "excerpt_sha256": row["original_derived_excerpt_sha256"],
                      "start_char": start, "end_char": end,
                      "normalized_excerpt": normalized}
            selected.append(anchor)
        if result.get("independently_physically_verified_publisher_PDF_pages") != verified_count:
            raise ValueError("inconsistent physically verified candidate count")
        by_query.append(selected)
    for i in range(max(map(len, by_query), default=0)):
        for row in by_query:
            if i >= len(row):
                continue
            anchor = row[i]
            groups.setdefault(anchor["page"], []).append(anchor)
    return groups


def _checked_context(context, center, radius, expected_sha, anchors):
    if not isinstance(context, dict):
        raise ValueError("invalid physical page context")
    count = context.get("actual_original_pdf_page_count")
    if (context.get("original_pdf_sha256") != expected_sha
            or context.get("requested_center_physical_page") != center
            or context.get("neighbor_radius") != radius
            or context.get("original_pdf_revision_verified_before_and_after") is not True
            or context.get("separate_original_pages_not_joined_into_one_quotation") is not True
            or context.get("context_cannot_by_itself_prove_a_factual_claim") is not True
            or type(count) is not int or not center <= count <= 999999):
        raise ValueError("original page context has wrong revision or boundaries")
    rows = context.get("pages")
    expected = list(range(max(1, center-radius), min(count, center+radius)+1))
    if (not isinstance(rows, list) or len(rows) != len(expected)
            or any(not isinstance(r, dict) for r in rows)
            or [r.get("physical_page") for r in rows] != expected):
        raise ValueError("physical context omitted, duplicated or reordered pages")
    for row in rows:
        number = row["physical_page"]
        body = row.get("extracted_page_text")
        status = row.get("status")
        if row.get("factual_claim_truth_verified") is not False:
            raise ValueError("physical page cannot claim factual answer truth")
        if status == "adjacent_original_pdf_page_text_unavailable":
            if number == center or body is not None:
                raise ValueError("unavailable center or fabricated adjacent text")
            continue
        if (status != "verified_original_page_text" or not isinstance(body, str)
                or not body.strip() or len(body) > 18000 or has_unreadable_pdf_glyphs(body)
                or row.get("extracted_text_sha256") != _digest(body)
                or row.get("text_characters") != len(body)
                or not _is_sha(row.get("physical_page_poppler_sha256"))
                or row.get("text_projection_dropped_non_whitespace") is not False):
            raise ValueError("physical page text or digest is invalid")
        policy = row.get("display_layout_policy")
        if (policy not in ("verbatim_poppler_page_text",
                           "horizontal_padding_compacted_all_non_whitespace_and_line_boundaries_preserved")
                or (policy == "verbatim_poppler_page_text"
                    and row["physical_page_poppler_sha256"] != _digest(body))):
            raise ValueError("invalid complete-page text projection")
        # A returned adjacent page may also be another independently ranked
        # center. Verify ALL such anchors, not just the first hit.
        normalized = " ".join(body.split())
        for anchor in anchors.get(number, ()):
            if (row["physical_page_poppler_sha256"] != anchor["layout_page_sha256"]
                    or normalized[anchor["start_char"]:anchor["end_char"]] != anchor["normalized_excerpt"]):
                raise ValueError("physical page or exact ranked excerpt changed after search")
    return count, rows


def _checked_reading_order(context, layout, page):
    """Keep the original layout proof; never substitute reading-order offsets."""
    alt = context.get("optional_center_reading_order_projection")
    if (not isinstance(alt, dict)
            or alt.get("physical_page") != page
            or alt.get("exact_layout_page_poppler_sha256") != layout["physical_page_poppler_sha256"]
            or alt.get("extraction_mode") != "poppler_default_reading_order_utf8_not_layout"
            or alt.get("does_not_replace_verified_layout_excerpt_or_offsets") is not True
            or alt.get("visual_reading_order_or_factual_claim_truth_verified") is not False
            or alt.get("required_layout_excerpt_also_contiguous_in_reading_order") is not None):
        raise ValueError("invalid alternate reading-order page identity")
    body = alt.get("extracted_page_text")
    if alt.get("status") == "center_reading_order_text_unavailable":
        if body is not None:
            raise ValueError("unavailable reading-order page has fabricated text")
    elif (alt.get("status") != "same_physical_page_alternate_reading_order_text"
            or not isinstance(body, str) or not body.strip() or len(body) > 18000
            or has_unreadable_pdf_glyphs(body)
            or alt.get("reading_order_poppler_sha256") != _digest(body)
            or alt.get("extracted_text_sha256") != _digest(body)
            or alt.get("text_characters") != len(body)
            or alt.get("complete_extractor_output_not_truncated") is not True):
        raise ValueError("alternate reading-order text digest or completeness changed")
    return alt


def search_original_pdf_bundle(*, original_path, queries, original_root: Path,
                               derived_root: Path, catalog: Path, acquired_ledger: Path,
                               source_map_db: Path, native_db: Path, top=3,
                               snippet_characters=1200, neighbor_radius=1,
                               page_budget=MAX_CONTEXT_PAGES,
                               separate_probable_references=False,
                               max_original_mib=None, include_reading_order=False):
    """Run two exact-source searches and supply distinct, complete layout pages.

    Context selection prioritizes all verified center pages, then adjacent
    pages in first-hit round-robin order. The returned-page budget is explicit;
    at most six center extractions and eighteen physical page reads occur.
    Optional reading order adds at most eighteen single-page rechecks.
    Unavailable pages and budget omissions remain explicit. No generated answer.
    """
    _validate_request(queries, top, neighbor_radius, page_budget, snippet_characters,
                      separate_probable_references, max_original_mib, include_reading_order)
    original_limit = (MAX_ORIGINAL_BYTES if max_original_mib is None
                      else max_original_mib * 1024 * 1024)
    item, catalog_sha, ledger_sha = _approved_exact_source(
        original_path=original_path, catalog=catalog, acquired_ledger=acquired_ledger,
        max_original_bytes=original_limit)
    original_file = safe_file(original_root, item.path)

    def verify():
        with closing(_read_only(source_map_db)) as sm, closing(_read_only(native_db)) as db:
            return verify_original_identity(item, original_root=original_root,
                derived_root=derived_root, source_map=sm, native=db)

    first = verify()
    if first["source_map_extraction_status"] != "complete":
        raise ValueError("original has no complete extracted source")
    results = []
    raw_results = []
    for query in queries:
        result = search_large_original_source(
            original_path=original_path, query=query, original_root=original_root,
            derived_root=derived_root, catalog=catalog, acquired_ledger=acquired_ledger,
            source_map_db=source_map_db, native_db=native_db,
            top=top + int(separate_probable_references),
            snippet_characters=snippet_characters, max_original_mib=max_original_mib)
        raw_results.append(result)
        if separate_probable_references:
            result = role_annotated_publisher_result(result,
                separate_probable_toc=False, separate_probable_references=True,
                requested_passages=top)
        results.append(result)
    _selected_anchors(raw_results, first, queries, top + int(separate_probable_references))
    anchors = _selected_anchors(results, first, queries, top)
    # A too-small budget must not hide an independently retrieved governing page.
    if len(anchors) > page_budget:
        raise ValueError("page budget cannot hold all independently verified center pages")
    contexts = {}
    unavailable_centers = []
    page_count = None
    for center in anchors:
        try:
            context = verified_page_neighbors(original_file, item.sha256,
                requested_page=center, neighbor_radius=neighbor_radius)
        except PhysicalPdfPageContextUnavailable as exc:
            unavailable_centers.append({"physical_page": center, "reason": str(exc)})
            continue
        count, rows = _checked_context(context, center, neighbor_radius, item.sha256, anchors)
        if page_count is not None and page_count != count:
            raise ValueError("physical page count changed during original context bundle")
        page_count = count
        for row in rows:
            number = row["physical_page"]
            if number in contexts and contexts[number] != row:
                raise ValueError("repeated original page proof disagrees between context reads")
            contexts[number] = row
    ordered = [p for p in anchors if p in contexts]
    ordered += [p for p in contexts if p not in anchors]
    selected = ordered[:page_budget]
    omitted = ordered[page_budget:]
    pages = []
    for page in sorted(selected):
        row = dict(contexts[page])
        if include_reading_order and row["status"] == "verified_original_page_text":
            try:
                alt_context = verified_page_neighbors(original_file, item.sha256,
                    requested_page=page, neighbor_radius=0, include_center_reading_order=True)
            except PhysicalPdfPageContextUnavailable:
                # The earlier complete layout page is still separately attested.
                # A failed alternate read must never invent a projection.
                row["alternate_reading_order_status"] = "page_reextraction_unavailable"
            else:
                count, check = _checked_context(alt_context, page, 0, item.sha256, anchors)
                if count != page_count or check != [contexts[page]]:
                    raise ValueError("original layout page changed during alternate projection")
                row["alternate_reading_order"] = _checked_reading_order(alt_context, row, page)
                row["alternate_reading_order_status"] = row["alternate_reading_order"]["status"]
        row["ranked_source_anchors"] = [
            {k: v for k, v in a.items() if k != "normalized_excerpt"}
            for a in anchors.get(page, ())]
        pages.append(row)
    # The collective revision fence must follow every optional extraction.
    if verify() != first or sha_file(catalog) != catalog_sha or sha_file(acquired_ledger) != ledger_sha:
        raise ValueError("original or source-map/native/catalog revision changed during context bundle")
    usable = {p["physical_page"] for p in pages if p["status"] == "verified_original_page_text"}
    alternate_usable = {p["physical_page"] for p in pages
                        if p.get("alternate_reading_order_status") == "same_physical_page_alternate_reading_order_text"}
    verified_query_indices = {a["query_index"] for group in anchors.values() for a in group}
    usable_query_indices = {a["query_index"] for page, group in anchors.items()
                            if page in usable for a in group}
    query_indices = set(range(1, len(queries) + 1))
    return {
        "schema": "kmd.readonly_two_query_original_pdf_context_bundle.v1",
        "original_identity": first,
        "query_results_in_input_order": results,
        **({"raw_query_results_before_role_separation": raw_results}
           if separate_probable_references else {}),
        "anchor_rank_basis": "primary query result list in retained rank order",
        "query_indices_without_verified_centers": sorted(query_indices - verified_query_indices),
        "all_queries_have_verified_center_context": usable_query_indices == query_indices,
        "distinct_verified_center_pages_in_priority_order": list(anchors),
        "unavailable_center_pages": unavailable_centers,
        "original_physical_page_count": page_count,
        "neighbor_radius": neighbor_radius,
        "returned_page_budget": page_budget,
        "pages_omitted_due_to_return_budget": omitted,
        "returned_context_pages": pages,
        "reading_order_requested": include_reading_order,
        "returned_reading_order_pages": sorted(alternate_usable),
        "returned_pages_without_reading_order": sorted(set(selected) - alternate_usable) if include_reading_order else [],
        "all_returned_pages_have_reading_order": (
            bool(pages) and alternate_usable == set(selected) if include_reading_order else None),
        "all_ranked_center_pages_have_complete_context": bool(anchors) and set(anchors) <= usable,
        "all_requested_context_pages_have_usable_text": (
            usable_query_indices == query_indices and not unavailable_centers and not omitted
            and set(anchors) <= usable and set(contexts) <= usable),
        "returned_complete_page_text_characters": sum(len(r.get("extracted_page_text") or "") for r in pages),
        "complete_original_derivative_native_and_approval_rechecked_after_all_context": True,
        "cross_store_atomic_immutable_source_generation_pinned": False,
        "source_ranking_per_query_unchanged": True,
        "pages_not_joined_into_one_quotation": True,
        "factual_answer_verified": False,
        "no_model_inference_download_or_native_database_write": True,
    }
