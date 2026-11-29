"""Parallel current-original semantic and approved-metadata navigation.

This module NEVER changes a ranking score or mixes source prose with catalog
metadata. It can show metadata-only candidates missed by native passage
search, including an original whose text extraction failed. An approved
title is only a locator, not independent evidence that the answer is true.

Input channels must already have independently verified publisher source
SHA, extracted derivative and native FileDB identity. A separate explicit
final physical-rehash step checks every displayed document again after both
queries, without pretending the two SQLite stores share an atomic generation.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
from pathlib import Path
import re
import sqlite3

from .approved_original_catalog_discovery import (
    _load_acquired, _read_only, _safe_path, verify_original_identity
)
from .source_review_audit import sha_file, safe_file

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_NATIVE_DATABASE = "Original KnowMoreDiRT FileDB (single canonical semantic database)"
_CATALOG_SCHEMA = "kmd.optional_approved_original_catalog_metadata_navigation.v1"
_MAX_PASSAGE_BYTES = 128 * 1024
UNIT_DB_DEFAULT = Path('/data/var/knowmoredirt/knowledge-library/semantic/retrieval-units.sqlite3')
UNIT_ROOT_DEFAULT = Path('/data/var/knowmoredirt/knowledge-library/semantic/retrieval-units')


def _sha(value: str) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError("invalid original publisher or passage SHA")
    return value


def _original_id(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("invalid unique native original FileDB identity")
    return value


def combine_verified_navigation(*, native: dict, catalog: dict,
                                query: str, top: int = 10) -> dict:
    """Preserve *separate* source ranks, append metadata-only navigation.

    No raw publisher passages or catalog rights notes are carried to the
    combined output. Native passage rows are counted once per source. A
    catalog fallback is never a citation, answer or invented semantic score.
    """
    if (type(top) is not int or not 1 <= top <= 10
            or not isinstance(query, str) or not 3 <= len(query) <= 600
            or not isinstance(native, dict) or not isinstance(catalog, dict)
            or native.get("query") != query or catalog.get("query") != query
            or native.get("database") != _NATIVE_DATABASE
            or catalog.get("schema") != _CATALOG_SCHEMA):
        raise ValueError("incompatible independent original navigation schemas")
    query_sha = hashlib.sha256(query.encode("utf-8")).hexdigest()
    if (catalog.get("query_sha256") != query_sha
            or not catalog.get("all_selected_originals_rehashed_and_native_ID_rechecked_after_search")
            or catalog.get("cross_store_immutable_atomic_generation_pinned") is not False
            or not _SHA.fullmatch(str(catalog.get("approved_catalog_sha256_unchanged_during_search")))
            or not _SHA.fullmatch(str(catalog.get("approved_acquisition_ledger_sha256_unchanged_during_search")))):
        raise ValueError("catalog source or approved acquisition revision is not verified")
    passages = native.get("results")
    records = catalog.get("source_originals")
    proof = native.get("final_current_original_source_revision_check")
    if (not isinstance(passages, list) or len(passages) > 30
            or native.get("count") != len(passages)
            or not isinstance(records, list) or len(records) > 10
            or not isinstance(proof, dict)
            or proof.get("cross_store_immutable_generation_pinned") is not False
            or (passages and not (
                proof.get("full_publisher_original_and_current_derivative_SHA_rechecked") is True
                and proof.get("source_map_and_native_chunk_rechecked_after_physical_SHA") is True))):
        raise ValueError("native original passage proof or result cardinality invalid")
    native_by_path: dict[str, dict] = {}
    semantic_ranked: list[dict] = []
    for pos, item in enumerate(passages, 1):
        if not isinstance(item, dict):
            raise ValueError("untrusted native source passage")
        path = _safe_path(item.get("original_path"))
        digest = _sha(item.get("original_source_sha256"))
        ident = _original_id(item.get("kmd_original_file_entry_id"))
        raw = item.get("source_passage")
        raw_sha = _sha(item.get("source_passage_sha256"))
        chunk_id = item.get("kmd_native_chunk_id")
        if (item.get("exact_passage_hash_verified") is not True
                or not isinstance(raw, str) or not 1 <= len(raw.encode("utf-8")) <= _MAX_PASSAGE_BYTES
                or hashlib.sha256(raw.encode("utf-8")).hexdigest() != raw_sha
                or not isinstance(chunk_id, str) or not 1 <= len(chunk_id) <= 160):
            raise ValueError("native passage text, chunk identity or SHA not verified")
        prior = native_by_path.get(path)
        if prior:
            if (prior["original_sha256"] != digest or prior["native_original_file_id"] != ident):
                raise ValueError("native passages disagree about source revision or FileDB ID")
            prior["matching_verified_native_passage_count"] += 1
            for saved in prior["verified_native_chunk_span_hashes"]:
                if saved["native_chunk_id"] == chunk_id:
                    if saved["source_passage_sha256"] != raw_sha:
                        raise ValueError("native chunk reused with a changed passage SHA")
                    break
            else:
                prior["verified_native_chunk_span_hashes"].append({
                    "native_chunk_id": chunk_id,
                    "source_passage_sha256": raw_sha})
            continue
        row = {"original_path": path,
               "original_sha256": digest,
               "native_original_file_id": ident,
               "native_passage_rank": pos,
               "matching_verified_native_passage_count": 1,
               "first_verified_native_chunk_sha256": raw_sha,
               "verified_native_chunk_span_hashes": [{
                   "native_chunk_id": chunk_id,"source_passage_sha256": raw_sha}],
               "publisher_original_PDF_physical_page_verified": False,
               "native_passage_is_not_factual_answer_proof": True}
        native_by_path[path] = row
        semantic_ranked.append(row)
    metadata_by_path: dict[str, dict] = {}
    metadata_ranked: list[dict] = []
    for i, item in enumerate(records, 1):
        if not isinstance(item, dict):
            raise ValueError("untrusted catalog original")
        path = _safe_path(item.get("original_path"))
        original_sha = _sha(item.get("original_sha256"))
        ident = _original_id(item.get("native_original_file_id"))
        if (item.get("metadata_rank") != i or path in metadata_by_path
                or item.get("original_publisher_bytes_rehashed_and_completed_acquisition_receipt_matched") is not True
                or item.get("source_map_original_revision_and_native_file_id_verified") is not True
                or item.get("physical_PDF_page_verified") is not False
                or item.get("factual_answer_verified") is not False
                or item.get("source_map_extraction_status") not in ("complete", "error")
                or not isinstance(item.get("approved_catalog_title_navigation_only"), str)
                or not item["approved_catalog_title_navigation_only"].strip()):
            raise ValueError("unverified or contradictory approved original metadata")
        extracted = item["source_map_extraction_status"] == "complete"
        derived_sha = item.get("current_derivative_sha256")
        if extracted:
            _sha(derived_sha)
        elif derived_sha is not None:
            raise ValueError("catalog extraction status and derivative revision disagree")
        if path in native_by_path:
            n = native_by_path[path]
            if (n["original_sha256"] != original_sha
                    or n["native_original_file_id"] != ident or not extracted):
                raise ValueError("native and approved catalog disagree on original identity")
        row = {"original_path": path,
               "original_sha256": original_sha,
               "current_derivative_sha256": derived_sha,
               "native_original_file_id": ident,
               "metadata_document_rank": i,
               "approved_original_title_navigation_only": item["approved_catalog_title_navigation_only"],
               "current_extracted_source_text_available": extracted,
               "publisher_original_PDF_physical_page_verified": False,
               "catalog_title_is_not_source_fact_evidence": True}
        metadata_by_path[path] = row
        metadata_ranked.append(row)
    seen = set()
    union = []
    for row in semantic_ranked:
        path = row["original_path"]
        same = metadata_by_path.get(path)
        union.append({
            "original_path": path, "original_sha256": row["original_sha256"],
            "native_original_file_id": row["native_original_file_id"],
            "native_passage_rank": row["native_passage_rank"],
            "verified_native_chunk_span_hashes": row["verified_native_chunk_span_hashes"],
            "metadata_document_rank": same["metadata_document_rank"] if same else None,
            "known_catalog_derivative_sha256": same["current_derivative_sha256"] if same else None,
            "known_catalog_extraction_status": "complete" if same else None,
            "retrieval_channels": "native_source_passage_and_approved_metadata" if same else "native_source_passage_only",
            "source_text_available": True,
            "publisher_page_verified": False,
            "source_navigation_only_not_factual_entailment": True})
        seen.add(path)
    for row in metadata_ranked:
        if row["original_path"] in seen:
            continue
        union.append({
            "original_path": row["original_path"],
            "original_sha256": row["original_sha256"],
            "native_original_file_id": row["native_original_file_id"],
            "native_passage_rank": None,
            "verified_native_chunk_span_hashes": [],
            "metadata_document_rank": row["metadata_document_rank"],
            "known_catalog_derivative_sha256": row["current_derivative_sha256"],
            "known_catalog_extraction_status": "complete" if row["current_extracted_source_text_available"] else "error",
            "retrieval_channels": "approved_catalog_metadata_fallback_no_native_passage",
            "source_text_available": row["current_extracted_source_text_available"],
            "publisher_page_verified": False,
            "source_navigation_only_not_factual_entailment": True})
        seen.add(row["original_path"])
    if len(union) > 20 or len(seen) != len(union):
        raise ValueError("unbounded or duplicate combined original candidates")
    return {
        "schema": "kmd.optional_verified_source_and_catalog_parallel_navigation.v1",
        "query": query, "query_sha256": query_sha,
        "native_source_passage_channel": semantic_ranked,
        "approved_original_metadata_channel": metadata_ranked,
        "unique_originals_native_first_then_catalog_fallback_not_fused_relevance": union,
        "catalog_only_original_count": sum(
            item["native_passage_rank"] is None for item in union),
        "current_source_proofs_already_checked_per_channel": True,
        "all_displayed_originals_final_rehashed_after_both_channels": False,
        "unextracted_originals_are_document_navigation_only": True,
        "no_factual_answer_or_physical_page_citation_established": True,
        "source_map_and_native_FileDB_cross_store_atomic_generation_pinned": False,
        "native_passage_and_catalog_document_rank_incomparable": True,
    }


def verify_current_native_chunk_spans(
    *, path: str, expected_original_sha256: str, expected_derived_sha256: str,
    expected_native_file_id: int, chunks: list[dict], derived_root: Path,
    source_map: sqlite3.Connection, native: sqlite3.Connection,
    unit_db: sqlite3.Connection, unit_root: Path,
) -> int:
    """Recheck native bytes at their *actual original source backing*.

    Direct native chunks have current full-derivative character offsets.
    Historical staged overview chunks have original-source-unit offsets,
    and an older overview producer stripped leading whitespace without
    updating the recorded offset. Reproduce the installed native reader's
    strict *exact SHA* recovery over 1-4 chars or the actual leading
    indentation (bounded to 256); never approximate passage text.
    A current publisher original and full derivative SHA, exact unit
    original/source SHA and native file identity remain mandatory. Even
    a successful source-body hash is not a physical PDF page or answer fact.
    """
    path = _safe_path(path)
    _sha(expected_original_sha256)
    _sha(expected_derived_sha256)
    _original_id(expected_native_file_id)
    if (not isinstance(chunks,list) or not 1 <= len(chunks) <= 30
            or any(c.execute('PRAGMA query_only').fetchone() != (1,)
                   for c in (source_map,native,unit_db))):
        raise ValueError("unbounded or writable native source passage proof")
    rows = source_map.execute(
        'SELECT source_sha256,derived_sha256,derived_path,status '
        'FROM originals WHERE source_path=?',(path,)
    ).fetchall()
    if (len(rows) != 1 or rows[0][0] != expected_original_sha256
            or rows[0][1] != expected_derived_sha256 or rows[0][3] != 'complete'):
        raise ValueError("current extracted source revision changed after native query")
    derivative = safe_file(Path(derived_root), rows[0][2])
    if derivative.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("current extracted source text exceeds bounded native span proof")
    raw = derivative.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_derived_sha256:
        raise ValueError("current extracted source derivative changed during native proof")
    try:
        derived_text = raw.decode('utf-8','strict')
    except UnicodeError as exc:
        raise ValueError("native original source derivative is not valid UTF-8") from exc
    seen = set()
    for record in chunks:
        if not isinstance(record,dict):
            raise ValueError("invalid native chunk verification record")
        chunk_id = record.get('native_chunk_id')
        passage_sha = _sha(record.get('source_passage_sha256'))
        if (not isinstance(chunk_id,str) or not 1 <= len(chunk_id) <= 160
                or chunk_id in seen):
            raise ValueError("duplicate or untrusted native chunk identity")
        seen.add(chunk_id)
        native_rows = native.execute(
            'SELECT filesystem_entry_id,start_char,end_char,text_sha256,'
            'content_sha256,content_object_id,collection_id,chunk_index '
            'FROM content_chunks WHERE chunk_id=?',(chunk_id,)
        ).fetchall()
        if len(native_rows)!=1:
            raise ValueError("native original source chunk is no longer unique")
        (owner,start,end,source_sha,content_sha,content_object_id,
         collection_id,index) = native_rows[0]
        if (type(owner) is not int or owner!=expected_native_file_id
                or type(start) is not int or type(end) is not int
                or type(index) is not int or index < 0
                or source_sha!=passage_sha or content_sha!=expected_original_sha256
                or not isinstance(content_object_id,str)
                or not content_object_id.startswith('sha256:')
                or not isinstance(collection_id,str)):
            raise ValueError("native source passage no longer matches current source identity")
        unit_sha = _sha(content_object_id[len('sha256:'):])
        unit_rows = unit_db.execute(
            'SELECT unit_path,original_path,original_sha256,mode,unit_sha256,bytes '
            'FROM units WHERE unit_sha256=?',(unit_sha,)
        ).fetchall()
        if len(unit_rows)!=1:
            raise ValueError("native chunk staged source unit no longer unique")
        (unit_path,unit_original,unit_original_sha,mode,source_unit_sha,
         unit_bytes) = unit_rows[0]
        if (unit_original!=path or unit_original_sha!=expected_original_sha256
                or source_unit_sha!=unit_sha
                or mode not in ('overview','full')
                or not collection_id.endswith(':'+mode)
                or type(unit_bytes) is not int or not 1<=unit_bytes<=64*1024*1024):
            raise ValueError("native staged source unit no longer matches publisher source revision")
        direct = mode=='full' or (mode=='overview' and index>=500000)
        if direct:
            text = derived_text
        else:
            unit_file = safe_file(Path(unit_root),unit_path)
            if unit_file.stat().st_size!=unit_bytes:
                raise ValueError("staged original source unit size changed")
            unit_raw = unit_file.read_bytes()
            if hashlib.sha256(unit_raw).hexdigest()!=unit_sha:
                raise ValueError("staged original source unit bytes changed")
            try:
                text = unit_raw.decode('utf-8','strict')
            except UnicodeError as exc:
                raise ValueError("invalid staged original source unit UTF-8") from exc
        if not 0 <= start < end <= len(text) or end-start>65536:
            raise ValueError("native passage recorded offsets outside current original source backing")
        offsets=[0,1,-1,2,-2,3,-3,4,-4]
        window=text[start:min(len(text),start+256)]
        indentation=len(window)-len(window.lstrip())
        if indentation>4:
            offsets.append(indentation)
        if not any(
            0<=start+shift<end+shift<=len(text)
            and hashlib.sha256(text[start+shift:end+shift].encode('utf-8')).hexdigest()==passage_sha
            for shift in offsets
        ):
            raise ValueError("native source passage no longer matches exact current source bytes")
    return len(seen)


def final_rehash_selected_originals(
    combined: dict, *, source_catalog: Path, acquired_ledger: Path,
    original_root: Path, derived_root: Path, source_map: Path, native_db: Path,
    max_original_mib: int = 96,
    unit_db: Path = UNIT_DB_DEFAULT, unit_root: Path = UNIT_ROOT_DEFAULT,
) -> dict:
    """Recheck ALL selected original bytes/identities after BOTH query calls.

    A too-large source or one locked/stale database fails the entire proof:
    no silent candidate drop or fabricated atomic read generation. This
    operation may stream up to 20 * max_original_mib, so use broker admission
    for large corpora and a small top/explicit source budget.
    """
    if (not isinstance(combined, dict)
            or combined.get("schema") != "kmd.optional_verified_source_and_catalog_parallel_navigation.v1"
            or type(max_original_mib) is not int or not 1 <= max_original_mib <= 256):
        raise ValueError("invalid original source final verification budget")
    candidates = combined.get("unique_originals_native_first_then_catalog_fallback_not_fused_relevance")
    if not isinstance(candidates, list) or len(candidates) > 20:
        raise ValueError("invalid bounded combined original navigation")
    original_root = Path(original_root)
    derived_root = Path(derived_root)
    source_catalog = Path(source_catalog)
    acquired_ledger = Path(acquired_ledger)
    if source_catalog.is_symlink() or acquired_ledger.is_symlink():
        raise ValueError("untrusted approved source catalog or acquisition ledger")
    catalog_sha = sha_file(source_catalog)
    ledger_sha = sha_file(acquired_ledger)
    rows, _population = _load_acquired(source_catalog, acquired_ledger, None)
    indexed = {item.path: item for item in rows}
    output = []
    checked_native_chunks = 0
    with (closing(_read_only(source_map)) as sm,
          closing(_read_only(native_db)) as native,
          closing(_read_only(unit_db)) as units):
        for item in candidates:
            if not isinstance(item, dict):
                raise ValueError("untrusted combined document candidate")
            path = _safe_path(item.get("original_path"))
            approved = indexed.get(path)
            if (approved is None or not isinstance(approved.catalog.get("rights_note"), str)
                    or not approved.catalog["rights_note"].strip()
                    or approved.size > max_original_mib*1024*1024):
                raise ValueError("unapproved or over-budget original source cannot be cited")
            current = verify_original_identity(
                approved, original_root=original_root, derived_root=derived_root,
                source_map=sm, native=native)
            if (current["original_sha256"] != item.get("original_sha256")
                    or current["native_original_file_id"] != item.get("native_original_file_id")
                    or item["source_text_available"] != (
                        current["source_map_extraction_status"] == "complete")
                    or (item.get("known_catalog_extraction_status") is not None
                        and item["known_catalog_extraction_status"] != current["source_map_extraction_status"])
                    or (item.get("known_catalog_derivative_sha256") is not None
                        and item["known_catalog_derivative_sha256"] != current["current_derivative_sha256"])):
                raise ValueError("original source or native identity changed after combining channels")
            native_chunks=item.get("verified_native_chunk_span_hashes")
            if (not isinstance(native_chunks,list)
                    or (item.get("native_passage_rank") is None) != (len(native_chunks)==0)
                    or item.get("metadata_document_rank") is not None and (
                        item.get("known_catalog_extraction_status") not in ("complete","error")
                        or (item["known_catalog_extraction_status"]=="complete" and
                            not isinstance(item.get("known_catalog_derivative_sha256"),str)))):
                raise ValueError("untrusted combined original passage or metadata revision proof")
            if native_chunks:
                checked_native_chunks += verify_current_native_chunk_spans(
                    path=path,expected_original_sha256=current["original_sha256"],
                    expected_derived_sha256=current["current_derivative_sha256"],
                    expected_native_file_id=current["native_original_file_id"],
                    chunks=native_chunks,derived_root=derived_root,
                    source_map=sm,native=native,
                    unit_db=units,unit_root=unit_root)
            output.append({
                "original_path": path, "publisher_original_sha256": current["original_sha256"],
                "native_original_file_id": current["native_original_file_id"],
                "publisher_original_size_bytes": current["original_size_bytes"],
                "source_extraction_status": current["source_map_extraction_status"],
                "current_extracted_derivative_sha256": current["current_derivative_sha256"],
                "approved_original_publisher_bytes_and_current_native_identity_rehashed": True,
                "publisher_pdf_physical_page_not_verified": True,
            })
    if sha_file(source_catalog) != catalog_sha or sha_file(acquired_ledger) != ledger_sha:
        raise ValueError("approved source acquisition changed after combined query")
    result = dict(combined)
    result["all_displayed_originals_final_rehashed_after_both_channels"] = True
    result["all_selected_native_chunk_spans_rehashed_again_after_both_channels"] = True
    result["selected_native_chunk_spans_revalidated_after_both_channels"] = checked_native_chunks
    result["final_current_approved_original_source_proofs"] = output
    result["new_persistent_index_or_model_downloaded"] = False
    return result
