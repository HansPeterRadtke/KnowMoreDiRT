"""Strict opt-in comparison of a few explicitly selected acquired PDF originals.

Each source is searched separately via the already established, bounded,
SHA-verified PDF source reader. Outputs preserve each book's independent
passage ranking and physical PDF-page evidence, not one unsupported
cross-book rank or claim of factual answer correctness.

Publisher originals, current extracted text and native FileDB stay untouched;
the ordinary original/folder/grep search is never replaced. There is NO
atomic common generation across the two live SQLite databases.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
from pathlib import Path
from typing import Callable, Sequence

from .approved_original_catalog_discovery import _read_only,verify_original_identity
from .hybrid_search import query_terms
from .large_original_source_lookup import (
    _approved_exact_source,MAX_ORIGINAL_BYTES,MAX_EXTENDED_ORIGINAL_MIB,
    MAX_DERIVATIVE_BYTES,search_large_original_source
)
from .source_review_audit import safe_file,sha_file

MAX_SELECTED_ORIGINALS=3
MAX_COMBINED_ORIGINAL_BYTES=640*1024*1024
MAX_COMBINED_DERIVED_BYTES=48*1024*1024


def compare_selected_original_sources(
    *,
    original_paths: Sequence[str],query:str,
    original_root:Path,derived_root:Path,catalog:Path,acquired_ledger:Path,
    source_map_db:Path,native_db:Path,
    top_per_original:int=2,snippet_characters:int=900,
    max_original_mib:int | None=None,
    page_verifier:Callable | None=None,
) -> dict:
    """Verify each selected original individually and together after ranking.

    Preflight *all* publisher originals and their derived text sizes before
    any large original is hashed. Stop if combined bounds or a single source
    revision fail; do not silently exclude a selected source or downgrade to
    title-only snippets. A final selected-source reread detects changes to a
    previous original while searching a later one.
    """
    if (type(original_paths) not in (tuple,list)
            or not 2<=len(original_paths)<=MAX_SELECTED_ORIGINALS
            or any(not isinstance(path,str) for path in original_paths)
            or len(set(original_paths))!=len(original_paths)
            or not isinstance(query,str) or not 3<=len(query)<=600
            or any(ord(ch)<32 for ch in query)
            or not query_terms(query,max_terms=20)
            or type(top_per_original) is not int or not 1<=top_per_original<=3
            or type(snippet_characters) is not int
            or not 160<=snippet_characters<=2000
            or max_original_mib is not None
            and (type(max_original_mib) is not int
                 or not 1<=max_original_mib<=MAX_EXTENDED_ORIGINAL_MIB)):
        raise ValueError('two or three distinct approved originals and bounded per-source query required')
    selected_limit=(MAX_ORIGINAL_BYTES if max_original_mib is None
                    else max_original_mib*1024*1024)
    for metadata_path in (catalog,acquired_ledger):
        metadata_path=Path(metadata_path)
        if (not metadata_path.is_absolute() or metadata_path.is_symlink()
                or not metadata_path.is_file()):
            raise ValueError('selected source metadata path must be an existing regular file')
    catalog_start=sha_file(catalog)
    ledger_start=sha_file(acquired_ledger)
    approved=[]
    orig_bytes=0
    for path in original_paths:
        item,cat_sha,ledger_sha=_approved_exact_source(
            original_path=path,catalog=catalog,acquired_ledger=acquired_ledger,
            max_original_bytes=selected_limit)
        if (cat_sha!=catalog_start or ledger_sha!=ledger_start):
            raise ValueError('approved original acquisition metadata changed during selection')
        if not isinstance(item.catalog.get('rights_note'),str) or not item.catalog['rights_note'].strip():
            raise ValueError('selected publisher original lacks explicit approved rights provenance')
        approved.append(item)
        orig_bytes+=item.size
        if orig_bytes>MAX_COMBINED_ORIGINAL_BYTES:
            raise ValueError('selected publisher originals exceed aggregate streaming SHA budget')
    # Full derived text is bounded separately from the larger on-disk PDFs,
    # and original native identities must be unique across selected paths.
    preflight={}
    total_derived=0
    native_ids=set()
    with closing(_read_only(source_map_db)) as source_map,closing(_read_only(native_db)) as native:
        for item in approved:
            records=source_map.execute(
                'SELECT source_sha256,derived_sha256,derived_path,status,original_bytes '
                'FROM originals WHERE source_path=?',(item.path,)
            ).fetchall()
            if (len(records)!=1 or records[0][0]!=item.sha256
                    or records[0][3]!='complete' or records[0][4]!=item.size):
                raise ValueError('selected original lacks a unique current complete extracted revision')
            _,derived_sha,relative_derived,_,_=records[0]
            if (not isinstance(derived_sha,str) or len(derived_sha)!=64
                    or not isinstance(relative_derived,str)):
                raise ValueError('selected current original extracted text SHA is missing')
            derivative=safe_file(derived_root,relative_derived)
            size=derivative.stat().st_size
            if size>MAX_DERIVATIVE_BYTES:
                raise ValueError('selected extracted source exceeds per-document RAM limit')
            total_derived+=size
            if total_derived>MAX_COMBINED_DERIVED_BYTES:
                raise ValueError('selected extracted source exceeds aggregate RAM input limit')
            ids=native.execute("SELECT id,size_bytes FROM filesystem_entries "
                 "WHERE entry_type='file' AND relative_path_display=?",(item.path,)).fetchall()
            if (len(ids)!=1 or type(ids[0][0]) is not int
                    or ids[0][0]<=0 or ids[0][1]!=item.size
                    or ids[0][0] in native_ids):
                raise ValueError('selected original has nonunique or stale native FileDB identity')
            native_ids.add(ids[0][0])
            preflight[item.path]={
                'revision':records[0],'native_original_file_id':ids[0][0],
                'derived_bytes':size,
            }
    per_source=[]
    for item in approved:
        result=search_large_original_source(
            original_path=item.path,query=query,original_root=original_root,
            derived_root=derived_root,catalog=catalog,acquired_ledger=acquired_ledger,
            source_map_db=source_map_db,native_db=native_db,
            top=top_per_original,snippet_characters=snippet_characters,
            page_verifier=page_verifier,max_original_mib=max_original_mib)
        previous=preflight[item.path]
        if (result['original_path']!=item.path
                or result['native_filedb_original_id']!=previous['native_original_file_id']
                or result['original_sha256']!=item.sha256
                or result['derived_sha256']!=previous['revision'][1]
                or result['extracted_derivative_full_bytes_rehashed']!=previous['derived_bytes']
                or result['complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query'] is not True
                or result['cross_store_atomic_immutable_source_generation_pinned'] is not False):
            raise ValueError('one source result moved from selected current original identity')
        per_source.append(result)
    # A later source may have been read while a prior source was modified.
    # We deliberately re-open both databases and full publisher/derived bytes
    # for ALL selected originals after the final per-source PDF page check.
    with closing(_read_only(source_map_db)) as sm,closing(_read_only(native_db)) as native:
        for item in approved:
            current=sm.execute(
                'SELECT source_sha256,derived_sha256,derived_path,status,original_bytes '
                'FROM originals WHERE source_path=?',(item.path,)
            ).fetchall()
            if current!=[preflight[item.path]['revision']]:
                raise ValueError('a selected source-map revision changed across multi-original search')
            guard=verify_original_identity(
                item,original_root=original_root,derived_root=derived_root,
                source_map=sm,native=native)
            if (guard['source_map_extraction_status']!='complete'
                    or guard['native_original_file_id']
                    !=preflight[item.path]['native_original_file_id']
                    or guard['original_sha256']!=item.sha256
                    or guard['current_derivative_sha256']!=preflight[item.path]['revision'][1]):
                raise ValueError('a selected original or native FileDB identity changed across search')
    if (sha_file(catalog)!=catalog_start or sha_file(acquired_ledger)!=ledger_start):
        raise ValueError('selected approved acquisition catalog or receipts changed across search')
    return {
        'schema':'kmd.readonly_explicit_multi_original_PDF_source_comparison.v1',
        'query_sha256':hashlib.sha256(query.encode('utf8')).hexdigest(),
        'selected_original_paths_in_explicit_caller_order':list(original_paths),
        'selected_original_count':len(approved),
        'max_original_mib_explicitly_requested':max_original_mib,
        'per_original_publisher_byte_cap':selected_limit,
        'aggregate_publisher_original_SHA_input_bytes':orig_bytes,
        'aggregate_extracted_text_bytes_checked':total_derived,
        'per_original_top_results_requested':top_per_original,
        'independently_source_ranked_results_in_selected_order':per_source,
        'physically_verified_original_PDF_page_occurrences':sum(
            r['independently_physically_verified_publisher_PDF_pages'] for r in per_source),
        'returned_extracted_original_passage_candidates':sum(
            r['returned_extracted_source_passage_candidates'] for r in per_source),
        'each_selected_current_original_and_derived_full_SHA_and_native_ID_rechecked_after_all_results':True,
        'unverified_physical_pages_remain_explicitly_unverified':True,
        'no_global_cross_original_relevance_score_or_source_rank_fusion':True,
        'not_a_factual_answer_or_verbatim_PDF_byte_quotation':True,
        'no_model_download_OCR_persistent_new_index_or_source_mutation':True,
        'cross_store_atomic_immutable_source_generation_pinned':False,
    }
