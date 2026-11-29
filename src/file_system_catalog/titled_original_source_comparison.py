"""Two-stage approved-document discovery followed by original-only PDF evidence.

Title/folder matching only selects explicitly bounded *candidate original
documents*. Every selected actual original is independently SHA-verified and
physically page-checked by the existing multi-original reader. This is NOT
automatic source-content relevance ranking across a whole library, nor a
publisher quote, factual-answer proof, or atomic cross-database generation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

from .approved_original_catalog_discovery import (
    OriginalCatalogRAMIndex, _load_acquired, search_original_catalog,
)
from .hybrid_search import query_terms
from .large_original_source_lookup import (
    MAX_EXTENDED_ORIGINAL_MIB,MAX_ORIGINAL_BYTES,
)
from .selected_original_source_comparison import (
    MAX_COMBINED_ORIGINAL_BYTES,compare_selected_original_sources,
)
from .publisher_firstunit_discovery import validate_literal_source_directory_prefix
from .source_review_audit import safe_file,sha_file


def discover_and_compare_approved_originals(
    *,catalog_query: str,source_query: str,
    source_directory: str,documents: int,
    original_root: Path,derived_root: Path,
    catalog: Path,acquired_ledger: Path,source_map_db: Path,native_db: Path,
    top_per_original: int = 2,snippet_characters: int = 900,
    max_original_mib: int | None = None,
    page_verifier: Callable | None = None,
)->dict:
    """Turn a literal library folder and a title hint into real page evidence.

    There is intentionally NO fallback to "nearest" or another source when
    an explicitly selected title has no available current extracted original.
    Do not present the catalog title as evidence or fuse its BM25 score with
    source passage scores. Both searches are optional, read-only operations.
    """
    if (type(documents) is not int or not 2<=documents<=3):
        raise ValueError('source title discovery must select exactly two or three originals')
    # Required literal source directory: "graphics/raytracing/", never
    # a file wildcard, relative path escape, SQL LIKE, or all-library default.
    source_directory=validate_literal_source_directory_prefix(source_directory)
    if source_directory is None:
        raise ValueError('exact approved original source directory is required')
    if (not isinstance(catalog_query,str) or not 3<=len(catalog_query)<=600
            or any(ord(c)<32 for c in catalog_query)
            or not query_terms(catalog_query,max_terms=20)):
        raise ValueError('invalid bounded approved catalog title query')
    if (not isinstance(source_query,str) or not 3<=len(source_query)<=600
            or any(ord(c)<32 for c in source_query)
            or not query_terms(source_query,max_terms=20)
            or max_original_mib is not None
            and (type(max_original_mib) is not int
                 or not 1<=max_original_mib<=MAX_EXTENDED_ORIGINAL_MIB)):
        raise ValueError('invalid bounded source content question or original MiB limit')
    selected_limit=(MAX_ORIGINAL_BYTES if max_original_mib is None
                    else max_original_mib*1024*1024)
    for source_metadata in (catalog,acquired_ledger):
        source_metadata=Path(source_metadata)
        if (not source_metadata.is_absolute() or source_metadata.is_symlink()
                or not source_metadata.is_file()
                or not 1<=source_metadata.stat().st_size<=64*1024*1024):
            raise ValueError('approved original acquisition metadata must be a bounded regular non-symlinked file')
    catalog_before=sha_file(Path(catalog))
    ledger_before=sha_file(Path(acquired_ledger))
    # Preselect exact title rows using ONLY approved small JSON metadata in
    # the existing ephemeral RAM catalog. Enforce BOTH original-file budgets
    # before the first stage hashes a potentially huge publisher PDF. A later
    # faulty or skipped catalog entry may NOT substitute an unrelated book.
    selected_catalog,_=_load_acquired(catalog,acquired_ledger,source_directory)
    with OriginalCatalogRAMIndex() as index:
        for row in selected_catalog:
            index.add(row)
        index.commit()
        ranked=index.rank(catalog_query,limit=documents)
    if len(ranked)!=documents:
        raise ValueError('insufficient complete current approved original title candidates')
    expected_paths=[]
    total_original_bytes=0
    for item,_,_ in ranked:
        if (item.catalog.get('kind')!='pdf'
                or not isinstance(item.catalog.get('rights_note'),str)
                or not item.catalog['rights_note'].strip()):
            raise ValueError('title candidate lacks an approved original PDF with rights provenance')
        if item.size>selected_limit:
            raise ValueError('title-selected publisher PDF exceeds bounded source original size before hashing')
        # Catalog/ledger metadata can become stale independently of the
        # physical original. An oversized replacement must be rejected by
        # stat() before a content-addressed reader hashes its bytes.
        physical=safe_file(original_root,item.path)
        if physical.stat().st_size!=item.size:
            raise ValueError('title-selected original physical bytes disagree with completed acquisition before hashing')
        total_original_bytes+=item.size
        if total_original_bytes>MAX_COMBINED_ORIGINAL_BYTES:
            raise ValueError('title-selected publisher originals exceed aggregate prehash source budget')
        expected_paths.append(item.path)
    matches=search_original_catalog(
        query=catalog_query,top=documents,source_catalog=catalog,
        acquired_ledger=acquired_ledger,original_root=original_root,
        derived_root=derived_root,source_map=source_map_db,
        native_db=native_db,path_prefix=source_directory)
    if (matches.get('schema')!='kmd.optional_approved_original_catalog_metadata_navigation.v1'
            or matches.get('all_selected_originals_rehashed_and_native_ID_rechecked_after_search') is not True
            or matches.get('cross_store_immutable_atomic_generation_pinned') is not False
            or matches.get('approved_catalog_sha256_unchanged_during_search')!=catalog_before
            or matches.get('approved_acquisition_ledger_sha256_unchanged_during_search')!=ledger_before
            or matches.get('verified_results')!=documents
            or len(matches.get('source_originals',[]))!=documents
            or [x.get('original_path') for x in matches['source_originals']]
                !=expected_paths):
        raise ValueError('insufficient complete current approved original title candidates')
    selected=[]
    for rank,row in enumerate(matches['source_originals'],1):
        path=row.get('original_path')
        if (not isinstance(path,str) or not path.startswith(source_directory)
                or not path.endswith('.pdf') or row.get('metadata_rank')!=rank
                or row.get('original_kind')!='pdf'
                or row.get('source_map_extraction_status')!='complete'
                or not isinstance(row.get('rights_note_from_existing_approved_catalog'),str)
                or not row['rights_note_from_existing_approved_catalog'].strip()
                or row.get('original_publisher_bytes_rehashed_and_completed_acquisition_receipt_matched') is not True
                or row.get('source_map_original_revision_and_native_file_id_verified') is not True
                or row.get('no_original_document_excerpt_extracted_or_quoted') is not True
                or row.get('factual_answer_verified') is not False):
            raise ValueError('selected title does not identify a source-verified complete approved PDF')
        selected.append(path)
    if len(set(selected))!=documents:
        raise ValueError('title source selection yielded duplicate original paths')
    content=compare_selected_original_sources(
        original_paths=selected,query=source_query,
        original_root=original_root,derived_root=derived_root,
        catalog=catalog,acquired_ledger=acquired_ledger,
        source_map_db=source_map_db,native_db=native_db,
        top_per_original=top_per_original,
        snippet_characters=snippet_characters,
        max_original_mib=max_original_mib,page_verifier=page_verifier)
    if (content.get('schema')!='kmd.readonly_explicit_multi_original_PDF_source_comparison.v1'
            or content.get('selected_original_paths_in_explicit_caller_order')!=selected
            or content.get('selected_original_count')!=documents
            or content.get('each_selected_current_original_and_derived_full_SHA_and_native_ID_rechecked_after_all_results') is not True
            or content.get('cross_store_atomic_immutable_source_generation_pinned') is not False
            or len(content.get('independently_source_ranked_results_in_selected_order',[]))!=documents):
        raise ValueError('full-source comparison no longer matches approved selected titles')
    title_rows=[]
    for candidate,result in zip(matches['source_originals'],
                                content['independently_source_ranked_results_in_selected_order']):
        if (candidate['original_path']!=result['original_path']
                or candidate['original_sha256']!=result['original_sha256']
                or candidate['current_derivative_sha256']!=result['derived_sha256']
                or candidate['native_original_file_id']!=result['native_filedb_original_id']
                or candidate['rights_note_from_existing_approved_catalog']!=result['original_publisher_rights_note']
                or candidate['approved_catalog_source_url_unvisited']!=result['original_publisher_url_unvisited']):
            raise ValueError('title-selected original SHA/native ID/rights changed in source comparison')
        title_rows.append({
            'title_navigation_rank_only':candidate['metadata_rank'],
            'approved_original_title_metadata_only':
                candidate['approved_catalog_title_navigation_only'],
            'original_path':result['original_path'],
            'native_original_file_id':result['native_filedb_original_id'],
            'publisher_original_SHA256':result['original_sha256'],
            'current_extracted_source_SHA256':result['derived_sha256'],
            'source_excerpts_independently_physically_verified':
                result['independently_physically_verified_publisher_PDF_pages'],
            'metadata_title_rank_not_content_relevance_confidence':True,
        })
    # Refresh the caller-selected acquisition set after both independent
    # operations; any unseen change to the meta index invalidates the batch.
    if sha_file(Path(catalog))!=catalog_before or sha_file(Path(acquired_ledger))!=ledger_before:
        raise ValueError('approved original catalog or completed acquisition ledger changed across both stages')
    return {
        'schema':'kmd.readonly_title_scoped_verified_original_PDF_source_comparison.v1',
        'catalog_query_sha256':hashlib.sha256(catalog_query.encode('utf8')).hexdigest(),
        'original_content_query_sha256':hashlib.sha256(source_query.encode('utf8')).hexdigest(),
        'literal_selected_approved_source_directory':source_directory,
        'originals_selected_by_approved_title_metadata_only':documents,
        'title_navigation_original_provenance':title_rows,
        'actual_original_source_comparison':content,
        'independently_verified_physical_PDF_page_occurrences':
            content['physically_verified_original_PDF_page_occurrences'],
        'current_publisher_original_and_extracted_source_SHA_native_ID_rights_final_checked':
            True,
        'title_catalog_bm25_not_a_source_passage_rank_or_factual_answer':True,
        'no_global_original_source_rank_or_confidence_fusion':True,
        'no_model_acquisition_OCR_original_mutation_or_new_persistent_index':True,
        'cross_store_immutable_atomic_source_generation_pinned':False,
    }
