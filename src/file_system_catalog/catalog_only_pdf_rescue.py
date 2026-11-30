"""Optional original-PDF page evidence for approved catalog-only native misses.

Native original-passage retrieval may fail to return an approved paper, while
independent, original-revision-checked title discovery finds the right
document. Source citation is a separate, bounded stage: re-read that exact
original and verify its PDF's physical page. It NEVER promotes a title into
semantic rank, factual answer, or an unapproved source.

The normal source search is unaffected unless explicitly requested. Caller
must have first run both original discovery channels, full source/native
revision rehash, and the normal per-query resource broker admission.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Callable

from .pdf_source_navigation import role_annotated_publisher_result

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_MAX_FINAL_ORIGINALS = 20
_MAX_PDF_SOURCE_RESCUES = 1


def _source_path(value: object) -> str:
    if (not isinstance(value, str) or not 1 <= len(value) <= 1600
            or value.startswith('/') or '\\' in value or
            any(part in ('', '.', '..') for part in value.split('/'))):
        raise ValueError('unsafe approved catalog original source path')
    return value


def _sha(value: object) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError('original or derived source revision SHA is invalid')
    return value


def _final_original_proof(current: dict, proofs: list[dict]) -> dict:
    found = [
        item for item in proofs if isinstance(item, dict) and
        item.get('original_path') == current['original_path']
    ]
    if len(found) != 1:
        raise ValueError('missing or ambiguous final publisher original source proof')
    proof = found[0]
    if (proof.get('approved_original_publisher_bytes_and_current_native_identity_rehashed') is not True
            or _sha(proof.get('publisher_original_sha256')) != current['original_sha256']
            or proof.get('native_original_file_id') != current['native_original_file_id']
            or proof.get('source_extraction_status') != 'complete'
            or _sha(proof.get('current_extracted_derivative_sha256')) !=
                current.get('current_extracted_derivative_sha256')):
        raise ValueError('selected original source revision or native file identity does not match final proof')
    return proof


def _verify_original_page_reader(
    original: dict, *, selected: dict, derived_sha256: str,
) -> tuple[list[dict], list[dict]]:
    """Keep publisher physical page proof and excerpt hashes, never answer truth.

    The actual original-PDF reader independently rehashes the publisher
    original, derivative, source-map and native ID before AND after reading
    each original physical PDF page. Here we enforce its result contract
    again before exposing it to the caller.
    """
    if (not isinstance(original, dict)
            or original.get('original_path') != selected['original_path']
            or _sha(original.get('original_sha256')) != selected['original_sha256']
            or _sha(original.get('derived_sha256')) != derived_sha256
            or original.get('native_filedb_original_id') != selected['native_original_file_id']
            or original.get('complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query') is not True
            or original.get('retrieved_passage_not_proof_of_factual_answer') is not True):
        raise ValueError('catalog-only original PDF source revision or native identity is unverified')
    raw = original.get('source_excerpt_candidates')
    if (not isinstance(raw,list) or len(raw) > 3
            or type(original.get('returned_extracted_source_passage_candidates')) is not int
            or original['returned_extracted_source_passage_candidates'] != len(raw)
            or type(original.get('independently_physically_verified_publisher_PDF_pages')) is not int
            or original['independently_physically_verified_publisher_PDF_pages'] != len(raw)):
        raise ValueError('catalog-only source PDF physical page source count invalid')
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError('publisher source excerpt is not an evidence row')
        proof = row.get('physical_PDF_page_validation')
        text = row.get('original_derived_excerpt')
        if (not isinstance(proof, dict) or proof.get('status') != 'verified'
                or type(proof.get('page')) is not int or proof['page'] < 1
                or row.get('independent_physical_PDF_page_verified') is not True
                or row.get('quoted_publisher_original_PDF_bytes_directly') is not False
                or row.get('factual_answer_verified') is not False
                or not isinstance(text, str) or not text
                or len(text) > 2100
                or _sha(row.get('original_derived_excerpt_sha256')) != hashlib.sha256(text.encode()).hexdigest()):
            raise ValueError('publisher original physical page or source excerpt SHA not independently verified')
    if not raw:
        return [], []
    # Existing conservative bibliography navigation never discards the
    # physically attested original or upgrades a passage to an answer.
    sorted_source = role_annotated_publisher_result(
        original, separate_probable_toc=False,
        separate_probable_references=True, requested_passages=2)
    methods = sorted_source['source_excerpt_candidates']
    references = sorted_source['possible_bibliography_navigation_excerpts_separate_from_source_passages']
    if (len(methods) > 2 or len(references) > 3 or
            any(row.get('independent_physical_PDF_page_verified') is not True
                for row in methods + references)):
        raise ValueError('probable bibliography navigation broke verified publisher PDF page source identity')
    return methods, references


def rescue_catalog_only_pdf_page_evidence(
    combined: dict, *, query: str, max_original_mib: int,
    selected_limit: int,
    original_root: Path, derived_root: Path,
    catalog: Path, acquired_ledger: Path,
    source_map_db: Path, native_db: Path,
    original_reader: Callable | None = None,
    catalog_original_rank: int = 1,
) -> dict:
    """Locate actual original PDF pages of one metadata-only recovered source.

    *Never* promote or fuse original catalog rank into native semantic score.
    A missing PDF/missing evidence stays title-only; a contradictory original
    revision or forged source/page proof refuses the complete operation.

    Result is private and read-only. Querying a false statement may return
    the paper *refuting* it: no entailment judgement is attempted.
    """
    if (type(selected_limit) is not int or not 0 <= selected_limit <= _MAX_PDF_SOURCE_RESCUES
            or type(catalog_original_rank) is not int or not 1 <= catalog_original_rank <= 10
            or (not selected_limit and catalog_original_rank != 1)
            or type(max_original_mib) is not int or not 1 <= max_original_mib <= 256
            or not isinstance(query, str) or not 3 <= len(query) <= 600):
        raise ValueError('invalid bounded catalog-only original PDF source rescue rank or budget')
    if (not isinstance(combined, dict)
            or combined.get('schema') !=
                'kmd.optional_verified_source_and_catalog_parallel_navigation.v1'
            or combined.get('all_displayed_originals_final_rehashed_after_both_channels') is not True
            or combined.get('all_selected_native_chunk_spans_rehashed_again_after_both_channels') is not True
            or combined.get('query') != query
            or combined.get('query_sha256') != hashlib.sha256(query.encode()).hexdigest()):
        raise ValueError('final current original publisher source revision verification missing')
    population = combined.get('unique_originals_native_first_then_catalog_fallback_not_fused_relevance')
    final = combined.get('final_current_approved_original_source_proofs')
    if (not isinstance(population, list) or len(population) > _MAX_FINAL_ORIGINALS
            or not isinstance(final, list) or len(final) != len(population)):
        raise ValueError('missing or ambiguous full original source verification population')
    paths = [_source_path(x.get('original_path') if isinstance(x,dict) else None)
             for x in population]
    if len(set(paths)) != len(paths):
        raise ValueError('duplicate original publisher source identity in native and catalog')
    if original_reader is None:
        from .large_original_source_lookup import search_large_original_source
        original_reader = search_large_original_source

    # The default uses only rank one. A *lower-ranked* approved catalog
    # original must be explicitly selected by its recorded metadata rank
    # after examining the independent approved-title results. Never walk
    # other unselected source titles, never promote a title into native
    # semantic rank, and never silently query a different edition.
    # An extracted title without source text or an already-native document
    # is NEVER an extra publisher source search.
    candidates = sorted(
        (x for x in population
         if x['native_passage_rank'] is None
         and x['metadata_document_rank'] == catalog_original_rank
         and x['source_text_available'] is True
         and x['original_path'].casefold().endswith('.pdf')),
        key=lambda x:x['metadata_document_rank'])
    selected = []
    scanned = 0
    missing_pages = 0
    for item in candidates[:selected_limit]:
        _source_path(item['original_path'])
        if (type(item['metadata_document_rank']) is not int
                or item['metadata_document_rank'] < 1
                or type(item.get('native_original_file_id')) is not int
                or item['native_original_file_id'] <= 0):
            raise ValueError('source verified original metadata rank or FileDB identity missing')
        original_sha = _sha(item['original_sha256'])
        matching = _final_original_proof(
            {**item,
             'current_extracted_derivative_sha256':
                _sha(item.get('known_catalog_derivative_sha256') or
                     next((z.get('current_extracted_derivative_sha256')
                           for z in final if z.get('original_path') == item['original_path']), None))},
            final)
        derivative = _sha(matching['current_extracted_derivative_sha256'])
        scanned += 1
        original = original_reader(
            original_path=item['original_path'],query=query,
            top=3,snippet_characters=900, max_original_mib=max_original_mib,
            original_root=original_root,derived_root=derived_root,
            catalog=catalog,acquired_ledger=acquired_ledger,
            source_map_db=source_map_db,native_db=native_db)
        primary,refs = _verify_original_page_reader(
            original,selected=item,derived_sha256=derivative)
        if not primary:
            missing_pages += 1
            continue
        selected.append({
            'original_path':item['original_path'],
            'original_sha256':original_sha,
            'derived_sha256':derivative,
            'native_original_file_id':item['native_original_file_id'],
            'approved_metadata_document_rank':item['metadata_document_rank'],
            'publisher_PDF_method_pages_verified':[z['physical_PDF_page_validation']['page']
                                                    for z in primary],
            'source_page_primary_passages':primary,
            'probable_bibliography_navigation_only_pages':refs,
            'publisher_PDF_source_pages_are_current_original_and_derived_SHA_verified':True,
            'native_semantic_rank_not_promoted':True,
            'verified_source_page_excerpt_is_not_factual_entailment':True,
        })
    return {
        **combined,
        'source_verified_catalog_only_pdf_pages':selected,
        'catalog_only_pdf_sources_considered':scanned,
        'catalog_only_pdf_source_pages_not_found':missing_pages,
        'selected_explicit_approved_catalog_original_rank':catalog_original_rank,
        'approved_original_metadata_rank_never_promoted_to_native_source_rank':True,
        'source_proof_from_existing_catalog_only_no_new_original_download_or_embedding':True,
        'catalog_fallback_metadata_rank_and_native_source_rank_remain_separate':True,
        'source_PDF_page_location_is_not_an_answer_or_claim_entailment':True,
    }
