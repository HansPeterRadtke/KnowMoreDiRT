"""Read one entire APPROVED PDF's current extracted source without summaries.

Strictly opt-in and ephemeral: no embedding calls, new persistent database,
source acquisition, import or background worker changes. This is for sources
whose full derivative exceeds the small first-unit/full-section FTS bounds.
Even SHA-checked extracted PDF passages are not publisher-byte quotations or
verified answers; a separate original-page matcher checks physical location.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
from typing import Callable

from .approved_original_catalog_discovery import (
    AcquiredOriginal, _load_acquired, _read_only,
)
from .hybrid_search import query_terms
from .publisher_pdf_page import verify_pdf_page_excerpts
from .source_evidence import source_evidence_candidates
from .source_review_audit import safe_file, sha_file
from .approved_original_catalog_discovery import verify_original_identity

MAX_ORIGINAL_BYTES = 64 * 1024 * 1024
# Opt-in original-file SHA hashing only: the PDF is STREAMED, not placed
# into the temporary full-text index. Large extracted text stays under the
# unchanged, much smaller 24-MiB RAM input bound.
MAX_EXTENDED_ORIGINAL_MIB = 384
MAX_DERIVATIVE_BYTES = 24 * 1024 * 1024
MAX_DERIVED_CHARACTERS = 20_000_000
MAX_SOURCE_PASSAGES = 30_000
MAX_TERMS = 20
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def _approved_exact_source(
    *,
    original_path: str,
    catalog: Path,
    acquired_ledger: Path,
    max_original_bytes: int | None = None,
) -> tuple[AcquiredOriginal, str, str]:
    if (not isinstance(original_path, str) or not 3 <= len(original_path) <= 1600
            or not original_path.endswith('.pdf')
            or original_path.startswith('/') or '\\' in original_path
            or any(ord(ch)<32 or ord(ch)==127 for ch in original_path)
            or any(part in ('','.','..') for part in original_path.split('/'))):
        raise ValueError('one explicit safe approved publisher original PDF path required')
    for path in (catalog, acquired_ledger):
        path=Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError('approved original metadata symlinked or missing')
    catalog_sha=sha_file(catalog)
    ledger_sha=sha_file(acquired_ledger)
    items,_counts=_load_acquired(catalog,acquired_ledger,None)
    candidates=[item for item in items if item.path==original_path]
    if len(candidates)!=1:
        raise ValueError('selected publisher original not uniquely approved and acquired')
    item=candidates[0]
    if item.catalog.get('kind')!='pdf' or not isinstance(item.catalog.get('rights_note'),str):
        raise ValueError('selected source not an approved publisher PDF with rights provenance')
    original_limit=(MAX_ORIGINAL_BYTES if max_original_bytes is None
                    else max_original_bytes)
    if (type(original_limit) is not int or not 1<=original_limit
            <=MAX_EXTENDED_ORIGINAL_MIB*1024*1024):
        raise ValueError('original publisher SHA byte limit must be explicitly bounded')
    if item.size > original_limit:
        raise ValueError('original publisher PDF exceeds bounded full-source scan')
    return item,catalog_sha,ledger_sha


def search_large_original_source(
    *,
    original_path: str,
    query: str,
    original_root: Path,
    derived_root: Path,
    catalog: Path,
    acquired_ledger: Path,
    source_map_db: Path,
    native_db: Path,
    top: int = 3,
    snippet_characters: int = 900,
    page_verifier: Callable | None = None,
    max_original_mib: int | None = None,
) -> dict:
    if (type(top) is not int or not 1<=top<=5
            or type(snippet_characters) is not int or not 160<=snippet_characters<=2000
            or not isinstance(query,str) or not 3<=len(query)<=600
            or any(ord(char)<32 for char in query)
            or not query_terms(query,max_terms=MAX_TERMS)):
        raise ValueError('invalid bounded original source search request')
    if (max_original_mib is not None
            and (type(max_original_mib) is not int
                 or not 1<=max_original_mib<=MAX_EXTENDED_ORIGINAL_MIB)):
        raise ValueError('invalid bounded original publisher PDF MiB opt-in')
    max_source_bytes=(MAX_ORIGINAL_BYTES if max_original_mib is None
                      else max_original_mib*1024*1024)
    item,catalog_sha,ledger_sha=_approved_exact_source(
        original_path=original_path,catalog=catalog,
        acquired_ledger=acquired_ledger,
        max_original_bytes=max_source_bytes)
    original_file=safe_file(original_root,item.path)
    first=None
    evidence=None
    with closing(_read_only(source_map_db)) as source_map, closing(_read_only(native_db)) as native:
        first=verify_original_identity(
            item,original_root=original_root,derived_root=derived_root,
            source_map=source_map,native=native)
        if first['source_map_extraction_status']!='complete':
            raise ValueError('selected original has no complete trustworthy extracted source')
        versions=source_map.execute(
            "SELECT source_sha256,derived_sha256,derived_path,status "
            "FROM originals WHERE source_path=?", (item.path,)
        ).fetchall()
        if len(versions)!=1:
            raise ValueError('source-map lacks unique current original revision')
        osha,dsha,derived_relative,state=versions[0]
        title=item.title
        if (osha!=item.sha256 or dsha!=first['current_derivative_sha256']
                or state!='complete' or not isinstance(title,str) or not title):
            raise ValueError('selected original source map changed before full source scan')
        derived_file=safe_file(derived_root,derived_relative)
        if derived_file.stat().st_size>MAX_DERIVATIVE_BYTES:
            raise ValueError('extracted publisher text exceeds bounded RAM-only FTS scan')
        blob=derived_file.read_bytes()
        if (len(blob)>MAX_DERIVATIVE_BYTES or hashlib.sha256(blob).hexdigest()!=dsha):
            raise ValueError('current original derived source changed during full-source read')
        text=blob.decode('utf8','strict')
        if len(text)>MAX_DERIVED_CHARACTERS:
            raise ValueError('extracted source character length exceeds bounded RAM index')
        evidence=source_evidence_candidates(
            original_path=item.path,original_title=title,
            filesystem_entry_id=first['native_original_file_id'],
            original_sha256=osha,derived_sha256=dsha,derived_text=text,
            query=query,top=top,snippet_characters=snippet_characters,
            max_source_characters=MAX_DERIVED_CHARACTERS,
            max_passages=MAX_SOURCE_PASSAGES,
        )
    if evidence['derived_sha256']!=first['current_derivative_sha256']:
        raise ValueError('ranked original source text differs from selected extracted revision')
    verifier=page_verifier if page_verifier is not None else verify_pdf_page_excerpts
    physical=verifier(original_file,item.sha256,evidence['passages'])
    if not isinstance(physical,list) or len(physical)!=len(evidence['passages']):
        raise ValueError('original physical PDF page verifier result inconsistent')
    ranked=[]
    for item_row,page in zip(evidence['passages'],physical):
        if not isinstance(page,dict) or page.get('status') not in ('verified','unverified'):
            raise ValueError('original PDF page proof has invalid status')
        if page['status']=='verified':
            if (type(page.get('page')) is not int or not 1<=page['page']<=100000
                    or not isinstance(page.get('page_text_sha256'),str)
                    or _SHA.fullmatch(page['page_text_sha256']) is None
                    or page.get('basis') not in ('derivative_label_confirmed','unique_across_pdf')):
                raise ValueError('verified original page lacks valid physical text digest')
        ranked.append({
            'source_section_from_extracted_derivative_not_a_physical_page_claim':
                item_row['source_section'],
            'original_derived_excerpt':item_row['source_excerpt'],
            'original_derived_excerpt_sha256':item_row['excerpt_sha256'],
            'source_start_char':item_row['source_start_char'],
            'source_end_char':item_row['source_end_char'],
            'excerpt_start_char':item_row['excerpt_start_char'],
            'excerpt_end_char':item_row['excerpt_end_char'],
            'source_span_sha256':item_row['source_span_sha256'],
            'matched_source_terms':item_row['matched_source_terms'],
            'physical_PDF_page_validation':page,
            'independent_physical_PDF_page_verified':page['status']=='verified',
            'quoted_publisher_original_PDF_bytes_directly':False,
            'factual_answer_verified':False,
        })
    # Readers open *fresh* query-only SQLite connections after the full FTS
    # and physical PDF operation. This is a point-in-time revision fence,
    # not a shared atomic multi-database snapshot.
    with closing(_read_only(source_map_db)) as sm,closing(_read_only(native_db)) as native:
        later=verify_original_identity(
            item,original_root=original_root,derived_root=derived_root,
            source_map=sm,native=native)
        if later!=first:
            raise ValueError('source-map or native original identity changed during search')
        second=sm.execute(
            "SELECT source_sha256,derived_sha256,derived_path,status "
            "FROM originals WHERE source_path=?",(item.path,)
        ).fetchall()
        if second!=versions:
            raise ValueError('original extracted source revision changed after search')
    if (sha_file(catalog)!=catalog_sha or sha_file(acquired_ledger)!=ledger_sha):
        raise ValueError('approved catalog or acquisition receipt changed during original search')
    return {
        'schema':'kmd.readonly_full_extracted_approved_original_pdf_search.v1',
        'query_sha256':hashlib.sha256(query.encode()).hexdigest(),
        'original_path':item.path,'approved_catalog_title_navigation_only':item.title,
        'original_publisher_url_unvisited':first['approved_catalog_source_url_unvisited'],
        'original_publisher_rights_note':first['rights_note_from_existing_approved_catalog'],
        'original_sha256':item.sha256,
        'derived_sha256':first['current_derivative_sha256'],
        'native_filedb_original_id':first['native_original_file_id'],
        'approved_original_full_bytes_rehashed':item.size,
        'publisher_original_selected_byte_cap':max_source_bytes,
        'extended_streaming_original_SHA_bound_explicitly_requested':
            max_original_mib is not None,
        'original_PDF_attestation_streamed_not_loaded_into_derived_FTS_RAM':True,
        'extracted_derivative_full_bytes_rehashed':len(blob),
        'extracted_source_characters_indexed_in_RAM':len(text),
        'temporary_source_units_scanned':evidence['source_units'],
        'temporary_passage_chunks_scanned':evidence['ephemeral_fts_passages'],
        'query_original_full_document_no_firstunit_only_sampling':True,
        'source_excerpt_candidates':ranked,
        'returned_extracted_source_passage_candidates':len(ranked),
        'independently_physically_verified_publisher_PDF_pages':sum(
            page['status']=='verified' for page in physical),
        'complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query':True,
        'source_text_is_extracted_and_its_PDF_page_label_must_be_verified_separately':True,
        'retrieved_passage_not_proof_of_factual_answer':True,
        'no_model_inference_original_download_persistent_index_or_native_DB_mutation':True,
        'cross_store_atomic_immutable_source_generation_pinned':False,
    }
