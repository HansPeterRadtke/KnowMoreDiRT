"""Opt-in original-PDF evidence for approved catalog-only native misses.

Tests use fabricated publisher content, not protected original PDFs. The
separate private test proves real predeclared G-DexGrasp pages 1 and 4,
while the source helper itself is strict about original and native identity.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from unittest.mock import Mock
import pytest

from file_system_catalog.catalog_only_pdf_rescue import rescue_catalog_only_pdf_page_evidence


QUERY='How does a part-aware grasp method use affordance priors?'
ORIGINAL='robotics/source/grasp.pdf'
OSH='a'*64
DSH='b'*64
NATIVE_ID=1337


def passage(page, text, *, verified=True):
    return {
        'source_section_from_extracted_derivative_not_a_physical_page_claim':f'PDF page {page}',
        'original_derived_excerpt':text,
        'original_derived_excerpt_sha256':hashlib.sha256(text.encode()).hexdigest(),
        'source_start_char':100*page,'source_end_char':100*page+len(text),
        'physical_PDF_page_validation':{'status':'verified' if verified else 'unverified',
                                         'page':page},
        'independent_physical_PDF_page_verified':verified,
        'quoted_publisher_original_PDF_bytes_directly':False,
        'factual_answer_verified':False,
    }


def original():
    rows=[
       passage(1,'This method retrieves part-aware affordance priors and generalizes to unseen 3D objects.'),
       passage(4,'Methods: contact-part matching and hand-pose refinement produce plausible configurations.'),
       passage(8,'[11] Jane Scholar. 2024. Robot grasping. In Proceedings of ICRA.\n'
                  '[12] Sally Researcher. 2025. Contact prior retrieval. In IEEE Robotics.\n'
                  '[13] Andrew Author. 2023. Retrieval and refinement. arXiv preprint.'),
    ]
    return {
        'original_path':ORIGINAL,'original_sha256':OSH,
        'derived_sha256':DSH,'native_filedb_original_id':NATIVE_ID,
        'complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query':True,
        'returned_extracted_source_passage_candidates':len(rows),
        'independently_physically_verified_publisher_PDF_pages':len(rows),
        'source_excerpt_candidates':rows,
        'retrieved_passage_not_proof_of_factual_answer':True,
    }


def combined(*,native_rank=None,metadata_rank=1):
    return {
        'schema':'kmd.optional_verified_source_and_catalog_parallel_navigation.v1',
        'query':QUERY,'query_sha256':hashlib.sha256(QUERY.encode()).hexdigest(),
        'native_source_passage_channel':[],
        'approved_original_metadata_channel':[],
        'all_displayed_originals_final_rehashed_after_both_channels':True,
        'all_selected_native_chunk_spans_rehashed_again_after_both_channels':True,
        'unique_originals_native_first_then_catalog_fallback_not_fused_relevance':[{
            'original_path':ORIGINAL,
            'original_sha256':OSH,
            'native_original_file_id':NATIVE_ID,
            'native_passage_rank':native_rank,
            'metadata_document_rank':metadata_rank,
            'source_text_available':True,
            'source_navigation_only_not_factual_entailment':True,
            'publisher_page_verified':False,
        }],
        'final_current_approved_original_source_proofs':[{
            'original_path':ORIGINAL,
            'publisher_original_sha256':OSH,
            'current_extracted_derivative_sha256':DSH,
            'native_original_file_id':NATIVE_ID,
            'source_extraction_status':'complete',
            'approved_original_publisher_bytes_and_current_native_identity_rehashed':True,
        }],
        'catalog_only_original_count':int(native_rank is None),
        'no_factual_answer_or_physical_page_citation_established':True,
    }


def perform(nav=None,reader=None,max_mib=96):
    if nav is None:nav=combined()
    if reader is None:reader=Mock(return_value=original())
    result=rescue_catalog_only_pdf_page_evidence(
        nav,query=QUERY,max_original_mib=max_mib,selected_limit=1,
        original_root=Path('/private/approved-originals'),
        derived_root=Path('/private/current-derived'),
        catalog=Path('/private/original-catalog.json'),
        acquired_ledger=Path('/private/current-approval.json'),
        source_map_db=Path('/private/source-map.sqlite3'),
        native_db=Path('/private/native-fdb.sqlite3'),
        original_reader=reader)
    return result,reader


def test_catalog_only_native_miss_returns_verified_method_pages_without_reordering():
    source=combined()
    baseline=deepcopy(source)
    found,reader=perform(source)
    reader.assert_called_once()
    assert reader.call_args.kwargs['original_path']==ORIGINAL
    assert reader.call_args.kwargs['top']==3
    assert reader.call_args.kwargs['max_original_mib']==96
    assert reader.call_args.kwargs['query']==QUERY
    assert source==baseline
    assert len(found['source_verified_catalog_only_pdf_pages'])==1
    hit=found['source_verified_catalog_only_pdf_pages'][0]
    assert hit['original_path']==ORIGINAL
    assert hit['native_original_file_id']==NATIVE_ID
    assert hit['approved_metadata_document_rank']==1
    assert hit['original_sha256']==OSH
    assert hit['derived_sha256']==DSH
    assert hit['publisher_PDF_method_pages_verified']==[1,4]
    assert hit['native_semantic_rank_not_promoted'] is True
    assert hit['verified_source_page_excerpt_is_not_factual_entailment'] is True
    assert hit['source_page_primary_passages'][0]['original_derived_excerpt_sha256']==hashlib.sha256(
        original()['source_excerpt_candidates'][0]['original_derived_excerpt'].encode()).hexdigest()
    assert found['source_proof_from_existing_catalog_only_no_new_original_download_or_embedding'] is True


def test_unrelated_catalog_rank_two_not_automatically_scanned_as_source_evidence():
    source=combined(metadata_rank=2)
    found,reader=perform(source,reader=Mock(return_value=original()))
    reader.assert_not_called()
    assert found['source_verified_catalog_only_pdf_pages']==[]
    assert found['catalog_only_pdf_sources_considered']==0


def test_already_native_top_rank_is_not_scanned_as_catalog_only():
    source=combined(native_rank=1)
    result,reader=perform(source,reader=Mock(return_value=original()))
    reader.assert_not_called()
    assert result['source_verified_catalog_only_pdf_pages']==[]
    assert result['catalog_only_pdf_sources_considered']==0


def test_trusted_source_bytes_changed_since_original_final_rehash_fails_closed():
    raw=original()
    raw['original_sha256']='c'*64
    with pytest.raises(ValueError,match='revision'):
        perform(reader=Mock(return_value=raw))


def test_other_native_original_id_not_misattributed():
    raw=original()
    raw['native_filedb_original_id']=NATIVE_ID+10
    with pytest.raises(ValueError,match='identity|revision'):
        perform(reader=Mock(return_value=raw))


def test_fake_physical_page_flag_denied():
    raw=original()
    raw['source_excerpt_candidates'][0]['independent_physical_PDF_page_verified']=False
    with pytest.raises(ValueError,match='physical|publisher'):
        perform(reader=Mock(return_value=raw))


def test_forged_exact_extracted_excerpt_sha_denied():
    raw=original()
    raw['source_excerpt_candidates'][0]['original_derived_excerpt_sha256']='0'*64
    with pytest.raises(ValueError,match='excerpt|SHA'):
        perform(reader=Mock(return_value=raw))


def test_unavailable_source_excerpt_cannot_be_cited_as_method():
    raw=original()
    raw['source_excerpt_candidates']=[]
    raw['independently_physically_verified_publisher_PDF_pages']=0
    raw['returned_extracted_source_passage_candidates']=0
    got,_=perform(reader=Mock(return_value=raw))
    assert got['source_verified_catalog_only_pdf_pages']==[]
    assert got['catalog_only_pdf_sources_considered']==1
    assert got['catalog_only_pdf_source_pages_not_found']==1


def test_malformed_global_original_provenance_rejected_before_reader():
    x=combined()
    x['all_displayed_originals_final_rehashed_after_both_channels']=False
    reader=Mock(return_value=original())
    with pytest.raises(ValueError,match='final|source'):
        perform(x,reader=reader)
    reader.assert_not_called()


def test_metadata_not_recoverable_without_extracted_original_text():
    x=combined()
    x['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'][0]['source_text_available']=False
    result,reader=perform(x)
    reader.assert_not_called()
    assert result['catalog_only_pdf_sources_considered']==0


def test_unsafe_relative_original_escape_refused():
    x=combined()
    x['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'][0]['original_path']='../private.pdf'
    reader=Mock(return_value=original())
    with pytest.raises(ValueError,match='path|original'):
        perform(x,reader=reader)
    reader.assert_not_called()


def test_malformed_final_original_selected_byte_identity_refused():
    x=combined()
    x['final_current_approved_original_source_proofs'][0]['publisher_original_sha256']='b'*64
    reader=Mock(return_value=original())
    with pytest.raises(ValueError,match='source|revision'):
        perform(x,reader=reader)
    reader.assert_not_called()


def test_source_reader_failure_preserved_as_no_verified_output():
    reader=Mock(side_effect=ValueError('publisher source changed while verifying PDF'))
    with pytest.raises(ValueError,match='changed'):
        perform(reader=reader)


def test_invalid_source_budget_or_requested_count_fails_before_read():
    x=combined();reader=Mock(return_value=original())
    with pytest.raises(ValueError,match='budget|limit'):
        rescue_catalog_only_pdf_page_evidence(
            x,query=QUERY,max_original_mib=999,selected_limit=1,
            original_root=Path('/safe'),derived_root=Path('/safe'),
            catalog=Path('/safe/catalog'),acquired_ledger=Path('/safe/ledger'),
            source_map_db=Path('/safe/source'),native_db=Path('/safe/native'),
            original_reader=reader)
    reader.assert_not_called()


def _explicit_catalog_rank(source,rank,reader):
    return rescue_catalog_only_pdf_page_evidence(
        source,query=QUERY,max_original_mib=96,selected_limit=1,
        catalog_original_rank=rank,
        original_root=Path('/private/approved-originals'),
        derived_root=Path('/private/current-derived'),
        catalog=Path('/private/original-catalog.json'),
        acquired_ledger=Path('/private/current-approval.json'),
        source_map_db=Path('/private/source-map.sqlite3'),
        native_db=Path('/private/native-fdb.sqlite3'),
        original_reader=reader)


def test_explicit_approved_catalog_fourth_original_source_can_gain_publisher_pdf_pages():
    source=combined(metadata_rank=4)
    original_copy=deepcopy(source)
    reader=Mock(return_value=original())
    result=_explicit_catalog_rank(source,4,reader)
    reader.assert_called_once()
    assert source==original_copy
    assert len(result['source_verified_catalog_only_pdf_pages'])==1
    recovered=result['source_verified_catalog_only_pdf_pages'][0]
    assert recovered['approved_metadata_document_rank']==4
    assert recovered['native_semantic_rank_not_promoted'] is True
    assert recovered['publisher_PDF_method_pages_verified']==[1,4]
    assert result['selected_explicit_approved_catalog_original_rank']==4
    assert result['approved_original_metadata_rank_never_promoted_to_native_source_rank']


def test_even_explicit_catalog_rank_four_not_scanned_if_source_already_native_ranked():
    source=combined(native_rank=1,metadata_rank=4)
    reader=Mock(return_value=original())
    result=_explicit_catalog_rank(source,4,reader)
    reader.assert_not_called()
    assert result['source_verified_catalog_only_pdf_pages']==[]
    assert result['catalog_only_pdf_sources_considered']==0


@pytest.mark.parametrize('rank',[0,11,True,'4',4.0])
def test_invalid_selected_approved_catalog_original_rank_fails_before_publisher_PDF_reader(rank):
    reader=Mock(return_value=original())
    with pytest.raises(ValueError,match='rank|budget'):
        _explicit_catalog_rank(combined(metadata_rank=4),rank,reader)
    reader.assert_not_called()
