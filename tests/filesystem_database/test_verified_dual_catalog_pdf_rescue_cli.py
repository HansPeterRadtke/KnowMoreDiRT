"""CLI source navigation: one catalog-only PDF can gain publisher page proof.

Checks native model dispatch remains untouched, second complete source/native
rehash is required, and an unverified optional PDF cannot create a receipt.
No network or publisher source text is used in these synthetic tests.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import Mock,patch
import pytest

SCRIPT=Path(__file__).resolve().parents[2]/'scripts/raspi_verified_dual_original_navigation.py'
spec=importlib.util.spec_from_file_location('verified_dual_catalog_pdf_under_test',SCRIPT)
app=importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(app)

QUERY='How can a model retrieve contact parts for unseen dexterous grasps?'
ORIGINAL='robotics/open-access/current-grasp.pdf'
SHA='e'*64
DERIV='f'*64
NATIVE=1764


def accepted(*,original_in_native=False):
    return {
        'schema':'kmd.optional_verified_source_and_catalog_parallel_navigation.v1',
        'query':QUERY,'query_sha256':hashlib.sha256(QUERY.encode()).hexdigest(),
        'native_source_passage_channel':[],
        'approved_original_metadata_channel':[],
        'unique_originals_native_first_then_catalog_fallback_not_fused_relevance':[{
            'original_path':ORIGINAL,
            'original_sha256':SHA,
            'native_original_file_id':NATIVE,
            'native_passage_rank':1 if original_in_native else None,
            'metadata_document_rank':1,'source_text_available':True,
            'known_catalog_derivative_sha256':DERIV,
        }],
        'final_current_approved_original_source_proofs':[{
            'original_path':ORIGINAL,'publisher_original_sha256':SHA,
            'current_extracted_derivative_sha256':DERIV,
            'native_original_file_id':NATIVE,
            'source_extraction_status':'complete',
            'approved_original_publisher_bytes_and_current_native_identity_rehashed':True,
        }],
        'all_displayed_originals_final_rehashed_after_both_channels':True,
        'all_selected_native_chunk_spans_rehashed_again_after_both_channels':True,
        'selected_native_chunk_spans_revalidated_after_both_channels':0,
        'catalog_only_original_count':int(not original_in_native),
        'no_factual_answer_or_physical_page_citation_established':True,
    }


def evidence():
    return {'original_path':ORIGINAL,
            'original_sha256':SHA,'derived_sha256':DERIV,
            'native_original_file_id':NATIVE,
            'approved_metadata_document_rank':1,
            'publisher_PDF_method_pages_verified':[1,4],
            'source_page_primary_passages':[
                {'original_derived_excerpt':'Methods from physical PDF page one.',
                 'physical_PDF_page_validation':{'status':'verified','page':1},
                 'independent_physical_PDF_page_verified':True}
            ],
            'probable_bibliography_navigation_only_pages':[],
            'native_semantic_rank_not_promoted':True,
            'verified_source_page_excerpt_is_not_factual_entailment':True}


def test_one_step_optin_uses_existing_two_query_channels_and_full_rehash_twice():
    first=accepted()
    reread=Mock(side_effect=lambda thing,**kw: {
        **thing,
        'all_displayed_originals_final_rehashed_after_both_channels':True,
        'all_selected_native_chunk_spans_rehashed_again_after_both_channels':True})
    add=Mock(side_effect=lambda nav,**kw: {
        **nav,'source_verified_catalog_only_pdf_pages':[evidence()]})
    model=types.ModuleType('knowledge_library_semantic_query')
    model.search=lambda *args,**kwargs:{'query':args[0]}
    with (patch.dict(sys.modules,{'knowledge_library_semantic_query':model}),
          patch.object(app,'search_original_catalog',return_value={'query':QUERY}),
          patch.object(app,'combine_verified_navigation',return_value=deepcopy(first)),
          patch.object(app,'final_rehash_selected_originals',reread),
          patch.object(app,'rescue_catalog_only_pdf_page_evidence',add)):
        result=app.navigation_query(query=QUERY,top=5,path_prefix=None,
                                    max_original_mib=96,catalog_only_pdf_pages=1)
    assert reread.call_count==2
    add.assert_called_once()
    assert add.call_args.kwargs['query']==QUERY
    assert add.call_args.kwargs['selected_limit']==1
    assert add.call_args.kwargs['max_original_mib']==96
    assert result['optional_original_pdf_source_evidence_all_native_candidates_final_rechecked'] is True
    assert result['optional_PDF_page_locations_are_not_scientific_claim_entailment'] is True
    assert result['source_verified_catalog_only_pdf_pages'][0]['publisher_PDF_method_pages_verified']==[1,4]
    assert result['unique_originals_native_first_then_catalog_fallback_not_fused_relevance']==first[
        'unique_originals_native_first_then_catalog_fallback_not_fused_relevance']


def test_default_navigation_preserves_original_one_final_rehash_and_does_not_read_pdf():
    model=types.ModuleType('knowledge_library_semantic_query')
    model.search=lambda *args,**kwargs:{'query':args[0]}
    with (patch.dict(sys.modules,{'knowledge_library_semantic_query':model}),
          patch.object(app,'search_original_catalog',return_value={'query':QUERY}),
          patch.object(app,'combine_verified_navigation',return_value=accepted()),
          patch.object(app,'final_rehash_selected_originals',return_value=accepted()) as verified,
          patch.object(app,'rescue_catalog_only_pdf_page_evidence') as rescue):
        result=app.navigation_query(query=QUERY,top=5,path_prefix=None,max_original_mib=96)
    assert verified.call_count==1
    rescue.assert_not_called()
    assert 'source_verified_catalog_only_pdf_pages' not in result


def test_wrong_final_rescued_original_sha_fails_after_extra_source_read():
    final=Mock(side_effect=lambda thing,**kw:(
        {**thing,'final_current_approved_original_source_proofs':[
            {**accepted()['final_current_approved_original_source_proofs'][0],
             'publisher_original_sha256':'d'*64}]}
        if final.call_count>=2 else thing))
    model=types.ModuleType('knowledge_library_semantic_query')
    model.search=lambda *args,**kwargs:{'query':args[0]}
    with (patch.dict(sys.modules,{'knowledge_library_semantic_query':model}),
          patch.object(app,'search_original_catalog',return_value={'query':QUERY}),
          patch.object(app,'combine_verified_navigation',return_value=accepted()),
          patch.object(app,'final_rehash_selected_originals',final),
          patch.object(app,'rescue_catalog_only_pdf_page_evidence',
                       side_effect=lambda nav,**kw:{**nav,'source_verified_catalog_only_pdf_pages':[evidence()]})):
        with pytest.raises(ValueError,match='source revision changed'):
            app.navigation_query(query=QUERY,top=5,path_prefix=None,max_original_mib=96,
                                 catalog_only_pdf_pages=1)


def test_explicit_unsupported_source_page_budget_refuses_before_model_dispatch():
    model=types.ModuleType('knowledge_library_semantic_query')
    m=Mock()
    model.search=m
    with patch.dict(sys.modules,{'knowledge_library_semantic_query':model}):
        with pytest.raises(ValueError,match='unbounded'):
            app.navigation_query(query=QUERY,top=5,path_prefix=None,max_original_mib=96,
                                 catalog_only_pdf_pages=2)
    m.assert_not_called()


def test_explicit_optin_CLI_private_result_keeps_original_native_and_page_proofs_separate(tmp_path):
    target=tmp_path/'source-original.json'
    report={**accepted(),
        'source_verified_catalog_only_pdf_pages':[evidence()],
        'optional_original_pdf_source_evidence_all_native_candidates_final_rechecked':True,
        'optional_PDF_page_locations_are_not_scientific_claim_entailment':True,
    }
    args=['app','--query',QUERY,'--top','5','--catalog-only-pdf-pages','1','--output',str(target)]
    with (patch.object(sys,'argv',args),
          patch.object(app,'navigation_query',return_value=report) as navigation,
          patch.object(app,'safe_private_result_path',return_value=target),
          patch('sys.stdout',new_callable=io.StringIO)):
        app.main()
    assert target.stat().st_mode&0o077==0
    out=json.loads(target.read_bytes())
    assert len(out['source_verified_catalog_only_pdf_pages'])==1
    assert out['source_verified_catalog_only_pdf_pages'][0]['original_sha256']==SHA
    assert out['no_factual_answer_or_physical_page_citation_established'] is True
    assert out['optional_PDF_page_locations_are_not_scientific_claim_entailment'] is True
    assert navigation.call_args.kwargs['catalog_only_pdf_pages']==1


def test_invalid_optin_CLI_budget_rejected_without_retrieval(tmp_path):
    args=['app','--query',QUERY,'--top','5','--catalog-only-pdf-pages','2',
          '--output',str(tmp_path/'not-written.json')]
    with (patch.object(sys,'argv',args),
          patch.object(app,'navigation_query') as nav):
        with pytest.raises(SystemExit):
            app.main()
    nav.assert_not_called()
    assert not (tmp_path/'not-written.json').exists()


def test_unverified_final_original_missing_cannot_create_private_page_receipt(tmp_path):
    target=tmp_path/'not-written.json'
    report={**accepted(),
        'all_displayed_originals_final_rehashed_after_both_channels':False,
        'source_verified_catalog_only_pdf_pages':[evidence()]}
    args=['app','--query',QUERY,'--catalog-only-pdf-pages','1','--output',str(target)]
    with (patch.object(sys,'argv',args),
          patch.object(app,'navigation_query',return_value=report),
          patch.object(app,'safe_private_result_path',return_value=target)):
        with pytest.raises(ValueError,match='final original'):
            app.main()
    assert not target.exists()


def test_explicit_rank_four_source_page_recovery_carries_through_double_native_source_rehash():
    source=accepted()
    source['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'][0]['metadata_document_rank']=4
    rehash=Mock(side_effect=lambda combined,**kw: {
        **combined,'all_displayed_originals_final_rehashed_after_both_channels':True,
        'all_selected_native_chunk_spans_rehashed_again_after_both_channels':True})
    evidence4={**evidence(),'approved_metadata_document_rank':4}
    chosen=Mock(side_effect=lambda combined,**kw: {
        **combined,'source_verified_catalog_only_pdf_pages':[evidence4]})
    model=types.ModuleType('knowledge_library_semantic_query')
    model.search=lambda *args,**kwargs:{'query':args[0]}
    with (patch.dict(sys.modules,{'knowledge_library_semantic_query':model}),
          patch.object(app,'search_original_catalog',return_value={'query':QUERY}),
          patch.object(app,'combine_verified_navigation',return_value=deepcopy(source)),
          patch.object(app,'final_rehash_selected_originals',rehash),
          patch.object(app,'rescue_catalog_only_pdf_page_evidence',chosen)):
        result=app.navigation_query(query=QUERY,top=5,path_prefix=None,
              max_original_mib=96,catalog_only_pdf_pages=1,catalog_only_pdf_rank=4)
    assert rehash.call_count==2
    chosen.assert_called_once()
    assert chosen.call_args.kwargs['catalog_original_rank']==4
    assert result['source_verified_catalog_only_pdf_pages'][0]['approved_metadata_document_rank']==4
    assert result['optional_original_pdf_source_evidence_all_native_candidates_final_rechecked']
    assert result['unique_originals_native_first_then_catalog_fallback_not_fused_relevance']==source[
        'unique_originals_native_first_then_catalog_fallback_not_fused_relevance']


@pytest.mark.parametrize('top,pages,rank',[(5,0,4),(5,1,6),(5,1,0),(5,1,True)])
def test_unapproved_rank_selection_or_unsupported_catalog_budget_rejected_before_model(
        top,pages,rank):
    model=types.ModuleType('knowledge_library_semantic_query')
    fake=Mock()
    model.search=fake
    with patch.dict(sys.modules,{'knowledge_library_semantic_query':model}):
        with pytest.raises(ValueError,match='unbounded|rank'):
            app.navigation_query(query=QUERY,top=top,path_prefix=None,max_original_mib=96,
                 catalog_only_pdf_pages=pages,catalog_only_pdf_rank=rank)
    fake.assert_not_called()


def test_CLI_explicit_fourth_approved_title_selection_is_not_a_new_semantic_rank(tmp_path):
    target=tmp_path/'source.json'
    recovered={**evidence(),'approved_metadata_document_rank':4}
    result={**accepted(),'source_verified_catalog_only_pdf_pages':[recovered],
        'optional_original_pdf_source_evidence_all_native_candidates_final_rechecked':True,
        'optional_PDF_page_locations_are_not_scientific_claim_entailment':True}
    args=['app','--query',QUERY,'--top','5','--catalog-only-pdf-pages','1',
          '--catalog-only-pdf-rank','4','--output',str(target)]
    with (patch.object(sys,'argv',args),
          patch.object(app,'navigation_query',return_value=result) as nav,
          patch.object(app,'safe_private_result_path',return_value=target),
          patch('sys.stdout',new_callable=io.StringIO)):
        app.main()
    assert target.is_file()
    assert target.stat().st_mode&0o077==0
    payload=json.loads(target.read_bytes())
    assert payload['source_verified_catalog_only_pdf_pages'][0]['approved_metadata_document_rank']==4
    assert payload['no_factual_answer_or_physical_page_citation_established'] is True
    assert nav.call_args.kwargs['catalog_only_pdf_rank']==4
