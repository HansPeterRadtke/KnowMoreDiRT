"""Archived offline PDF source page receipts must be revalidated against original bytes."""
from __future__ import annotations
import copy
import hashlib
import json
import sqlite3

import pytest

import test_approved_original_catalog_discovery as fbase
from file_system_catalog.large_original_source_lookup import search_large_original_source
from file_system_catalog.frozen_original_pdf_receipt_check import revalidate_broad_pdf_receipt
from file_system_catalog.pdf_source_navigation import role_annotated_publisher_result


@pytest.fixture
def approved(tmp_path):
    f=fbase.ApprovedOriginalCatalogNavigationTests()
    f.setUp()
    try:
        path='graphics/clothing-ray-wave-rendering.pdf'
        derived=f.derived/(path+'.txt')
        derived.parent.mkdir(parents=True,exist_ok=True)
        text=(
            'KMD source provenance:\n'
            '[[SOURCE UNIT: PDF page 1]]\n'
            'Vulkan pipeline barriers coordinate execution and memory visibility. '
            'A caller uses VkCmdPipelineBarrier2 with VkDependencyInfo to express '
            'source stage and destination stage synchronization. '
            'This source is about memory barriers and pipeline stages. \n'
            '[[SOURCE UNIT: PDF page 2]]\n'
            'A second page discusses buffer resources and graphics queues. \n'
        )
        derived.write_bytes(text.encode())
        with sqlite3.connect(f.sm) as db:
            db.execute("UPDATE originals SET status='complete',derived_path=?,derived_sha256=?,error=NULL WHERE source_path=?",
                       (path+'.txt',hashlib.sha256(derived.read_bytes()).hexdigest(),path))
        same=lambda _pdf,_sha,passages:[{
                'status':'verified','page':1,'page_text_sha256':'a'*64,
                'start_char':1,'end_char':85,'basis':'derivative_label_confirmed',
        } for _ in passages]
        prior=search_large_original_source(
            original_path=path,query='Vulkan pipeline barriers',
            original_root=f.orig,derived_root=f.derived,
            catalog=f.manifest,acquired_ledger=f.ledger,
            source_map_db=f.sm,native_db=f.native,
            top=2,snippet_characters=350,page_verifier=same)
        prior=role_annotated_publisher_result(
            prior,separate_probable_toc=False,requested_passages=2)
        receipt={
            'schema':'kmd.optin_broad_original_body_pdf_source_discovery.v1',
            'independent_verified_current_originals':[
                {'lexical_rank':1,'publisher_and_native_source_result':prior}],
            'verified_originals_count':1,
            'separate_SQlite_databases_not_atomic_cross_store':True,
            'cross_store_atomic_immutable_source_generation_pinned':False,
        }
        yield f,path,derived,receipt,same
    finally:
        f.doCleanups()


def check(f,receipt,verifier):
    return revalidate_broad_pdf_receipt(
        receipt=receipt,original_root=f.orig,derived_root=f.derived,
        catalog=f.manifest,acquired_ledger=f.ledger,
        source_map_db=f.sm,native_db=f.native,page_verifier=verifier,
    )


def test_positive_returned_proof_rehashed_and_no_source_mutation(approved):
    f,path,derived,receipt,verifier=approved
    originals=[f.records[path]['source'],derived,f.manifest,f.ledger]
    originals_before=[p.read_bytes() for p in originals]
    result=check(f,receipt,verifier)
    assert result["current_attested_originals"]==1
    assert result["retained_verified_physical_pdf_page_occurrences"]==len(
        receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]["source_excerpt_candidates"]
    )
    assert result["no_shared_immutable_atomic_generation_pinned_across_databases"]
    assert not result["not_a_factual_answer_or_claim_entailment_evaluation"] is False
    assert [p.read_bytes() for p in originals]==originals_before
    assert result["current_originals"][0]["current_native_original_filedb_id"]==11


def test_changed_publisher_original_rejected(approved):
    f,path,derived,receipt,verifier=approved
    original=f.records[path]['source']
    original.write_bytes(original.read_bytes()+b'append malicious changed original')
    with pytest.raises(ValueError,match='changed from acquisition'):
        check(f,receipt,verifier)


def test_changed_extracted_text_rejected(approved):
    f,path,derived,receipt,verifier=approved
    derived.write_bytes(derived.read_bytes()+b' injected fake source text')
    with pytest.raises(ValueError,match='differs from source map'):
        check(f,receipt,verifier)


@pytest.mark.parametrize('field,value',[
    ('title','A source retitled after original retrieval'),
    ('rights_note','New incompatible private use restriction'),
])
def test_changed_approved_title_or_rights_rejected(approved,field,value):
    f,path,derived,receipt,verifier=approved
    data=json.loads(f.manifest.read_text())
    for row in data['sources']:
        if row['path']==path:row[field]=value
    f.manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='current approved identity'):
        check(f,receipt,verifier)


def test_changed_native_identity_rejected(approved):
    f,path,derived,receipt,verifier=approved
    with sqlite3.connect(f.native) as db:
        db.execute("UPDATE filesystem_entries SET id=321 WHERE relative_path_display=?",(path,))
    with pytest.raises(ValueError,match='native source revision'):
        check(f,receipt,verifier)


def test_source_map_derivative_revision_moved_rejected(approved):
    f,path,derived,receipt,verifier=approved
    with sqlite3.connect(f.sm) as db:
        db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",('b'*64,path))
    with pytest.raises(ValueError,match='differs from source map'):
        check(f,receipt,verifier)


def test_changed_pdf_page_content_proof_rejected(approved):
    f,path,derived,receipt,verifier=approved
    def changed(pdf,sha,rows):
        same=verifier(pdf,sha,rows)
        same[0]['page_text_sha256']='f'*64
        return same
    with pytest.raises(ValueError,match='page proof differs'):
        check(f,receipt,changed)


def test_archived_forged_pdf_page_digest_rejected(approved):
    f,path,derived,receipt,verifier=approved
    modified=copy.deepcopy(receipt)
    row=modified['independent_verified_current_originals'][0]['publisher_and_native_source_result']['source_excerpt_candidates'][0]
    row['physical_PDF_page_validation']['page_text_sha256']='1'*64
    with pytest.raises(ValueError,match='page proof differs'):
        check(f,modified,verifier)


def test_corrupt_archived_excerpt_rejected_even_if_page_verifier_would_claim_valid(approved):
    f,path,derived,receipt,verifier=approved
    modified=copy.deepcopy(receipt)
    row=modified['independent_verified_current_originals'][0]['publisher_and_native_source_result']['source_excerpt_candidates'][0]
    row['original_derived_excerpt']='Not actually in the publisher original'
    with pytest.raises(ValueError,match='SHA-attested source interval'):
        check(f,modified,verifier)


def test_cross_page_excerpt_boundary_rejected(approved):
    f,path,derived,receipt,verifier=approved
    modified=copy.deepcopy(receipt)
    row=modified['independent_verified_current_originals'][0]['publisher_and_native_source_result']['source_excerpt_candidates'][0]
    full=derived.read_text()
    first=full.index('[[SOURCE UNIT: PDF page 1]]')
    second=full.index('[[SOURCE UNIT: PDF page 2]]')
    row['source_start_char']=first
    row['source_end_char']=len(full)
    row['source_span_sha256']=hashlib.sha256(full[first:].encode()).hexdigest()
    assert row['excerpt_end_char']<=second
    with pytest.raises(ValueError,match='crosses original PDF source-unit'):
        check(f,modified,verifier)


def test_role_forgery_rejected(approved):
    f,path,derived,receipt,verifier=approved
    modified=copy.deepcopy(receipt)
    row=modified['independent_verified_current_originals'][0]['publisher_and_native_source_result']['source_excerpt_candidates'][0]
    row['pdf_source_excerpt_role']['classification']='probable_table_of_contents'
    with pytest.raises(ValueError,match='table-of-contents role'):
        check(f,modified,verifier)


def test_revision_changed_during_physical_page_proof_rejected(approved):
    f,path,derived,receipt,verifier=approved
    def mutate(pdf,sha,rows):
        with sqlite3.connect(f.native) as db:
            db.execute('UPDATE filesystem_entries SET id=123 WHERE relative_path_display=?',(path,))
        return verifier(pdf,sha,rows)
    with pytest.raises(ValueError,match='revision'):
        check(f,receipt,mutate)


def test_no_verified_current_page_if_physical_reader_no_longer_supports_it(approved):
    f,path,derived,receipt,verifier=approved
    def unreadable(pdf,sha,rows):
        return [{'status':'unverified','reason':'layout changed'} for _ in rows]
    with pytest.raises(ValueError,match='no longer verifiable'):
        check(f,receipt,unreadable)


def test_empty_historical_query_does_not_claim_corpus_absence(approved):
    f,path,derived,receipt,verifier=approved
    modified=copy.deepcopy(receipt)
    modified['independent_verified_current_originals']=[]
    modified['verified_originals_count']=0
    result=check(f,modified,verifier)
    assert result['current_attested_originals']==0
    assert result['empty_original_receipt_does_not_prove_subject_absent'] is True
    assert result['zero_selected_originals_cannot_attest_any_publisher_source'] is True
    assert result['all_original_document_SHA_derivative_SHA_source_map_native_ID_rechecked_after_pages'] is False


@pytest.mark.parametrize('malicious', [
    {"schema":"not-KMD-receipt"},
    {"schema":"kmd.optin_broad_original_body_pdf_source_discovery.v1",
     "independent_verified_current_originals":[],"verified_originals_count":0,
     "separate_SQlite_databases_not_atomic_cross_store":True,
     "cross_store_atomic_immutable_source_generation_pinned":True},
])
def test_invalid_or_falsely_atomic_receipt_rejected(approved,malicious):
    f,path,derived,receipt,verifier=approved
    with pytest.raises(ValueError,match='unsupported'):
        check(f,malicious,verifier)



def test_changed_approved_source_URL_rejected(approved):
    f,path,derived,receipt,verifier=approved
    catalog=json.loads(f.manifest.read_text())
    for item in catalog['sources']:
        if item['path']==path:
            item['source_url']='https://example.net/changed-publisher-original-identity'
    f.manifest.write_text(json.dumps(catalog))
    with pytest.raises(ValueError,match='current approved identity'):
        check(f,receipt,verifier)



def test_old_unverified_pdf_page_never_silently_upgraded(approved):
    f,path,derived,receipt,verifier=approved
    changed=copy.deepcopy(receipt)
    result=changed['independent_verified_current_originals'][0]['publisher_and_native_source_result']
    for row in result['source_excerpt_candidates']:
        row['physical_PDF_page_validation']={
            'status':'unverified','reason':'original page proof absent'}
        row['independent_physical_PDF_page_verified']=False
        row['pdf_source_excerpt_role']['pdf_physical_page_location_verified']=False
    result['independently_physically_verified_publisher_PDF_pages']=0
    got=check(f,changed,verifier)
    assert got['retained_verified_physical_pdf_page_occurrences']==0
    assert got['current_originals'][0]['old_unverified_page_locations_remain_unverified']>=1


def test_forbid_forged_per_source_shared_atomic_generation_claim(approved):
    f,path,derived,receipt,verifier=approved
    changed=copy.deepcopy(receipt)
    source=changed['independent_verified_current_originals'][0]['publisher_and_native_source_result']
    source['cross_store_atomic_immutable_source_generation_pinned']=True
    with pytest.raises(ValueError,match='current approved identity'):
        check(f,changed,verifier)



def test_tampered_probable_contents_page_count_rejected(approved):
    f,path,derived,receipt,verifier=approved
    change=copy.deepcopy(receipt)
    original=change["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    original["probable_toc_navigation_page_occurrences_in_separate_group"]=2
    with pytest.raises(ValueError,match="navigation page count inconsistent"):
        check(f,change,verifier)


def test_tampered_stored_physical_page_role_proof_flag_rejected(approved):
    f,path,derived,receipt,verifier=approved
    change=copy.deepcopy(receipt)
    row=change["independent_verified_current_originals"][0]["publisher_and_native_source_result"]["source_excerpt_candidates"][0]
    row["pdf_source_excerpt_role"]["pdf_physical_page_location_verified"]=False
    with pytest.raises(ValueError,match="table-of-contents role"):
        check(f,change,verifier)



def test_single_source_original_pdf_receipt_supported(approved):
    f,path,derived,receipt,verifier=approved
    single=copy.deepcopy(
        receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    )
    assert single["schema"]=="kmd.readonly_full_extracted_approved_original_pdf_search.v1"
    result=check(f,single,verifier)
    assert result["current_attested_originals"]==1
    assert result["archived_source_lookup_schema"]==single["schema"]


def test_multi_source_wrong_count_and_duplicate_identity_rejected(approved):
    f,path,derived,receipt,verifier=approved
    source=copy.deepcopy(
        receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    )
    multi={"schema":"kmd.readonly_explicit_multi_original_PDF_source_comparison.v1",
           "selected_original_count":2,
           "selected_original_paths_in_explicit_caller_order":[path,path],
           "independently_source_ranked_results_in_selected_order":[source,copy.deepcopy(source)],
           "each_selected_current_original_and_derived_full_SHA_and_native_ID_rechecked_after_all_results":True}
    with pytest.raises(ValueError,match="duplicate"):
        check(f,multi,verifier)
    multi["selected_original_count"]=3
    with pytest.raises(ValueError,match="inconsistent"):
        check(f,multi,verifier)


def synthetic_bibliography_original_receipt(approved, *, separate: bool):
    """Fully revision-bound synthetic source; fake physical verifier is test-only."""
    f,path,derived,_existing,_verifier=approved
    text=(
        'KMD source provenance:\n'
        '[[SOURCE UNIT: PDF page 1]]\n'
        '[11] A. Author, "Overlap speech recognition," in Proc. Spoken Science, 2025, pp. 10-15.\n'
        '[12] B. Writer, "Overlap speech recognition," IEEE Journal, vol. 7, 2024.\n'
        '[13] C. Author, "Overlap speech recognition," arXiv preprint, 2024.\n'
        '[14] D. Writer, "Overlap speech recognition," in Proc. Workshop, 2023.\n'
        '[[SOURCE UNIT: PDF page 2]]\n'
        'Our actual overlap speech recognition experiments test speaker identification '
        'and time-constrained error rate on mixtures of two speakers at equal loudness.\n'
    )
    derived.write_text(text)
    with sqlite3.connect(f.sm) as db:
        db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",
                   (hashlib.sha256(derived.read_bytes()).hexdigest(),path))
    fake=lambda _pdf,_sha,rows:[{
        "status":"verified","page":1,"page_text_sha256":"a"*64,
        "start_char":0,"end_char":60,"basis":"derivative_label_confirmed"
    } for _ in rows]
    selected=search_large_original_source(
        original_path=path,query="overlap speech recognition",
        original_root=f.orig,derived_root=f.derived,
        catalog=f.manifest,acquired_ledger=f.ledger,
        source_map_db=f.sm,native_db=f.native,
        top=3,snippet_characters=900,page_verifier=fake,
    )
    role=role_annotated_publisher_result(
        selected,separate_probable_toc=False,requested_passages=2,
        separate_probable_references=separate,
    )
    return {
        "schema":"kmd.optin_broad_original_body_pdf_source_discovery.v1",
        "independent_verified_current_originals":[
            {"lexical_rank":1,"publisher_and_native_source_result":role}
        ],
        "verified_originals_count":1,
        "separate_SQlite_databases_not_atomic_cross_store":True,
        "cross_store_atomic_immutable_source_generation_pinned":False,
        "separate_probable_references_requested":separate,
        "probable_bibliography_physical_pages_separately_retained":
            role["probable_bibliography_navigation_page_occurrences_in_separate_group"],
    },fake


def test_optional_bibliography_receipt_physically_revalidates_all_selected_groups(approved):
    f,path,derived,existing,_=approved
    receipt,verifier=synthetic_bibliography_original_receipt(approved,separate=True)
    row=receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    assert row["probable_bibliography_navigation_page_occurrences_in_separate_group"]>=1
    expected=(
        len(row["source_excerpt_candidates"])
        +len(row["possible_bibliography_navigation_excerpts_separate_from_source_passages"])
    )
    valid=check(f,receipt,verifier)
    assert valid["current_attested_originals"]==1
    assert valid["retained_verified_physical_pdf_page_occurrences"]==expected
    assert valid["current_originals"][0]["original_source_excerpt_count_revalidated"]==expected


def test_archived_bibliography_count_tampering_refused(approved):
    f,path,derived,_,_=approved
    receipt,verifier=synthetic_bibliography_original_receipt(approved,separate=True)
    source=receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    assert source["probable_bibliography_navigation_page_occurrences_in_separate_group"]>=1
    source["probable_bibliography_navigation_page_occurrences_in_separate_group"]+=1
    receipt["probable_bibliography_physical_pages_separately_retained"]+=1
    with pytest.raises(ValueError,match="bibliography navigation page count inconsistent"):
        check(f,receipt,verifier)


def test_archived_bibliography_role_forgery_refused(approved):
    f,path,derived,_,_=approved
    receipt,verifier=synthetic_bibliography_original_receipt(approved,separate=True)
    source=receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    item=source["possible_bibliography_navigation_excerpts_separate_from_source_passages"][0]
    item["pdf_source_excerpt_role"]["classification"]="unclassified_original_text"
    with pytest.raises(ValueError,match="bibliography role disagrees"):
        check(f,receipt,verifier)


def test_archived_bibliography_without_explicit_request_refused(approved):
    f,path,derived,_,_=approved
    receipt,verifier=synthetic_bibliography_original_receipt(approved,separate=True)
    source=receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    source["separate_probable_references_requested"]=False
    receipt["separate_probable_references_requested"]=False
    with pytest.raises(ValueError,match="unexpected separated reference excerpts"):
        check(f,receipt,verifier)


def test_old_pre_bibliography_annotation_still_attested_without_new_role_claim(approved):
    f,path,derived,_,_=approved
    receipt,verifier=synthetic_bibliography_original_receipt(approved,separate=False)
    source=receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    main=source["source_excerpt_candidates"]
    assert any(r["pdf_source_excerpt_role"]["classification"]=="probable_bibliography"
               for r in main)
    for row in main:
        if row["pdf_source_excerpt_role"]["classification"]=="probable_bibliography":
            row["pdf_source_excerpt_role"]["classification"]="unclassified_original_text"
            for key in ("visible_numbered_bibliography_entries",
                        "visible_author_year_reference_leads",
                        "author_year_distinct_years",
                        "bibliography_publication_format_cues",
                        "references_heading_in_excerpt",
                        "unclassified_excerpt_proves_factual_claim"):
                row["pdf_source_excerpt_role"].pop(key,None)
    source.pop("separate_probable_references_requested",None)
    source.pop("probable_bibliography_navigation_page_occurrences_in_separate_group",None)
    source.pop("possible_bibliography_navigation_excerpts_separate_from_source_passages",None)
    receipt.pop("separate_probable_references_requested",None)
    receipt.pop("probable_bibliography_physical_pages_separately_retained",None)
    valid=check(f,receipt,verifier)
    assert valid["retained_verified_physical_pdf_page_occurrences"]==len(main)


def test_bibliography_reference_group_duplicate_source_excerpt_refused(approved):
    f,path,derived,_,_=approved
    receipt,verifier=synthetic_bibliography_original_receipt(approved,separate=True)
    row=receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    duplicate=copy.deepcopy(row["possible_bibliography_navigation_excerpts_separate_from_source_passages"][0])
    row["source_excerpt_candidates"].append(duplicate)
    row["returned_extracted_source_passage_candidates"]+=1
    row["independently_physically_verified_publisher_PDF_pages"]+=1
    with pytest.raises(ValueError,match="duplicated in navigation groups"):
        check(f,receipt,verifier)


def test_pre_author_year_navigation_annotation_legacy_receipt_can_revalidate(approved):
    f,path,derived,_,_=approved
    receipt,verifier=synthetic_bibliography_original_receipt(approved,separate=False)
    source=receipt["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    # Simulate precisely an older numbered-bibliography-only annotation on
    # publisher source text with four author/year reference leads.
    first=source["source_excerpt_candidates"][0]
    from file_system_catalog import pdf_source_navigation as nav
    old_classifier=nav.classify_pdf_source_excerpt
    oldrole=first["pdf_source_excerpt_role"]
    oldrole["classification"]="unclassified_original_text"
    oldrole.pop("visible_author_year_reference_leads",None)
    oldrole.pop("author_year_distinct_years",None)
    # Test the backwards-compatibility gate with an isolated synthetic
    # current excerpt containing real author/year pattern; source and
    # derivative SHA remain bound to the synthetic fixture.
    original_body=derived.read_text()
    new_body=original_body.replace(
        "[11] A. Author, \"Overlap speech recognition,\" in Proc. Spoken Science, 2025, pp. 10-15.",
        "A. Author. 2023. Overlap speech recognition in Proc. Spoken Science."
    ).replace(
        "[12] B. Writer, \"Overlap speech recognition,\" IEEE Journal, vol. 7, 2024.",
        "B. Writer. 2024. Overlap speech recognition, IEEE Journal."
    ).replace(
        "[13] C. Author, \"Overlap speech recognition,\" arXiv preprint, 2024.",
        "C. Scientist. 2025. Overlap speech recognition, arXiv preprint."
    ).replace(
        "[14] D. Writer, \"Overlap speech recognition,\" in Proc. Workshop, 2023.",
        "D. Engineer. 2016. Overlap speech recognition in Proc. Workshop."
    )
    # A historical receipt cannot simply be rebound to different source
    # bytes. Instead generate a valid original reader result for that new
    # fixture and then remove only fields from a previous classifier.
    assert new_body != original_body
    derived.write_text(new_body)
    with sqlite3.connect(f.sm) as db:
        db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",
                   (hashlib.sha256(derived.read_bytes()).hexdigest(),path))
    fresh=search_large_original_source(
        original_path=path,query="overlap speech recognition",
        original_root=f.orig,derived_root=f.derived,
        catalog=f.manifest,acquired_ledger=f.ledger,
        source_map_db=f.sm,native_db=f.native,
        top=2,snippet_characters=900,page_verifier=verifier,
    )
    annotated=role_annotated_publisher_result(
        fresh,separate_probable_toc=False,requested_passages=2,
        separate_probable_references=False,
    )
    classified=[q for q in annotated["source_excerpt_candidates"]
                if q["pdf_source_excerpt_role"]["classification"]=="probable_bibliography"]
    assert classified
    for q in classified:
        role=q["pdf_source_excerpt_role"]
        role["classification"]="unclassified_original_text"
        role.pop("visible_author_year_reference_leads",None)
        role.pop("author_year_distinct_years",None)
    changed={
        "schema":"kmd.optin_broad_original_body_pdf_source_discovery.v1",
        "independent_verified_current_originals":[
            {"lexical_rank":1,"publisher_and_native_source_result":annotated}
        ],
        "verified_originals_count":1,
        "separate_SQlite_databases_not_atomic_cross_store":True,
        "separate_probable_references_requested":False,
        "probable_bibliography_physical_pages_separately_retained":0,
    }
    assert check(f,changed,verifier)["current_attested_originals"]==1
    # Current-vintage claims MUST NOT forge a legacy downgrade.
    newest=copy.deepcopy(changed)
    fake=newest["independent_verified_current_originals"][0]["publisher_and_native_source_result"]
    for q in fake["source_excerpt_candidates"]:
        if q["pdf_source_excerpt_role"]["classification"]=="unclassified_original_text":
            q["pdf_source_excerpt_role"]["visible_author_year_reference_leads"]=0
    with pytest.raises(ValueError,match="bibliography role disagrees"):
        check(f,newest,verifier)
