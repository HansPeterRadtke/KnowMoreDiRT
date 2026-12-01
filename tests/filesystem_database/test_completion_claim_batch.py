"""New-completion quantitative source QA is a bounded, no-truth-verdict gate."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import pytest

from file_system_catalog.completion_claim_batch import (
    FrozenCompletion, REVIEW_RISK, SUMMARY_SCHEMA,
    freeze_incremental_completion_receipts, summarize_current_native_claim_review,
)

SOURCE="ai-agents/exemplar-offline-original.pdf"
ORIGINAL="a"*64
DERIVED="b"*64
NODE="c"*64
ROOT="d"*64
CLAIM="e"*64
EXCERPT="f"*64


def frozen(path=SOURCE,sha=ORIGINAL,derivative=DERIVED,nodes=1):
    return FrozenCompletion(path,sha,derivative,nodes,"source_cursor_from_verified_journal_001")


def journal(path=SOURCE,nodes=1):
    return {
      "schema":"kmd.private_incremental_current_source_summary_provenance_cursor_batch.v1",
      "all_selected_originals_verified":True,
      "originals_acquisition_receipts_rechecked_against_current_source_map":True,
      "source_map_native_and_publisher_file_views_not_atomic":True,
      "publisher_original_files_and_derived_files_unchanged":True,
      "selected_completion_events":1,
      "selected_unique_source_paths":1,
      "new_complete_originals_physically_verified":1,
      "source_paths_duplicated_within_page":0,
      "checks":[{
          "status":"verified","original_path":path,
          "publisher_original_sha256_reverified":ORIGINAL,
          "derived_original_sha256_reverified":DERIVED,
          "current_native_summary_nodes_fully_verified":nodes,
          "source_event_cursor":"source_cursor_from_verified_journal_001",
          "all_summary_nodes_source_spans_and_embeddings_reverified":True,
          "all_original_text_covered_by_recursive_summary_graph":True
      }]
    }


def claim(status="exact_numeric_text_occurs_in_extracted_source",kind="quantified_summary_claim",
          numeric="77.0%",source_count=1):
    return {
      "review_kind":kind,
      "evidence_status":status,
      "automatic_truth_verdict":"NONE",
      "claim_sha256":CLAIM,
      **({"matched_value":numeric} if kind=="quantified_summary_claim" else {}),
      "source_evidence":[{
         "excerpt_sha256":EXCERPT,
         "start_char":310,"end_char":450,
         "source_unit_label":"PDF page 7",
         "source_excerpt":"Private original words never leave the claim summary."
      } for _ in range(source_count)],
      "claim_text":"This generated numerical claim also never leaves the compact report."
    }


def review(claims=None,path=SOURCE,nodes=1):
    if claims is None:claims=[claim()]
    evidence={
       "schema":"kmd.read_only_summary_claim_evidence_candidates.v1",
       "automatic_factual_accuracy_or_fidelity_verdict":"NOT_PROVIDED",
       "review_candidates":len(claims),"claims":claims,
    }
    return {
       "schema":"kmd.current_original_root_claim_evidence_review.v1",
       "original_path":path,
       "original_sha256":ORIGINAL,
       "derived_sha256":DERIVED,
       "current_native_root_summary_sha256":ROOT,
       "original_and_native_tree_checked_again_after_review":True,
       "cannot_automatically_establish_factual_truth":True,
       "verified_complete_native_source_tree":{
           "current_native_summary_nodes_fully_verified":nodes
       },
       "all_native_node_claim_reviews":[{
           "node_id":f"node-{i}",
           "native_summary_sha256":NODE,
           "claim_evidence":deepcopy(evidence),
       } for i in range(nodes)],
       "root_text_retrieval_hypothesis_not_authoritative":
           "Private model-generated summary never leaves the compact report."
    }


def test_one_verified_source_completion_frozen():
    r=freeze_incremental_completion_receipts([journal()])
    assert r==(frozen(),)
    assert r[0].original_sha256==ORIGINAL


def test_two_journal_pages_accept_new_sources_and_empty_later_page():
    j1=journal()
    j2=journal("graphics/another-original.pdf")
    j3=journal()
    j3["checks"]=[]
    j3["selected_completion_events"]=0
    j3["selected_unique_source_paths"]=0
    j3["new_complete_originals_physically_verified"]=0
    result=freeze_incremental_completion_receipts([j1,j2,j3])
    assert [x.original_path for x in result]==[SOURCE,"graphics/another-original.pdf"]


def test_empty_journal_does_not_falsely_satisfy_completions():
    j=journal()
    j["checks"]=[]
    j["selected_completion_events"]=j["selected_unique_source_paths"]=0
    j["new_complete_originals_physically_verified"]=0
    with pytest.raises(ValueError,match="no newly verified"):
        freeze_incremental_completion_receipts([j])


def test_duplicate_original_across_journals_is_not_double_counted():
    with pytest.raises(ValueError,match="duplicate"):
        freeze_incremental_completion_receipts([journal(),journal()])


@pytest.mark.parametrize("invalid",["../escape.pdf","/absolute/file.pdf","books//file.pdf",
                                     "books\\bad.pdf","books/not-a-pdf","books/\x00.pdf"])
def test_unsafe_original_paths_rejected(invalid):
    with pytest.raises(ValueError,match="malformed"):
        freeze_incremental_completion_receipts([journal(invalid)])


@pytest.mark.parametrize("field",[
  "all_selected_originals_verified",
  "originals_acquisition_receipts_rechecked_against_current_source_map",
  "source_map_native_and_publisher_file_views_not_atomic",
  "publisher_original_files_and_derived_files_unchanged",
])
def test_unverified_completion_receipt_refused(field):
    j=journal();j[field]=False
    with pytest.raises(ValueError,match="incomplete"):
        freeze_incremental_completion_receipts([j])


def test_mismatched_event_number_refused():
    j=journal();j["selected_completion_events"]=2
    with pytest.raises(ValueError,match="incomplete"):
        freeze_incremental_completion_receipts([j])


def test_bad_original_or_derived_sha_rejected():
    for field in ("publisher_original_sha256_reverified","derived_original_sha256_reverified"):
        j=journal();j["checks"][0][field]="not_SHA"
        with pytest.raises(ValueError,match="malformed"):
            freeze_incremental_completion_receipts([j])


def test_absent_nodes_are_not_current_success():
    j=journal(nodes=0)
    with pytest.raises(ValueError,match="unbounded"):
        freeze_incremental_completion_receipts([j])


def test_source_graph_review_retains_literal_location_not_factual_approval():
    result=summarize_current_native_claim_review(frozen(),review())
    assert result["new_source_claim_candidate_count"]==1
    assert result["unattributed_or_unlocated_numeric_review_candidates"]==0
    assert result["factual_accuracy_not_automatically_determined"]
    assert result["claim_locators"][0]["value"]=="77.0%"
    assert result["claim_locators"][0]["review_priority_label"]=="numeric_literal_found_attribution_not_verified"
    text=str(result)
    assert "never leaves" not in text
    assert "source_excerpt" not in result["claim_locators"][0]
    assert result["claim_locators"][0]["source_anchor_locations"][0][
        "extracted_source_unit_label_not_physical_page_proof"]=="PDF page 7"


def test_number_absent_from_extracted_source_is_figure_review_not_a_false_factual_verdict():
    result=summarize_current_native_claim_review(
      frozen(),
      review([claim("not_found_in_extracted_text_check_original_figures",numeric="91.0%")])
    )
    assert result["unattributed_or_unlocated_numeric_review_candidates"]==1
    assert result["claim_locators"][0]["review_priority_label"]=="publisher_figure_or_missing_extracted_text_review"
    assert result["factual_accuracy_not_automatically_determined"]


def test_explicit_percentage_point_unit_is_high_priority_source_metric_review():
    original=frozen()
    reviewed=review([
        claim("percentage_point_unit_not_percent_rate_review",numeric="39.3%")
    ])
    report=summarize_current_native_claim_review(original,reviewed)
    assert report["unattributed_or_unlocated_numeric_review_candidates"]==1
    assert report["candidate_status_counts"]=={
        "percentage_point_unit_not_percent_rate_review":1
    }
    assert report["claim_locators"][0]["review_priority_label"]==(
        "original_percentage_points_vs_percent_metric_review"
    )
    assert report["factual_accuracy_not_automatically_determined"]


def test_decimal_review_survives_batch_and_is_never_numeric_support():
    report=summarize_current_native_claim_review(frozen(),review([
        claim("different_decimal_magnitude_check_original_render",numeric="99%"),
        claim("exact_numeric_text_occurs_in_extracted_source",numeric="-0.99%")
    ]))
    assert report["unattributed_or_unlocated_numeric_review_candidates"]==1
    assert report["claim_locators"][0]["review_priority_label"]==(
        "original_numeric_glyph_and_decimal_magnitude_review")
    assert report["claim_locators"][1]["value"]=="-0.99%"
    assert report["factual_accuracy_not_automatically_determined"]

def test_bare_number_without_unit_requires_table_and_attribution_review():
    result=summarize_current_native_claim_review(
      frozen(),review([claim("number_without_percent_symbol_check_original_table_or_figure_unit")])
    )
    assert result["unattributed_or_unlocated_numeric_review_candidates"]==1
    assert result["claim_locators"][0]["review_priority_label"]=="original_table_unit_and_subject_review"


def test_conditional_forecast_candidate_never_becomes_error_verdict():
    result=summarize_current_native_claim_review(
      frozen(),review([claim("conditional_language_in_candidate_source_passage",
                            kind="possible_forecast_reported_as_result")])
    )
    assert result["unattributed_or_unlocated_numeric_review_candidates"]==1
    assert result["claim_locators"][0]["value"] is None


@pytest.mark.parametrize("change",["path","source_sha","derived_sha","native_nodes","truth"])
def test_mismatched_original_or_falsely_certified_native_review_refused(change):
    original=frozen()
    c=review()
    if change=="path":c["original_path"]="other.pdf"
    elif change=="source_sha":c["original_sha256"]="5"*64
    elif change=="derived_sha":c["derived_sha256"]="6"*64
    elif change=="native_nodes":c["verified_complete_native_source_tree"]["current_native_summary_nodes_fully_verified"]=3
    else:c["cannot_automatically_establish_factual_truth"]=False
    with pytest.raises(ValueError,match="not proven current"):
        summarize_current_native_claim_review(original,c)


def test_generated_summary_forged_truth_verdict_refused():
    c=review()
    c["all_native_node_claim_reviews"][0]["claim_evidence"]["claims"][0]["automatic_truth_verdict"]="CORRECT"
    with pytest.raises(ValueError,match="falsely authoritative"):
        summarize_current_native_claim_review(frozen(),c)


def test_native_excerpt_locator_tamper_rejected():
    c=review()
    c["all_native_node_claim_reviews"][0]["claim_evidence"]["claims"][0]["source_evidence"][0]["start_char"]=-1
    with pytest.raises(ValueError,match="malformed publisher"):
        summarize_current_native_claim_review(frozen(),c)


def test_unknown_future_claim_status_fails_closed_without_inventing_verdict():
    c=review([claim("source_model_label_proven_correct")])
    with pytest.raises(ValueError,match="unrecognized source claim"):
        summarize_current_native_claim_review(frozen(),c)


def test_no_claims_are_valid_provenance_no_truth_assertion():
    s=summarize_current_native_claim_review(frozen(),review([]))
    assert s["new_source_claim_candidate_count"]==0
    assert s["candidate_status_counts"]=={}
    assert s["factual_accuracy_not_automatically_determined"]


def test_overlong_review_source_evidence_rejected():
    with pytest.raises(ValueError,match="unbounded original-source anchors"):
        summarize_current_native_claim_review(frozen(),review([claim(source_count=7)]))


# CLI-level safety tests are disposable synthetic SQLite/private audit
# fixtures only. The independent real acceptance runs below use the actual
# approved publisher originals and real native FileDB, not these mocks.
import json
import os
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2] / "scripts"))
import raspi_new_completion_claim_batch as batch_cli


@pytest.fixture
def private_batch(tmp_path,monkeypatch):
    audit=tmp_path/"private-audit"
    audit.mkdir(mode=0o700)
    originals=tmp_path/"originals"
    pdf=originals/SOURCE
    pdf.parent.mkdir(parents=True,exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4\nsynthetic only\n")
    derived=tmp_path/"derived"
    derived.mkdir()
    catalog=tmp_path/"catalog.json"
    catalog.write_text(json.dumps({
      "sources":[{"path":SOURCE,"kind":"pdf","rights_note":"authorized synthetic testing"}]
    }))
    ledger=tmp_path/"ledger.json"
    ledger.write_text(json.dumps({"items":[{"path":SOURCE,"status":"complete","sha256":ORIGINAL}]}))
    databases=[]
    for name in ("source.sqlite3","native.sqlite3"):
        db=tmp_path/name
        with sqlite3.connect(db) as conn:conn.execute("CREATE TABLE stub(x INTEGER)")
        databases.append(db)
    input=audit/"completion.json"
    input.write_text(json.dumps(journal()))
    output=audit/"new-review.json"
    monkeypatch.setattr(batch_cli,"AUDIT_ROOT",audit)
    monkeypatch.setattr(batch_cli,"read_approved_revision",lambda _ledger,_path:ORIGINAL)
    monkeypatch.setattr(batch_cli,"reviewed_native_root",lambda **_kwargs:review())
    return {
        "audit":audit,"input":input,"output":output,"originals":originals,
        "derived":derived,"catalog":catalog,"ledger":ledger,
        "source_map":databases[0],"native_db":databases[1]
    }


def _run_private_batch(x):
    return batch_cli.audit_fresh_completions(
        journal_paths=[x["input"]],output=x["output"],
        original_root=x["originals"],derived_root=x["derived"],
        catalog=x["catalog"],completed_ledger=x["ledger"],
        source_map=x["source_map"],native_db=x["native_db"],
    )


def test_cli_current_private_batch_writes_only_compact_new_protected_receipt(private_batch):
    x=private_batch
    result=_run_private_batch(x)
    assert result["reviewed_current_originals"]==1
    assert result["numeric_and_condition_review_candidates"]==1
    assert result["review_priority_candidates"]==0
    assert result["no_automatic_factual_truth_verdict"]
    assert x["output"].stat().st_mode & 0o077 == 0
    saved=x["output"].read_text()
    assert "never leaves" not in saved
    assert "Private model-generated summary" not in saved
    assert '"factual_accuracy_not_automatically_determined": true' in saved
    assert '"no_publisher_excerpts_or_native_generated_claim_text_copied": true' in saved
    assert not list(x["audit"].glob("*.tmp"))


def test_cli_refuses_reusing_an_existing_private_report(private_batch):
    x=private_batch
    x["output"].write_text('{"keep":true}')
    initial=x["output"].read_bytes()
    with pytest.raises(ValueError,match="cannot replace"):
        _run_private_batch(x)
    assert x["output"].read_bytes()==initial


def test_cli_rejects_output_escape_without_creating_private_artifact(private_batch,tmp_path):
    x=private_batch
    x["output"]=tmp_path/"escape.json"
    with pytest.raises(ValueError,match="owner-private"):
        _run_private_batch(x)
    assert not x["output"].exists()


def test_cli_rejects_journal_symlink_without_changing_older_receipt(private_batch):
    x=private_batch
    alternate=x["audit"]/"symlink.json"
    alternate.symlink_to(x["input"])
    x["input"]=alternate
    with pytest.raises(ValueError,match="owner-private"):
        _run_private_batch(x)
    assert not x["output"].exists()


def test_cli_rejects_native_database_symlink_before_review(private_batch):
    x=private_batch
    link=x["audit"]/"native-link.sqlite3"
    link.symlink_to(x["native_db"])
    x["native_db"]=link
    with pytest.raises(ValueError,match="metadata file missing"):
        _run_private_batch(x)
    assert not x["output"].exists()


def test_cli_refuses_changed_acquisition_catalog_during_review(private_batch,monkeypatch):
    x=private_batch
    def change_catalog(**_kwargs):
        x["catalog"].write_text(json.dumps({
          "sources":[{"path":SOURCE,"kind":"pdf","rights_note":"changed after source check"}]
        }))
        return review()
    monkeypatch.setattr(batch_cli,"reviewed_native_root",change_catalog)
    with pytest.raises(ValueError,match="source acquisition metadata changed"):
        _run_private_batch(x)
    assert not x["output"].exists()


def test_cli_refuses_stale_replacement_native_root_and_writes_nothing(private_batch,monkeypatch):
    x=private_batch
    def stale(**_kwargs):
        data=review()
        data["original_sha256"]="1"*64
        return data
    monkeypatch.setattr(batch_cli,"reviewed_native_root",stale)
    with pytest.raises(ValueError,match="not proven current"):
        _run_private_batch(x)
    assert not x["output"].exists()


def test_cli_rejects_duplicate_completion_sources_before_native_read(private_batch):
    x=private_batch
    x["input"].write_text(json.dumps({
        **journal(),
        "checks":journal()["checks"]+journal()["checks"],
        "selected_completion_events":2,
        "selected_unique_source_paths":2,
        "new_complete_originals_physically_verified":2,
    }))
    with pytest.raises(ValueError,match="duplicate"):
        _run_private_batch(x)
    assert not x["output"].exists()


def _enable_valid_synthetic_quantity_source(private_batch,monkeypatch):
    """All-real-byte synthetic derived/source-map/native file setup for unit checks."""
    import hashlib
    x=private_batch
    orig=x["originals"]/SOURCE
    original_sha=hashlib.sha256(orig.read_bytes()).hexdigest()
    content=(
        "[[SOURCE UNIT: PDF page 1]]\n"
        "Router latency 9.05 ms/hop vs. 8.3 s/hop. "
        "Efficiency improved by 2.33× for the selected model.\n"
    )
    derivative=x["derived"]/(SOURCE+".txt")
    derivative.parent.mkdir(parents=True,exist_ok=True)
    derivative.write_text(content)
    derived_sha=hashlib.sha256(derivative.read_bytes()).hexdigest()
    prior=journal()
    prior["checks"][0]["publisher_original_sha256_reverified"]=original_sha
    prior["checks"][0]["derived_original_sha256_reverified"]=derived_sha
    x["input"].write_text(json.dumps(prior))
    x["ledger"].write_text(json.dumps({"items":[
        {"path":SOURCE,"status":"complete","sha256":original_sha}
    ]}))
    with sqlite3.connect(x["source_map"]) as db:
        db.execute("CREATE TABLE originals(source_path TEXT,source_sha256 TEXT,derived_sha256 TEXT,derived_path TEXT,status TEXT)")
        db.execute("INSERT INTO originals VALUES(?,?,?,?,?)",
                   (SOURCE,original_sha,derived_sha,SOURCE+".txt","complete"))
    with sqlite3.connect(x["native_db"]) as db:
        db.execute("CREATE TABLE filesystem_entries(id INTEGER,entry_type TEXT,relative_path_display TEXT)")
        db.execute("INSERT INTO filesystem_entries VALUES(1,'file',?)",(SOURCE,))
    root="The router reports 9.05 ms/hop versus 8.3 s/hop, and 2.33× quality."
    c=review()
    c["original_sha256"]=original_sha
    c["derived_sha256"]=derived_sha
    c["root_text_retrieval_hypothesis_not_authoritative"]=root
    c["current_native_root_summary_sha256"]=hashlib.sha256(root.encode()).hexdigest()
    monkeypatch.setattr(batch_cli,"read_approved_revision",lambda ledger,path:original_sha)
    monkeypatch.setattr(batch_cli,"reviewed_native_root",lambda **kwargs:deepcopy(c))
    # Real installed native FileDB does the entire native summary rehash;
    # this isolated stub native SQLite has only one original-ID row.
    monkeypatch.setattr(batch_cli,"audit_current_source_tree",
                        lambda **kwargs:deepcopy(c["verified_complete_native_source_tree"]))
    return x


def test_cli_unit_optin_current_source_native_and_publisher_shas_verified(private_batch,monkeypatch):
    x=_enable_valid_synthetic_quantity_source(private_batch,monkeypatch)
    result=batch_cli.audit_fresh_completions(
        journal_paths=[x["input"]],output=x["output"],
        original_root=x["originals"],derived_root=x["derived"],
        catalog=x["catalog"],completed_ledger=x["ledger"],
        source_map=x["source_map"],native_db=x["native_db"],
        include_explicit_units=True,
    )
    assert result["explicit_unit_root_quantity_candidates"]==3
    assert result["explicit_unit_quantities_needing_extra_source_review"]==0
    data=json.load(open(x["output"]))
    q=data["originals"][0]["optional_explicit_native_root_quantity_evidence"]
    assert q["current_source_revision_and_native_ID_checked_again_after_units"]
    assert q["only_current_native_root_explicit_quantities_scanned"]
    assert q["quantity_claim_candidates"]==3
    assert q["source_quantity_status_counts"]=={
        "exact_numeric_value_unit_and_rate_in_extracted_original":3,
    }
    assert "Router latency" not in x["output"].read_text()
    assert "Efficiency improved" not in x["output"].read_text()
    assert x["output"].stat().st_mode & 0o077 == 0


def test_cli_unit_optin_rejects_source_changed_during_quantity_review(private_batch,monkeypatch):
    x=_enable_valid_synthetic_quantity_source(private_batch,monkeypatch)
    real=batch_cli.scan_generated_explicit_quantities
    def change_source_after_scan(**kwargs):
        result=real(**kwargs)
        derivative=x["derived"]/(SOURCE+".txt")
        derivative.write_bytes(derivative.read_bytes()+b'\nforged source change')
        return result
    monkeypatch.setattr(batch_cli,"scan_generated_explicit_quantities",
                        change_source_after_scan)
    with pytest.raises(ValueError,match="full publisher source or derivative changed"):
        batch_cli.audit_fresh_completions(
            journal_paths=[x["input"]],output=x["output"],
            original_root=x["originals"],derived_root=x["derived"],
            catalog=x["catalog"],completed_ledger=x["ledger"],
            source_map=x["source_map"],native_db=x["native_db"],
            include_explicit_units=True,
        )
    assert not x["output"].exists()


def test_cli_unit_optin_rejects_native_id_changed_during_unit_scan(private_batch,monkeypatch):
    x=_enable_valid_synthetic_quantity_source(private_batch,monkeypatch)
    real=batch_cli.scan_generated_explicit_quantities
    def change_native_id(**kwargs):
        result=real(**kwargs)
        with sqlite3.connect(x["native_db"]) as db:
            db.execute("UPDATE filesystem_entries SET id=888 WHERE relative_path_display=?",(SOURCE,))
        return result
    monkeypatch.setattr(batch_cli,"scan_generated_explicit_quantities",change_native_id)
    with pytest.raises(ValueError,match="native source ID changed"):
        batch_cli.audit_fresh_completions(
            journal_paths=[x["input"]],output=x["output"],
            original_root=x["originals"],derived_root=x["derived"],
            catalog=x["catalog"],completed_ledger=x["ledger"],
            source_map=x["source_map"],native_db=x["native_db"],
            include_explicit_units=True,
        )
    assert not x["output"].exists()


def test_cli_unit_optin_wrong_bool_type_refuses_without_file(private_batch):
    x=private_batch
    with pytest.raises(ValueError,match="bounded"):
        batch_cli.audit_fresh_completions(
            journal_paths=[x["input"]],output=x["output"],
            original_root=x["originals"],derived_root=x["derived"],
            catalog=x["catalog"],completed_ledger=x["ledger"],
            source_map=x["source_map"],native_db=x["native_db"],
            include_explicit_units=1,
        )
    assert not x["output"].exists()


def test_cli_explicit_units_flags_source_parallel_GPU_hours_context_without_false_verdict(
    private_batch, monkeypatch,
):
    x=_enable_valid_synthetic_quantity_source(private_batch,monkeypatch)
    source=(
        "[[SOURCE UNIT: PDF page 2]]\n"
        "Training only required 20 hours on A100 GPUs.\n"
        "[[SOURCE UNIT: PDF page 14]]\n"
        "The fine-tuning run lasted 5 hours using four A100 GPUs, "
        "equivalent to 20 GPU-hours.\n"
    )
    derived=x["derived"]/(SOURCE+".txt")
    derived.write_text(source)
    new_sha=__import__("hashlib").sha256(derived.read_bytes()).hexdigest()
    with sqlite3.connect(x["source_map"]) as db:
        db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",
                   (new_sha,SOURCE))
    frozen=json.load(x["input"].open())
    assert frozen["checks"][0]["original_path"]==SOURCE
    frozen["checks"][0]["derived_original_sha256_reverified"]=new_sha
    x["input"].write_text(json.dumps(frozen))
    generated="The authors completed 20 hours of training on A100 GPUs."
    checked=review()
    checked["original_sha256"]=frozen["checks"][0]["publisher_original_sha256_reverified"]
    checked["derived_sha256"]=new_sha
    checked["root_text_retrieval_hypothesis_not_authoritative"]=generated
    checked["current_native_root_summary_sha256"]=__import__("hashlib").sha256(
        generated.encode()).hexdigest()
    monkeypatch.setattr(batch_cli,"reviewed_native_root",lambda **_kwargs:deepcopy(checked))
    result=batch_cli.audit_fresh_completions(
        journal_paths=[x["input"]],output=x["output"],
        original_root=x["originals"],derived_root=x["derived"],
        catalog=x["catalog"],completed_ledger=x["ledger"],
        source_map=x["source_map"],native_db=x["native_db"],
        include_explicit_units=True,
    )
    assert result["explicit_unit_root_quantity_candidates"]==1
    assert result["explicit_unit_quantities_needing_extra_source_review"]==1
    assert result["possible_GPU_hour_wall_clock_ambiguity_review_candidates"]==1
    content=json.load(x["output"].open())
    entry=content["originals"][0]["optional_explicit_native_root_quantity_evidence"]["quantity_locators"][0]
    assert entry["numeric_value"]=="20"
    assert entry["source_locator_status"]=="exact_numeric_value_unit_and_rate_in_extracted_original"
    assert entry["potential_GPU_hours_vs_elapsed_hours_review"]
    assert entry["same_numeric_value_parallel_GPU_hour_source_anchors"][0][
        "extracted_source_unit_not_publisher_physical_page"]=="PDF page 14"
    assert entry["source_GPU_hour_candidate_is_not_proof_of_wrong_generated_time"]
    assert "The fine-tuning run lasted" not in x["output"].read_text()
    assert "completed 20 hours" not in x["output"].read_text()
    assert x["output"].stat().st_mode & 0o077 == 0


def test_cli_default_does_not_add_optional_explicit_units(private_batch):
    result=_run_private_batch(private_batch)
    assert result["explicit_unit_root_quantity_candidates"]==0
    assert result["possible_GPU_hour_wall_clock_ambiguity_review_candidates"]==0
    data=json.load(open(private_batch["output"]))
    assert not data["explicit_native_root_duration_and_ratio_quantity_review_requested"]
    assert not any(
        "optional_explicit_native_root_quantity_evidence" in x for x in data["originals"]
    )



def test_cli_unit_review_detects_native_child_summary_changed_after_original_read(
    private_batch,monkeypatch,
):
    x=_enable_valid_synthetic_quantity_source(private_batch,monkeypatch)
    original=batch_cli.audit_current_source_tree
    def changed_root_after_unit_scan(**kwargs):
        result=original(**kwargs)
        result["current_native_summary_nodes_fully_verified"]=2
        return result
    monkeypatch.setattr(batch_cli,"audit_current_source_tree",changed_root_after_unit_scan)
    with pytest.raises(ValueError,match="native source summary graph changed after"):
        batch_cli.audit_fresh_completions(
            journal_paths=[x["input"]],output=x["output"],
            original_root=x["originals"],derived_root=x["derived"],
            catalog=x["catalog"],completed_ledger=x["ledger"],
            source_map=x["source_map"],native_db=x["native_db"],
            include_explicit_units=True,
        )
    assert not x["output"].exists()
