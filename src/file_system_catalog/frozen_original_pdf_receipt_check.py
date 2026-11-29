"""Read-only later revalidation of earlier original-PDF source-search receipts.

The original searchable corpus remains the source of truth. This never
regenerates a query answer, modifies KMD, installs a model, refreshes sources,
or silently 'upgrades' a previously unverified PDF page into a citation.

Current originals, rights metadata, current source-map + native FileDB IDs,
full extracted text and physical publisher PDF pages are checked again.
The two SQLite databases are independent: even repeated point-in-time checks
do NOT imply a shared immutable atomic cross-store generation.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
from pathlib import Path
import re
from typing import Callable

from .approved_original_catalog_discovery import _load_acquired, _read_only, verify_original_identity
from .large_original_source_lookup import MAX_DERIVATIVE_BYTES
from .publisher_pdf_page import verify_pdf_page_excerpts
from .source_review_audit import safe_file, sha_file
from .pdf_source_navigation import classify_pdf_source_excerpt

_RECEIPT_SCHEMA = "kmd.optin_broad_original_body_pdf_source_discovery.v1"
_SINGLE_SCHEMA = "kmd.readonly_full_extracted_approved_original_pdf_search.v1"
_MULTI_SCHEMA = "kmd.readonly_explicit_multi_original_PDF_source_comparison.v1"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_SOURCE_UNIT = re.compile(r"\A\[\[SOURCE UNIT: [^\]\r\n]{1,400}\]\](?:\r?\n|[ \t])")
_MAX_SOURCES = 3
_MAX_PAGES_PER_SOURCE = 6
_MAX_RECEIPT_BYTES = 2 * 1024 * 1024
_MAX_SOURCE_BYTES = 384 * 1024 * 1024
_MAX_TOTAL_SOURCE_BYTES = 640 * 1024 * 1024
_MAX_TOTAL_DERIVED_BYTES = 48 * 1024 * 1024


def _sha_string(value: str) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _assert_physical_attestation(old: dict, new: dict) -> bool:
    """Never treat old 'unverified' locations as verified citations."""
    if (not isinstance(old,dict) or not isinstance(new,dict)
            or old.get("status") not in ("verified", "unverified")
            or new.get("status") not in ("verified", "unverified")):
        raise ValueError("malformed stored or current publisher page proof")
    if old["status"] == "unverified":
        if new["status"] == "verified":
            # Preserve prior uncertainty; a *fresh* source query may locate
            # this page with a new proof but this older receipt did not.
            return False
        return False
    if new["status"] != "verified":
        raise ValueError("previously verified PDF page is no longer verifiable")
    expected = ("page","page_text_sha256","start_char","end_char","basis")
    for key in expected:
        if key not in old or key not in new or old[key] != new[key]:
            raise ValueError("current publisher page proof differs from archived physical citation")
    if (type(old["page"]) is not int or not 1 <= old["page"] <= 100000
            or not _sha_string(old["page_text_sha256"])
            or type(old["start_char"]) is not int
            or type(old["end_char"]) is not int
            or old["end_char"] <= old["start_char"]):
        raise ValueError("malformed archived verified publisher page coordinates")
    return True


def _source_passages(record: dict, derivative: str) -> list[dict]:
    primary = record.get("source_excerpt_candidates")
    nav = record.get("possible_toc_navigation_excerpts_separate_from_source_passages", [])
    bibliography = record.get(
        "possible_bibliography_navigation_excerpts_separate_from_source_passages", []
    )
    if (not isinstance(primary,list) or not isinstance(nav,list)
            or not isinstance(bibliography,list)
            or len(primary)>_MAX_PAGES_PER_SOURCE
            or len(nav)>_MAX_PAGES_PER_SOURCE
            or len(bibliography)>_MAX_PAGES_PER_SOURCE
            or len(primary)+len(nav)+len(bibliography)>_MAX_PAGES_PER_SOURCE):
        raise ValueError("unbounded archived PDF excerpts")
    if (record.get("returned_extracted_source_passage_candidates") != len(primary)
            or record.get("independently_physically_verified_publisher_PDF_pages")
                != sum(isinstance(p,dict)
                       and p.get("physical_PDF_page_validation",{}).get("status") == "verified"
                       for p in primary)):
        raise ValueError("archived original passage counts disagree with stored source data")
    if "probable_toc_navigation_page_occurrences_in_separate_group" in record:
        claimed_nav = record["probable_toc_navigation_page_occurrences_in_separate_group"]
        if (type(claimed_nav) is not int or claimed_nav != sum(
                isinstance(row,dict)
                and isinstance(row.get("physical_PDF_page_validation"),dict)
                and row["physical_PDF_page_validation"].get("status")=="verified"
                for row in nav)):
            raise ValueError("archived table-of-contents navigation page count inconsistent")
    if "probable_bibliography_navigation_page_occurrences_in_separate_group" in record:
        claimed_bibliography = record[
            "probable_bibliography_navigation_page_occurrences_in_separate_group"
        ]
        if (type(claimed_bibliography) is not int or claimed_bibliography != sum(
                isinstance(row,dict)
                and isinstance(row.get("physical_PDF_page_validation"),dict)
                and row["physical_PDF_page_validation"].get("status")=="verified"
                for row in bibliography)):
            raise ValueError("archived bibliography navigation page count inconsistent")
    if bibliography and record.get("separate_probable_references_requested") is not True:
        raise ValueError("unexpected separated reference excerpts without explicit source request")
    excerpt_intervals = set()
    for row in primary+nav+bibliography:
        if not isinstance(row,dict):
            raise ValueError("malformed archived publisher excerpt")
        excerpt = row.get("original_derived_excerpt")
        start, end = row.get("excerpt_start_char"), row.get("excerpt_end_char")
        sstart, send = row.get("source_start_char"), row.get("source_end_char")
        if (not isinstance(excerpt,str) or not 1<=len(excerpt)<=2000
                or any(type(x) is not int for x in (start,end,sstart,send))
                or not 0 <= sstart <= start < end <= send <= len(derivative)
                or derivative[start:end]!=excerpt
                or not _sha_string(row.get("original_derived_excerpt_sha256"))
                or hashlib.sha256(excerpt.encode()).hexdigest()
                    != row["original_derived_excerpt_sha256"]
                or not _sha_string(row.get("source_span_sha256"))
                or hashlib.sha256(derivative[sstart:send].encode()).hexdigest()
                    != row["source_span_sha256"]):
            raise ValueError("archived excerpt is not the current SHA-attested source interval")
        key = (start,end)
        if key in excerpt_intervals:
            raise ValueError("archived original source excerpt duplicated in navigation groups")
        excerpt_intervals.add(key)
        unit = derivative[sstart:send]
        if (not _SOURCE_UNIT.match(unit)
                or "[[SOURCE UNIT:" in unit[_SOURCE_UNIT.match(unit).end():]):
            raise ValueError("archived passage crosses original PDF source-unit marker")
        proof = row.get("physical_PDF_page_validation")
        if (not isinstance(proof,dict) or proof.get("status") not in ("verified","unverified")
                or type(row.get("independent_physical_PDF_page_verified")) is not bool
                or row["independent_physical_PDF_page_verified"]
                    != (proof["status"]=="verified")):
            raise ValueError("stored PDF physical proof flag does not match source excerpt")
        role = row.get("pdf_source_excerpt_role")
        if role is not None:
            if (not isinstance(role,dict)
                    or type(role.get("pdf_physical_page_location_verified")) is not bool
                    or role["pdf_physical_page_location_verified"] !=
                        (proof["status"]=="verified")):
                raise ValueError("archived PDF table-of-contents role or bibliography page proof invalid")
            current_role = classify_pdf_source_excerpt(excerpt,proof)["classification"]
            archived_role = role.get("classification")
            # Older pre-bibliography annotation receipts legitimately called
            # reference pages 'unclassified_original_text'. Exact PDF page
            # proof is still independently checked; permit only this narrow
            # conservative annotation upgrade for *primary* excerpts.
            legacy_upgrade = (
                row in primary and archived_role == "unclassified_original_text"
                and current_role == "probable_bibliography"
                # The first bibliography-role release supported numbered
                # references only; the later author/year branch is a
                # conservative annotation expansion. Allow old primary
                # receipts lacking the newer author-year metric, never
                # arbitrary role escalation or navigation forgery.
                and "visible_author_year_reference_leads" not in role
            )
            if archived_role!=current_role and not legacy_upgrade:
                raise ValueError("archived PDF table-of-contents role or bibliography role disagrees with source text")
        if row in nav and (
            role is None or role["classification"]!="probable_table_of_contents"
        ):
            raise ValueError("unverified navigation role may not masquerade as TOC")
        if row in bibliography and (
            role is None or role["classification"]!="probable_bibliography"
        ):
            raise ValueError("unverified navigation role may not masquerade as bibliography")
    return primary+nav+bibliography


def _normalize_source_receipt(receipt: dict) -> list[dict]:
    """Accept only the three established original-PDF reader receipt shapes."""
    if not isinstance(receipt,dict):
        raise ValueError("unsupported or malformed original PDF source receipt")
    schema=receipt.get("schema")
    if schema == _RECEIPT_SCHEMA:
        rows=receipt.get("independent_verified_current_originals")
        if (not isinstance(rows,list) or not 0<=len(rows)<=_MAX_SOURCES
                or receipt.get("verified_originals_count")!=len(rows)
                or receipt.get("separate_SQlite_databases_not_atomic_cross_store") is not True
                or receipt.get("cross_store_atomic_immutable_source_generation_pinned") is True):
            raise ValueError("unsupported, inconsistent or falsely atomic original PDF receipt")
        if "separate_probable_references_requested" in receipt:
            ref_flag=receipt["separate_probable_references_requested"]
            if (type(ref_flag) is not bool or
                    any(not isinstance(w,dict) or
                        not isinstance(w.get("publisher_and_native_source_result"),dict)
                        or w["publisher_and_native_source_result"].get(
                            "separate_probable_references_requested",False
                        ) is not ref_flag
                        for w in rows)):
                raise ValueError("archived broad PDF bibliography separation flags disagree")
            total=receipt.get("probable_bibliography_physical_pages_separately_retained")
            if (type(total) is not int or total != sum(
                    w["publisher_and_native_source_result"].get(
                        "probable_bibliography_navigation_page_occurrences_in_separate_group",0
                    ) for w in rows)):
                raise ValueError("archived broad PDF bibliography page totals disagree")
    elif schema == _SINGLE_SCHEMA:
        if (not isinstance(receipt.get("original_path"),str)
                or receipt.get("complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query") is not True
                or receipt.get("cross_store_atomic_immutable_source_generation_pinned") is True):
            raise ValueError("unsupported or incomplete single original PDF proof")
        rows=[{"lexical_rank":1,"publisher_and_native_source_result":receipt}]
    elif schema == _MULTI_SCHEMA:
        sources=receipt.get("independently_source_ranked_results_in_selected_order")
        selected=receipt.get("selected_original_paths_in_explicit_caller_order")
        if (not isinstance(sources,list) or not 2<=len(sources)<=_MAX_SOURCES
                or not isinstance(selected,list) or
                len(selected)!=len(sources) or receipt.get("selected_original_count")!=len(sources)
                or receipt.get("cross_store_atomic_immutable_source_generation_pinned") is True
                or receipt.get("each_selected_current_original_and_derived_full_SHA_and_native_ID_rechecked_after_all_results") is not True
                or any(not isinstance(x,dict) or x.get("schema")!=_SINGLE_SCHEMA
                       or x.get("original_path")!=path
                       for x,path in zip(sources,selected))):
            raise ValueError("unsupported or inconsistent multi-original PDF receipt")
        rows=[{"lexical_rank":index,"publisher_and_native_source_result":item}
              for index,item in enumerate(sources,1)]
    else:
        raise ValueError("unsupported original PDF receipt schema")
    return rows


def revalidate_broad_pdf_receipt(
    *, receipt: dict, original_root: Path, derived_root: Path,
    catalog: Path, acquired_ledger: Path, source_map_db: Path, native_db: Path,
    page_verifier: Callable | None = None
) -> dict:
    """Fail closed on a changed publisher/document/rights/native/page revision.

    Empty historical search results have zero sources to attest and do NOT
    establish that any present or future library lacks the searched topic.
    """
    rows=_normalize_source_receipt(receipt)
    for root in (original_root,derived_root):
        root=Path(root)
        if root.is_symlink() or not root.is_absolute() or not root.is_dir():
            raise ValueError("missing trusted original PDF or derivative root")
    catalog_before, ledger_before = sha_file(catalog),sha_file(acquired_ledger)
    approved,_ = _load_acquired(catalog,acquired_ledger,None)
    by_path = {item.path:item for item in approved}
    selected_paths = []
    for rank,wrapper in enumerate(rows,1):
        if (not isinstance(wrapper,dict)
                or type(wrapper.get("lexical_rank")) is not int
                or wrapper["lexical_rank"] != rank
                or not isinstance(wrapper.get("publisher_and_native_source_result"),dict)):
            raise ValueError("archived result has noncanonical or ambiguous source rank")
        selected_paths.append(wrapper["publisher_and_native_source_result"].get("original_path"))
    if len(set(selected_paths))!=len(selected_paths):
        raise ValueError("duplicate original source identity in archived receipt")
    selected=[]
    total_publisher=0
    total_derivative=0
    for wrapper in rows:
        old=wrapper["publisher_and_native_source_result"]
        path=old["original_path"]
        item=by_path.get(path)
        if (not item or item.catalog.get("kind")!="pdf"
                or not isinstance(item.catalog.get("rights_note"),str)
                or not item.catalog["rights_note"].strip()):
            raise ValueError("archived original is no longer an approved acquired PDF with rights")
        if (not _sha_string(old.get("original_sha256"))
                or not _sha_string(old.get("derived_sha256"))
                or old["original_sha256"]!=item.sha256
                or old.get("approved_catalog_title_navigation_only") != item.title
                or old.get("original_publisher_url_unvisited") != (
                    item.catalog.get("source_url") or item.catalog.get("url")
                )
                or old.get("original_publisher_rights_note") != item.catalog["rights_note"]
                or old.get("approved_original_full_bytes_rehashed") != item.size
                or type(old.get("native_filedb_original_id")) is not int
                or old.get("cross_store_atomic_immutable_source_generation_pinned") is True):
            raise ValueError("archived original receipt differs from current approved identity")
        if item.size >_MAX_SOURCE_BYTES:
            raise ValueError("archived publisher PDF exceeds streaming revalidation byte budget")
        total_publisher += item.size
        if total_publisher > _MAX_TOTAL_SOURCE_BYTES:
            raise ValueError("aggregate archived original PDFs exceed SHA budget")
        selected.append((item,old))
    # All source-map/native ID preflight and SHA checks happen before any
    # physical PDF extraction. The final pass checks again after extraction.
    with closing(_read_only(source_map_db)) as sm, closing(_read_only(native_db)) as native:
        first={}
        for item,old in selected:
            state=verify_original_identity(item,original_root=original_root,
                        derived_root=derived_root,source_map=sm,native=native)
            if (state["source_map_extraction_status"]!="complete"
                    or state["native_original_file_id"]!=old["native_filedb_original_id"]
                    or state["current_derivative_sha256"]!=old["derived_sha256"]):
                raise ValueError("archived source-map or native source revision is no longer current")
            recorded=sm.execute(
                "SELECT source_sha256,derived_sha256,derived_path,status,"
                "original_bytes,original_kind FROM originals WHERE source_path=?",(item.path,)
            ).fetchall()
            if (len(recorded)!=1 or recorded[0][0]!=item.sha256
                    or recorded[0][1]!=old["derived_sha256"]
                    or recorded[0][3]!="complete"
                    or recorded[0][4]!=item.size
                    or recorded[0][5]!="pdf"):
                raise ValueError("archived source-map original has lost its complete approved identity")
            first[item.path]=(state,recorded)
    to_verify=[]
    for item,old in selected:
        relative=first[item.path][1][0][2]
        derivative=safe_file(derived_root,relative)
        size=derivative.stat().st_size
        if size>MAX_DERIVATIVE_BYTES:
            raise ValueError("archived extracted original exceeds bounded RAM source verification")
        total_derivative+=size
        if total_derivative>_MAX_TOTAL_DERIVED_BYTES:
            raise ValueError("aggregate extracted-original text exceeds RAM budget")
        blob=derivative.read_bytes()
        if (len(blob)!=size or hashlib.sha256(blob).hexdigest()!=old["derived_sha256"]):
            raise ValueError("archived derivative body fails current complete original SHA check")
        text=blob.decode("utf8","strict")
        passages=_source_passages(old,text)
        to_verify.append((item,old,passages))
    verifier=page_verifier if page_verifier is not None else verify_pdf_page_excerpts
    outputs=[]
    for item,old,passages in to_verify:
        page_rows=[{
           "source_section":q["source_section_from_extracted_derivative_not_a_physical_page_claim"],
           "source_excerpt":q["original_derived_excerpt"]
        } for q in passages]
        new_proofs=verifier(safe_file(original_root,item.path),item.sha256,page_rows)
        if not isinstance(new_proofs,list) or len(new_proofs)!=len(passages):
            raise ValueError("current physical page reader produced malformed source proof")
        reverified=[]
        for row,new in zip(passages,new_proofs):
            oldproof=row["physical_PDF_page_validation"]
            same=_assert_physical_attestation(oldproof,new)
            reverified.append({
                "physical_page":oldproof.get("page") if same else None,
                "archived_physical_page_still_matches_original":same,
                "archived_page_proof_originally_verified":oldproof["status"]=="verified",
            })
        outputs.append({
            "original_path":item.path,
            "approved_original_sha256":item.sha256,
            "current_derived_sha256":old["derived_sha256"],
            "current_native_original_filedb_id":old["native_filedb_original_id"],
            "publisher_original_bytes_rehashed_twice":item.size,
            "original_source_excerpt_count_revalidated":len(reverified),
            "originally_and_currently_verified_PDF_pages":
                sum(x["archived_physical_page_still_matches_original"] for x in reverified),
            "old_unverified_page_locations_remain_unverified":sum(
                not x["archived_page_proof_originally_verified"] for x in reverified),
            "passage_physical_pages":reverified,
            "no_factual_answer_entailment_test":True,
        })
    with closing(_read_only(source_map_db)) as sm, closing(_read_only(native_db)) as native:
        for item,old in selected:
            again=verify_original_identity(item,original_root=original_root,
                        derived_root=derived_root,source_map=sm,native=native)
            rows_now=sm.execute(
                "SELECT source_sha256,derived_sha256,derived_path,status,"
                "original_bytes,original_kind FROM originals WHERE source_path=?",(item.path,)
            ).fetchall()
            if again!=first[item.path][0] or rows_now!=first[item.path][1]:
                raise ValueError("archived original/source-map/native revision changed during later attestation")
    if sha_file(catalog)!=catalog_before or sha_file(acquired_ledger)!=ledger_before:
        raise ValueError("approved acquisition rights/catalog changed during archived citation attestation")
    return {
        "schema":"kmd.private_original_pdf_archived_receipt_current_revision_attestation.v1",
        "archived_source_lookup_schema":receipt["schema"],
        "input_receipt_verified_originals":len(rows),
        "current_attested_originals":len(outputs),
        "current_originals":outputs,
        "retained_verified_physical_pdf_page_occurrences":sum(
            x["originally_and_currently_verified_PDF_pages"] for x in outputs),
        "all_original_document_SHA_derivative_SHA_source_map_native_ID_rechecked_after_pages":bool(outputs),
        "zero_selected_originals_cannot_attest_any_publisher_source":not bool(outputs),
        "no_source_with_changed_rights_title_or_revision_accepted":True,
        "not_a_factual_answer_or_claim_entailment_evaluation":True,
        "empty_original_receipt_does_not_prove_subject_absent":True,
        "no_shared_immutable_atomic_generation_pinned_across_databases":True,
        "only_approved_offline_originals_rehashed_no_new_download_model_or_index_mutation":True,
    }
