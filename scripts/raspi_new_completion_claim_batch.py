#!/usr/bin/env python3
"""Read-only review of generated claims for fresh, SHA-verified KMD originals.

Consumes already reviewed incremental summary-completion receipts, then
rechecks each complete publisher source, current source map, native FileDB
summary/root tree, and numeric claim evidence. Produces one new owner-private
compact review receipt with source locators, not copyrighted excerpts or an
automatic factual-truth verdict. No model or workers started/stopped.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from file_system_catalog.completion_claim_batch import (
    SUMMARY_SCHEMA, MAX_ORIGINALS, MAX_NODES,
    freeze_incremental_completion_receipts, summarize_current_native_claim_review,
)
from file_system_catalog.source_review_audit import safe_file,sha_file
from file_system_catalog.source_quantity_evidence import scan_generated_explicit_quantities
from file_system_catalog.recent_source_tree_audit import (
    MAX_DERIVED_BYTES,MAX_SOURCE_BYTES,audit_current_source_tree,
)
from raspi_summary_claim_evidence import reviewed_native_root, read_approved_revision

AUDIT_ROOT = Path("/data/var/knowmoredirt/knowledge-library/search-audit")
CORPUS = Path("/data/var/Knowledge Library")
DERIVED = Path("/data/var/knowmoredirt/knowledge-library/semantic/text")
SOURCE_MAP = Path("/data/var/knowmoredirt/knowledge-library/semantic/source-map.sqlite3")
NATIVE = Path("/data/var/knowmoredirt/knowledge-library/filesystem.sqlite3")
CATALOG = Path("/data/infra/etc/knowledge-library-sources.json")
LEDGER = CORPUS / "_management/status.json"
MAX_INPUT_BYTES = 3 * 1024 * 1024
MAX_OUTPUT_BYTES = 3 * 1024 * 1024


def _private_file(path: Path, *, must_exist: bool) -> Path:
    root = AUDIT_ROOT
    if (not path.is_absolute() or path.suffix != ".json" or
            path.is_symlink() or not root.is_dir() or root.is_symlink() or
            not path.parent.is_dir() or path.parent.is_symlink() or
            not path.parent.resolve(strict=True).is_relative_to(root.resolve(strict=True))):
        raise ValueError("claim audit input/output must be an owner-private source-audit JSON")
    if must_exist:
        if not path.is_file() or not 1 <= path.stat().st_size <= MAX_INPUT_BYTES:
            raise ValueError("private frozen source receipt absent or oversized")
    elif path.exists() or path.is_symlink():
        raise ValueError("new claim audit cannot replace an earlier source receipt")
    return path


def _load_frozen(source: Path) -> tuple[dict,str]:
    path = _private_file(source,must_exist=True)
    raw = path.read_bytes()
    if not 1 <= len(raw) <= MAX_INPUT_BYTES:
        raise ValueError("unbounded frozen source receipt")
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def _load_current_approved(catalog: Path, ledger: Path) -> tuple[dict,str,str]:
    if any(x.is_symlink() or not x.is_file() or x.stat().st_size > 64*1024*1024
           for x in (catalog,ledger)):
        raise ValueError("current acquisition catalog or ledger unavailable")
    c= catalog.read_bytes()
    l= ledger.read_bytes()
    obj=json.loads(c)
    if not isinstance(obj,dict) or not isinstance(obj.get("sources"),list):
        raise ValueError("approved original source catalog malformed")
    approved={}
    for row in obj["sources"]:
        if (not isinstance(row,dict) or not isinstance(row.get("path"),str) or
                row["path"] in approved):
            raise ValueError("ambiguous or malformed approved original catalog path")
        approved[row["path"]]=row
    return approved,hashlib.sha256(c).hexdigest(),hashlib.sha256(l).hexdigest()


def _source_pinned_explicit_root_quantities(
    *, frozen, checked: dict, original_root: Path, derived_root: Path,
    source_map: Path, native_db: Path,
) -> dict:
    """Optional time/ratio check after complete native-tree attestation.

    This is a second independent current-source SHA and native-ID check,
    not a shared atomic revision lease across the two SQLite stores.
    Only a root-generated summary (not all native child text) is checked
    for explicit quantities. The upstream reviewer separately covers
    percentage claims on all native child/root summary nodes.
    """
    summary=checked.get("root_text_retrieval_hypothesis_not_authoritative")
    if (not isinstance(summary,str)
            or hashlib.sha256(summary.encode("utf8")).hexdigest()
                != checked.get("current_native_root_summary_sha256")):
        raise ValueError("current generated root summary differs from exact native reviewed SHA")
    query="SELECT source_sha256,derived_sha256,derived_path,status " + (
          "FROM originals WHERE source_path=?")
    native_query="SELECT id FROM filesystem_entries WHERE entry_type='file' AND relative_path_display=?"
    with closing(sqlite3.connect(
        source_map.resolve().as_uri()+"?mode=ro",uri=True,timeout=20
    )) as sm, closing(sqlite3.connect(
        native_db.resolve().as_uri()+"?mode=ro",uri=True,timeout=120
    )) as native:
        sm.execute("PRAGMA query_only=ON");native.execute("PRAGMA query_only=ON")
        rows=sm.execute(query,(frozen.original_path,)).fetchall()
        identities=native.execute(native_query,(frozen.original_path,)).fetchall()
        if (len(rows)!=1 or len(identities)!=1 or
                type(identities[0][0]) is not int or identities[0][0]<=0
                or rows[0][0]!=frozen.original_sha256
                or rows[0][1]!=frozen.derived_sha256
                or rows[0][3]!="complete"
                or rows[0][2]!=frozen.original_path+".txt"):
            raise ValueError("current original PDF/source-map/native identity moved before quantity inspection")
        revision=rows[0]
        native_id=identities[0][0]
    original=safe_file(original_root,frozen.original_path)
    derivative=safe_file(derived_root,revision[2])
    if derivative.stat().st_size>MAX_DERIVED_BYTES:
        raise ValueError("extracted original too large for bounded unit review")
    blob=derivative.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=frozen.derived_sha256:
        raise ValueError("source derivative revision changed before quantity evidence")
    evidence=scan_generated_explicit_quantities(
        summary=summary,derived_original=blob.decode("utf8","strict")
    )
    if (evidence["generated_summary_sha256"]!=checked["current_native_root_summary_sha256"]
            or evidence["derived_original_sha256"]!=frozen.derived_sha256):
        raise ValueError("quantity evidence does not match reviewed current root and source")
    # A fresh pair catches commits after the slower source-body check.
    # Revalidate the ENTIRE current source-linked native tree, including
    # child summary vectors and root representation, not merely the
    # original file ID. The previous per-document review ended before
    # this optional explicit-unit scan.
    with closing(sqlite3.connect(
        source_map.resolve().as_uri()+"?mode=ro",uri=True,timeout=20
    )) as sm, closing(sqlite3.connect(
        native_db.resolve().as_uri()+"?mode=ro",uri=True,timeout=120
    )) as native:
        sm.execute("PRAGMA query_only=ON");native.execute("PRAGMA query_only=ON")
        if sm.execute(query,(frozen.original_path,)).fetchall()!=[revision]:
            raise ValueError("source-map revision changed during explicit quantity review")
        if native.execute(native_query,(frozen.original_path,)).fetchall()!=[(native_id,)]:
            raise ValueError("native source ID changed during explicit quantity review")
        final_graph = audit_current_source_tree(
            original_path=frozen.original_path, source_map=sm,
            native_db=native, original_root=original_root,
            derivative_root=derived_root,
            completed_receipts={frozen.original_path:frozen.original_sha256},
            max_original_bytes=MAX_SOURCE_BYTES,
            max_derived_bytes=MAX_DERIVED_BYTES,
        )
        if final_graph!=checked["verified_complete_native_source_tree"]:
            raise ValueError("native source summary graph changed after optional quantity review")
    if (sha_file(original)!=frozen.original_sha256
            or sha_file(derivative)!=frozen.derived_sha256):
        raise ValueError("full publisher source or derivative changed after quantity review")
    return {
        **evidence,
        "actual_publisher_original_sha256_rehashed_after_quantity_review":frozen.original_sha256,
        "unique_current_native_original_id_rechecked":native_id,
        "current_source_revision_and_native_ID_checked_again_after_units":True,
        "only_current_native_root_explicit_quantities_scanned":True,
        "not_all_native_child_quantity_coverage":True,
    }


def audit_fresh_completions(
    *, journal_paths: list[Path], output: Path,
    original_root: Path=CORPUS, derived_root: Path=DERIVED,
    source_map: Path=SOURCE_MAP, native_db: Path=NATIVE,
    completed_ledger: Path=LEDGER, catalog: Path=CATALOG,
    max_native_nodes: int=MAX_NODES, max_originals: int=MAX_ORIGINALS,
    include_explicit_units: bool=False,
) -> dict:
    if (not isinstance(journal_paths,list) or not 1<=len(journal_paths)<=4
            or type(max_native_nodes) is not int or not 1<=max_native_nodes<=MAX_NODES
            or type(max_originals) is not int or not 1<=max_originals<=MAX_ORIGINALS
            or type(include_explicit_units) is not bool):
        raise ValueError("bounded explicit source journal cohort and node limit required")
    _private_file(output,must_exist=False)
    for path in (source_map,native_db,completed_ledger,catalog):
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            raise ValueError("current original source metadata file missing")
    for root in (original_root,derived_root):
        if not root.is_absolute() or root.is_symlink() or not root.is_dir():
            raise ValueError("current original/derivative root unavailable")
    inputs=[_load_frozen(path) for path in journal_paths]
    originals=freeze_incremental_completion_receipts(
        [x for x,_ in inputs],maximum=max_originals)
    approved,catalog_sha,ledger_sha=_load_current_approved(catalog,completed_ledger)
    for row in originals:
        item=approved.get(row.original_path)
        if (not isinstance(item,dict) or not isinstance(item.get("rights_note"),str)
                or not item["rights_note"].strip()):
            raise ValueError("original no longer has explicit current approved source rights")
        if item.get("kind") != "pdf":
            raise ValueError("batch review restricted to actual approved publisher PDF originals")
        safe_file(original_root,row.original_path)
    reports=[]
    started=time.monotonic()
    for index,row in enumerate(originals,1):
        completed=read_approved_revision(completed_ledger,row.original_path)
        if completed!=row.original_sha256:
            raise ValueError("approved source changed since validated completion receipt")
        # Open a fresh pair per original: do not hold shared live source
        # writer locks across unrelated publisher files or send any text
        # to a model. The original reviewer fully checks before/after.
        with closing(sqlite3.connect(
            source_map.resolve().as_uri()+"?mode=ro",uri=True,timeout=20
        )) as sm,closing(sqlite3.connect(
            native_db.resolve().as_uri()+"?mode=ro",uri=True,timeout=120
        )) as native:
            sm.execute("PRAGMA query_only=ON")
            native.execute("PRAGMA query_only=ON")
            checked=reviewed_native_root(
                original_path=row.original_path,source_map=sm,native_db=native,
                original_root=original_root,derived_root=derived_root,
                completed_receipts={row.original_path:completed},
                all_nodes=True,maximum_reviewed_nodes=max_native_nodes,
                context_chars=1200,
            )
        report=summarize_current_native_claim_review(row,checked)
        if include_explicit_units:
            report["optional_explicit_native_root_quantity_evidence"] = (
                _source_pinned_explicit_root_quantities(
                    frozen=row, checked=checked, original_root=original_root,
                    derived_root=derived_root, source_map=source_map,
                    native_db=native_db,
                )
            )
        reports.append(report)
        # No re-reading original text after a failed earlier review:
        # this fresh helper and its complete structural gates are the
        # only source of a successful claim candidate.
        print("COMPLETION_CLAIM_BATCH_SOURCE",index,
              "OF",len(originals),"NODES",row.native_node_count,
              "CANDIDATES",reports[-1]["new_source_claim_candidate_count"],
              flush=True)
    if (hashlib.sha256(catalog.read_bytes()).hexdigest()!=catalog_sha
            or hashlib.sha256(completed_ledger.read_bytes()).hexdigest()!=ledger_sha):
        raise ValueError("source acquisition metadata changed during multi-original QA")
    for (before,sha),source in zip(inputs,journal_paths):
        if hashlib.sha256(source.read_bytes()).hexdigest()!=sha:
            raise ValueError("source-completion journal changed during claim review")
    result={
        "schema":SUMMARY_SCHEMA,
        "checked_utc":datetime.now(timezone.utc).isoformat(),
        "source_completion_journal_receipt_revisions":[
            {"path":str(path),"sha256":sha} for (_,sha),path in zip(inputs,journal_paths)
        ],
        "reviewed_frozen_originals":len(reports),
        "approved_publisher_originals_catalog_sha256":catalog_sha,
        "approved_acquisition_ledger_sha256":ledger_sha,
        "current_native_source_graph_completed_before_and_after_all_numeric_checks":True,
        "one_original_at_a_time_reads_do_not_pin_cross_database_atomic_generation":True,
        "originals":reports,
        "explicit_native_root_duration_and_ratio_quantity_review_requested":include_explicit_units,
        "explicit_native_root_duration_and_ratio_quantity_candidates":sum(
            x.get("optional_explicit_native_root_quantity_evidence",{}).get(
                "quantity_claim_candidates",0) for x in reports
        ),
        "explicit_native_root_quantity_missing_or_rate_changed_candidates":sum(
            x.get("optional_explicit_native_root_quantity_evidence",{}).get(
                "quantity_candidates_needing_unit_or_parallel_time_context_review",0
            ) for x in reports
        ),
        "possible_GPU_hour_vs_elapsed_time_review_candidates":sum(
            x.get("optional_explicit_native_root_quantity_evidence",{}).get(
                "possible_parallel_GPU_hour_context_review_candidates",0
            ) for x in reports
        ),
        "total_quantitative_and_qualifier_review_candidates":sum(
            x["new_source_claim_candidate_count"] for x in reports
        ),
        "total_unattributed_or_unlocated_review_candidates":sum(
            x["unattributed_or_unlocated_numeric_review_candidates"] for x in reports
        ),
        "total_direct_numeric_qualification_review_candidates":sum(
            x["direct_numeric_qualification_review_candidates"] for x in reports
        ),
        "original_publisher_visual_page_geometry_not_automatically_verified":True,
        "no_number_match_proves_model_or_metric_attribution":True,
        "no_absent_number_is_automatically_an_incorrect_fact":True,
        "no_original_source_excerpt_or_generated_summary_text_copied_into_output":True,
        "no_model_call_or_new_acquisition_or_live_native_index_mutation":True,
        "elapsed_seconds":round(time.monotonic()-started,3),
    }
    blob=(json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode("utf8")
    if len(blob)>MAX_OUTPUT_BYTES:
        raise ValueError("private claim review output exceeds bounded source-safe limit")
    # Last gate: never replace a historical receipt, even after long review.
    _private_file(output,must_exist=False)
    fd=os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as out:
        out.write(blob);out.flush();os.fsync(out.fileno())
    return {
        "reviewed_current_originals":len(reports),
        "current_original_native_summary_nodes":sum(x["native_node_count_source_sha_graph_reverified"] for x in reports),
        "numeric_and_condition_review_candidates":result["total_quantitative_and_qualifier_review_candidates"],
        "review_priority_candidates":result["total_unattributed_or_unlocated_review_candidates"],
        "direct_numeric_qualification_review_candidates":
            result["total_direct_numeric_qualification_review_candidates"],
        "explicit_unit_root_quantity_candidates":result["explicit_native_root_duration_and_ratio_quantity_candidates"],
        "explicit_unit_quantities_needing_extra_source_review":
            result["explicit_native_root_quantity_missing_or_rate_changed_candidates"],
        "possible_GPU_hour_wall_clock_ambiguity_review_candidates":
            result["possible_GPU_hour_vs_elapsed_time_review_candidates"],
        "original_source_pdf_and_native_revision_checked":True,
        "no_automatic_factual_truth_verdict":True,
        "file":str(output),"sha256":hashlib.sha256(blob).hexdigest(),
    }


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal",type=Path,action="append",required=True,
                        help="One to four current private incremental source-completion receipt files.")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--maximum-reviewed-nodes",type=int,default=MAX_NODES)
    parser.add_argument("--maximum-originals",type=int,default=MAX_ORIGINALS)
    parser.add_argument("--include-explicit-units",action="store_true",
                        help="Opt in to root-summary duration/multiplier literal source checks. No truth verdict or child-node unit audit.")
    parser.add_argument("--original-root",type=Path,default=CORPUS)
    parser.add_argument("--derived-root",type=Path,default=DERIVED)
    parser.add_argument("--source-map",type=Path,default=SOURCE_MAP)
    parser.add_argument("--native-db",type=Path,default=NATIVE)
    parser.add_argument("--completed-ledger",type=Path,default=LEDGER)
    parser.add_argument("--catalog",type=Path,default=CATALOG)
    args=parser.parse_args()
    data=audit_fresh_completions(
        journal_paths=args.journal,output=args.output,
        original_root=args.original_root,derived_root=args.derived_root,
        source_map=args.source_map,native_db=args.native_db,
        completed_ledger=args.completed_ledger,catalog=args.catalog,
        max_native_nodes=args.maximum_reviewed_nodes,max_originals=args.maximum_originals,
        include_explicit_units=args.include_explicit_units,
    )
    print(json.dumps(data,ensure_ascii=False))


if __name__=="__main__":
    main()
