#!/usr/bin/env python3
"""Opt-in original-PDF body lookup across existing approved offline sources.

Lexically identify candidate PDFs from complete source derivatives, then use
the established SHA-checked KMD original reader to produce physically checked
publisher PDF page locations. Does not change global native search ranking.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from file_system_catalog.broad_original_pdf_source_lookup import discover_broad_original_pdf_sources
from file_system_catalog.pdf_visual_link import safe_private_result_path

KMD = Path("/data/var/knowmoredirt/knowledge-library")
LIBRARY = Path("/data/var/Knowledge Library")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query", required=True, help="Narrow natural-language text phrase or keywords")
    p.add_argument("--folder", help="Optional literal source folder prefix, e.g. ai-agents/")
    p.add_argument("--require-all-terms", action="store_true",
                   help="Opt in to requiring all query terms in one bounded original-source text window")
    p.add_argument("--anchor-term",
                   help="One exact query word (four+ characters) required by strict mode; narrows candidate scanning only")
    p.add_argument("--top-originals", type=int, default=3)
    p.add_argument("--top-passages", type=int, default=2)
    p.add_argument("--separate-probable-toc", action="store_true",
                   help="Keep likely chapter contents excerpts in a separate labeled navigation group. Original text role only.")
    p.add_argument("--separate-probable-references", action="store_true",
                   help="Keep likely numbered bibliography excerpts in a separate navigation group, preserving publisher PDF page evidence.")
    p.add_argument("--max-original-mib", type=int, default=64,
                   help="Publisher original PDF streamed SHA cap per selected file (64 default, up to 384)")
    p.add_argument("--catalog", type=Path, default=Path("/data/infra/etc/knowledge-library-sources.json"))
    p.add_argument("--acquired-ledger", type=Path, default=LIBRARY / "_management/status.json")
    p.add_argument("--original-root", type=Path, default=LIBRARY)
    p.add_argument("--derived-root", type=Path, default=KMD / "semantic/text")
    p.add_argument("--source-map", type=Path, default=KMD / "semantic/source-map.sqlite3")
    p.add_argument("--native-db", type=Path, default=KMD / "filesystem.sqlite3")
    p.add_argument("--output", type=Path, required=True,
                   help="New private JSON evidence path within existing search-audit tree")
    args = p.parse_args()
    destination = safe_private_result_path(
        args.output, source_root=args.original_root,
        derived_root=args.derived_root, native_filedb=args.native_db,
        source_map_db=args.source_map,
    )
    result = discover_broad_original_pdf_sources(
        query=args.query, original_root=args.original_root,
        derived_root=args.derived_root, catalog=args.catalog,
        acquired_ledger=args.acquired_ledger,
        source_map_db=args.source_map, native_db=args.native_db,
        literal_directory=args.folder, top_originals=args.top_originals,
        top_passages=args.top_passages, max_original_mib=args.max_original_mib,
        separate_probable_toc=args.separate_probable_toc,
        separate_probable_references=args.separate_probable_references,
        require_all_terms=args.require_all_terms, anchor_term=args.anchor_term,
    )
    result["checked_utc"] = datetime.now(timezone.utc).isoformat()
    payload = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf8")
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY | os.O_CLOEXEC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    print("APPROVED_PDF_SOURCE_CANDIDATES", result["matching_source_body_candidates_before_publisher_verification"])
    print("ORIGINALS_INDEPENDENTLY_VERIFIED", result["verified_originals_count"])
    print("PHYSICAL_PDF_PAGES_INDEPENDENTLY_VERIFIED", result["physically_verified_pdf_page_occurrences"])
    print("PROBABLE_TOC_PAGES_IN_SEPARATE_NAVIGATION_GROUP", result["probable_toc_physical_page_occurrences_separately_retained"])
    print("PROBABLE_BIBLIOGRAPHY_PAGES_IN_SEPARATE_NAVIGATION_GROUP", result["probable_bibliography_physical_pages_separately_retained"])
    print("UNVERIFIED_FULL_LIBRARY_RECALL_OR_FACTUAL_ANSWER_CLAIMED", False)
    print("UNCHANGED_NATIVE_INDEX_AND_SOURCE_DOCUMENTS", True)
    print("PRIVATE_EVIDENCE", destination)
    print("PRIVATE_RECEIPT_SHA256", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
