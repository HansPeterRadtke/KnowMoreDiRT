#!/usr/bin/env python3
"""Read two scoped questions against one approved local PDF, with exact page context."""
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
from file_system_catalog.verified_original_pdf_bundle import (
    MAX_CONTEXT_PAGES, search_original_pdf_bundle,
)
from file_system_catalog.pdf_visual_link import safe_private_result_path

KMD = Path("/data/var/knowmoredirt/knowledge-library")
LIBRARY = Path("/data/var/Knowledge Library")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-path", required=True)
    parser.add_argument("--query", action="append", required=True,
                        help="Exactly two distinct questions, e.g. claim and governing qualification")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--snippet-characters", type=int, default=1200)
    parser.add_argument("--neighbor-radius", type=int, choices=(0, 1), default=1)
    parser.add_argument("--page-budget", type=int, default=MAX_CONTEXT_PAGES,
                        help="Returned distinct physical page limit; never suppress a ranked center")
    parser.add_argument("--separate-probable-references", action="store_true")
    parser.add_argument("--include-reading-order", action="store_true",
                        help="Also retain independently checked alternate reading-order text for each returned page")
    parser.add_argument("--max-original-mib", type=int)
    parser.add_argument("--catalog", type=Path, default=Path("/data/infra/etc/knowledge-library-sources.json"))
    parser.add_argument("--acquired-ledger", type=Path, default=LIBRARY / "_management/status.json")
    parser.add_argument("--original-root", type=Path, default=LIBRARY)
    parser.add_argument("--derived-root", type=Path, default=KMD / "semantic/text")
    parser.add_argument("--source-map", type=Path, default=KMD / "semantic/source-map.sqlite3")
    parser.add_argument("--native-db", type=Path, default=KMD / "filesystem.sqlite3")
    parser.add_argument("--output", type=Path, required=True, help="New private JSON evidence file")
    a = parser.parse_args()
    output = safe_private_result_path(a.output, source_root=a.original_root,
        derived_root=a.derived_root, native_filedb=a.native_db, source_map_db=a.source_map)
    result = search_original_pdf_bundle(original_path=a.original_path,
        queries=a.query, original_root=a.original_root, derived_root=a.derived_root,
        catalog=a.catalog, acquired_ledger=a.acquired_ledger, source_map_db=a.source_map,
        native_db=a.native_db, top=a.top, snippet_characters=a.snippet_characters,
        neighbor_radius=a.neighbor_radius, page_budget=a.page_budget,
        separate_probable_references=a.separate_probable_references,
        max_original_mib=a.max_original_mib, include_reading_order=a.include_reading_order)
    result["verified_utc"] = datetime.now(timezone.utc).isoformat()
    raw = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print("VERIFIED_CENTER_PAGES", len(result["distinct_verified_center_pages_in_priority_order"]))
    print("RETURNED_DISTINCT_PHYSICAL_PAGES", len(result["returned_context_pages"]))
    print("ALL_RANKED_CENTER_PAGES_COMPLETE", result["all_ranked_center_pages_have_complete_context"])
    print("FULL_REQUESTED_CONTEXT_AVAILABLE", result["all_requested_context_pages_have_usable_text"])
    if a.include_reading_order:
        print("ALL_RETURNED_PAGES_HAVE_READING_ORDER", result["all_returned_pages_have_reading_order"])
    print("NO_FACTUAL_ANSWER_VERIFICATION", True)
    print("PRIVATE_RECEIPT", output, "SHA256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
