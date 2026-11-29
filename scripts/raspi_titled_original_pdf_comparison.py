#!/usr/bin/env python3
"""Read-only approved title/folder discovery followed by publisher PDF passage comparison.

Give one exact approved library directory, two or three trusted original
document titles/filename match candidates, and a separate source-body query.
No automatic broad semantic library search, unapproved acquisition, model
generation, merged source confidence or claim of factual answer truth.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))
from file_system_catalog.titled_original_source_comparison import discover_and_compare_approved_originals
from file_system_catalog.pdf_visual_link import safe_private_result_path

KMD=Path('/data/var/knowmoredirt/knowledge-library')
LIBRARY=Path('/data/var/Knowledge Library')


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-directory',required=True,
                    help='Exact existing approved ORIGINAL folder ending in "/", never a wildcard')
    ap.add_argument('--title-query',required=True,help='Catalog title/filename hint only, NOT publisher evidence')
    ap.add_argument('--source-query',required=True,help='Independent extracted-original source terms to verify')
    ap.add_argument('--documents',type=int,choices=(2,3),default=2)
    ap.add_argument('--top-per-original',type=int,default=2,help='One through three source excerpts per original')
    ap.add_argument('--snippet-characters',type=int,default=900)
    ap.add_argument('--max-original-mib',type=int,
                    help='Explicitly approve SHA streaming originals up to 384 MiB; default 64 MiB')
    ap.add_argument('--original-root',type=Path,default=LIBRARY)
    ap.add_argument('--derived-root',type=Path,default=KMD/'semantic/text')
    ap.add_argument('--catalog',type=Path,default=Path('/data/infra/etc/knowledge-library-sources.json'))
    ap.add_argument('--acquired-ledger',type=Path,default=LIBRARY/'_management/status.json')
    ap.add_argument('--source-map',type=Path,default=KMD/'semantic/source-map.sqlite3')
    ap.add_argument('--native-db',type=Path,default=KMD/'filesystem.sqlite3')
    ap.add_argument('--output',type=Path,help='Fresh private JSON result; stdout if omitted')
    args=ap.parse_args()
    destination=None
    if args.output is not None:
        destination=safe_private_result_path(
            args.output,source_root=args.original_root,derived_root=args.derived_root,
            native_filedb=args.native_db,source_map_db=args.source_map)
    result=discover_and_compare_approved_originals(
        catalog_query=args.title_query,source_query=args.source_query,
        source_directory=args.source_directory,documents=args.documents,
        original_root=args.original_root,derived_root=args.derived_root,
        catalog=args.catalog,acquired_ledger=args.acquired_ledger,
        source_map_db=args.source_map,native_db=args.native_db,
        top_per_original=args.top_per_original,
        snippet_characters=args.snippet_characters,
        max_original_mib=args.max_original_mib)
    result['verified_utc']=datetime.now(timezone.utc).isoformat()
    raw=(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    if destination is None:
        sys.stdout.buffer.write(raw)
    else:
        fd=os.open(destination,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        print('APPROVED_TITLE_SELECTED_ORIGINAL_PDFS',result['originals_selected_by_approved_title_metadata_only'])
        print('SOURCE_EXCERPTS_INDEPENDENTLY_ON_PHYSICAL_PDF_PAGES',
              result['independently_verified_physical_PDF_page_occurrences'])
        print('TITLE_METADATA_NOT_AUTHORITATIVE_SOURCE_EVIDENCE',True)
        print('PRIVATE_SEARCH_RESULT',destination,'SHA256',hashlib.sha256(raw).hexdigest())


if __name__=='__main__':main()
