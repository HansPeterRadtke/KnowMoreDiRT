#!/usr/bin/env python3
"""One-shot original-source search for one approved large PDF, even pre-summary.

Read-only, resource-bounded FTS of ALL extracted PDF source units. The original
publisher PDF and complete derivative SHA, current source-map and unique native
KnowMoreDiRT FileDB ID must agree before and after searching. Physical PDF
pages are checked separately; a source excerpt never proves an answer.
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
from file_system_catalog.large_original_source_lookup import search_large_original_source
from file_system_catalog.pdf_source_navigation import role_annotated_publisher_result
from file_system_catalog.pdf_visual_link import safe_private_result_path

KMD=Path('/data/var/knowmoredirt/knowledge-library')
LIBRARY=Path('/data/var/Knowledge Library')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-path',required=True,help='One exact approved relative publisher PDF')
    parser.add_argument('--query',required=True)
    parser.add_argument('--top',type=int,default=3,help='1-5 original-excerpt candidates')
    parser.add_argument('--max-original-mib',type=int,
        help='Explicitly permit up to this many MiB of STREAMED original PDF SHA checks (1-384); omitted keeps existing 64-MiB default. Extracted-text RAM and page-verifier limits never change.')
    parser.add_argument('--snippet-characters',type=int,default=900)
    parser.add_argument('--separate-probable-references',action='store_true',
        help='Opt in to probable bibliography navigation, retaining verified reference pages while filling requested primary source passages. At most three primary snippets; an extra verified candidate is examined.')
    parser.add_argument('--separate-probable-toc',action='store_true',
        help='Opt in to separate likely PDF contents pages, independently of bibliography grouping. Default search ranking unchanged.')
    parser.add_argument('--catalog',type=Path,default=Path('/data/infra/etc/knowledge-library-sources.json'))
    parser.add_argument('--acquired-ledger',type=Path,default=LIBRARY/'_management/status.json')
    parser.add_argument('--original-root',type=Path,default=LIBRARY)
    parser.add_argument('--derived-root',type=Path,default=KMD/'semantic/text')
    parser.add_argument('--source-map',type=Path,default=KMD/'semantic/source-map.sqlite3')
    parser.add_argument('--native-db',type=Path,default=KMD/'filesystem.sqlite3')
    parser.add_argument('--output',type=Path,help='New private search-audit JSON; optional stdout otherwise')
    args=parser.parse_args()
    separate_navigation=args.separate_probable_references or args.separate_probable_toc
    # The already-existing role annotator accepts one to three requested
    # primary results and bounded original excerpts <=2100 characters. Refuse
    # impossible role-budget combinations BEFORE reading source files or
    # starting PDF verification. Default CLI limits remain unchanged.
    if separate_navigation and (
        not 1 <= args.top <= 3 or
        not 160 <= args.snippet_characters <= 2000
    ):
        raise ValueError('separate PDF navigation requires 1-3 primary excerpts and <=2000 excerpt characters')
    candidate_top=min(5,args.top+int(args.separate_probable_references)+int(args.separate_probable_toc)) if separate_navigation else args.top
    destination=None
    if args.output is not None:
        destination=safe_private_result_path(
            args.output,source_root=args.original_root,derived_root=args.derived_root,
            native_filedb=args.native_db,source_map_db=args.source_map)
    result=search_large_original_source(
        original_path=args.original_path,query=args.query,top=candidate_top,
        snippet_characters=args.snippet_characters,catalog=args.catalog,
        acquired_ledger=args.acquired_ledger,original_root=args.original_root,
        derived_root=args.derived_root,source_map_db=args.source_map,
        native_db=args.native_db,max_original_mib=args.max_original_mib)
    if separate_navigation:
        result=role_annotated_publisher_result(
            result,separate_probable_toc=args.separate_probable_toc,
            separate_probable_references=args.separate_probable_references,
            requested_passages=args.top)
        # At most five already verified excerpts, never a different original.
        # No global ranker or publisher page/answer truth upgrade.
        result['optin_original_pdf_navigation_secondary_budget_used']=candidate_top
        result['optin_original_pdf_navigation_requested_primary_passages']=args.top
    result['verified_utc']=datetime.now(timezone.utc).isoformat()
    raw=(json.dumps(result,indent=2,ensure_ascii=False)+'\n').encode('utf8')
    if destination is None:
        sys.stdout.buffer.write(raw)
    else:
        fd=os.open(destination,os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_WRONLY|os.O_CLOEXEC,0o600)
        with os.fdopen(fd,'wb') as file:
            file.write(raw);file.flush();os.fsync(file.fileno())
        print('APPROVED_SOURCE_EXCERPTS',result['returned_extracted_source_passage_candidates'])
        print('INDEPENDENTLY_VERIFIED_PHYSICAL_PDF_PAGES',result['independently_physically_verified_publisher_PDF_pages'])
        print('SOURCE_QUOTE_NOT_ANSWER_VERIFICATION',True)
        print('PRIVATE_REPORT',destination,'SHA256',hashlib.sha256(raw).hexdigest())

if __name__=='__main__':main()
