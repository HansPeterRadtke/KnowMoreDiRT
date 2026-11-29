#!/usr/bin/env python3
"""Opt-in parallel native original passages and acquired-title fallback.

Read-only, requires broker admission before launching the existing offline
E5 model. Keeps both rankings separate; an approved title is not a source
excerpt, experiment result, factual answer or physical PDF page citation.
Original full SHA, extracted source SHA, native FileDB ID, acquisition
rights and final selected source identity are verified after both queries.
No model download, OCR, source acquisition or persistent index writes.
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
sys.path.insert(0,'/data/infra/libexec')

from file_system_catalog.approved_original_catalog_discovery import search_original_catalog
from file_system_catalog.publisher_firstunit_discovery import validate_literal_source_directory_prefix
from file_system_catalog.pdf_visual_link import safe_private_result_path
from file_system_catalog.verified_dual_navigation import (
    combine_verified_navigation, final_rehash_selected_originals
)

SOURCE=Path('/data/var/Knowledge Library')
KMD=Path('/data/var/knowmoredirt/knowledge-library')
CATALOG=Path('/data/infra/etc/knowledge-library-sources.json')
LEDGER=SOURCE/'_management/status.json'
SOURCE_MAP=KMD/'semantic/source-map.sqlite3'
NATIVE=KMD/'filesystem.sqlite3'
DERIVED=KMD/'semantic/text'


def navigation_query(*, query: str, top: int, path_prefix: str | None,
                     max_original_mib: int) -> dict:
    if (not isinstance(query,str) or not 3<=len(query)<=600
            or type(top) is not int or not 1<=top<=10
            or type(max_original_mib) is not int or not 1<=max_original_mib<=256):
        raise ValueError('unbounded source navigation query')
    scope=validate_literal_source_directory_prefix(path_prefix)
    from knowledge_library_semantic_query import search as native_search
    # The original native source reader rechecks its publisher and derivative
    # SHA and unique native passage ID after its own query. It does NOT
    # guarantee physical PDF page labels or one atomic two-SQLite generation.
    native=native_search(query,top=top,mode='any',path_prefix=scope,
                         pdf_page_context=False)
    # Acquired catalog's RAM FTS remains independent of native vector ranking.
    # The approved metadata scan physically hashes all displayed originals
    # and current derivatives before and after selecting its ranked titles.
    catalog=search_original_catalog(
        query=query,top=top,path_prefix=scope,
        source_catalog=CATALOG,acquired_ledger=LEDGER,original_root=SOURCE,
        derived_root=DERIVED,source_map=SOURCE_MAP,native_db=NATIVE)
    both=combine_verified_navigation(
        native=native,catalog=catalog,query=query,top=top)
    verified=final_rehash_selected_originals(
        both,source_catalog=CATALOG,acquired_ledger=LEDGER,
        original_root=SOURCE,derived_root=DERIVED,
        source_map=SOURCE_MAP,native_db=NATIVE,max_original_mib=max_original_mib)
    verified['verified_utc']=datetime.now(timezone.utc).isoformat()
    verified['caller_explicit_original_directory_scope']=scope
    verified['maximum_streamed_publisher_original_mib_per_document']=max_original_mib
    verified['native_and_approved_metadata_kept_as_independent_ranks']=True
    return verified


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query',required=True)
    parser.add_argument('--top',type=int,default=5)
    parser.add_argument('--path-prefix',default=None,
                        help='Optional exact acquired-original research directory ending in slash')
    parser.add_argument('--max-original-mib',type=int,default=96,
                        help='Bound each final streamed publisher SHA; default 96 MiB, maximum 256')
    parser.add_argument('--output',type=Path,required=True,
                        help='New source-audit private JSON; never overwrites an existing file')
    args=parser.parse_args()
    out=safe_private_result_path(args.output,source_root=SOURCE,
                                  derived_root=DERIVED,native_filedb=NATIVE,
                                  source_map_db=SOURCE_MAP)
    result=navigation_query(query=args.query,top=args.top,
                            path_prefix=args.path_prefix,
                            max_original_mib=args.max_original_mib)
    if (result['all_displayed_originals_final_rehashed_after_both_channels'] is not True
            or result.get('all_selected_native_chunk_spans_rehashed_again_after_both_channels') is not True):
        raise ValueError('final original source revision and native passage bytes check failed')
    raw=(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    # No unverified partial output on a live lock, stale source, malformed
    # native passage, denied original license or unavailable PDF original.
    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_CLOEXEC|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    print('VERIFIED_ORIGINAL_NATIVE_SOURCE_DOCUMENTS',
          len(result['native_source_passage_channel']))
    print('ADDITIONAL_APPROVED_CATALOG_ONLY_DOCUMENTS',
          result['catalog_only_original_count'])
    print('ALL_DISPLAYED_PUBLISHER_ORIGINAL_AND_DERIVED_SHA_RECHECKED',True)
    print('CURRENT_NATIVE_PASSAGE_BYTE_SPANS_REHASHED_AFTER_BOTH_CHANNELS',
          result['selected_native_chunk_spans_revalidated_after_both_channels'])
    print('NAVIGATION_NOT_ANSWER_TRUTH_OR_PHYSICAL_PDF_PAGE_PROOF',True)
    print('PRIVATE_ORIGINAL_NAVIGATION_RESULT',out,
          'SHA256',hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main()
