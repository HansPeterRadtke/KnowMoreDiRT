#!/usr/bin/env python3
"""Compare selected previously acquired PDFs, preserving independent source proof.

Use --original-path twice or three times. Each selected original must have
approved rights, complete current extracted source and a unique native FileDB
identity. Source-body ranks remain separate; physically checked publisher PDF
pages, unverified pages, original/derivative SHA and current native ID are
carried for each source. One source's failure rejects the entire comparison.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from file_system_catalog.selected_original_source_comparison import compare_selected_original_sources
from file_system_catalog.pdf_visual_link import safe_private_result_path

KNOWMOREDIRT=Path('/data/var/knowmoredirt/knowledge-library')
ORIGINALS=Path('/data/var/Knowledge Library')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--original-path',required=True,action='append',
                     help='Repeat two or three times for exact approved publisher PDF paths')
    cli.add_argument('--query',required=True)
    cli.add_argument('--top-per-original',type=int,default=2,help='One through three excerpts per source')
    cli.add_argument('--snippet-characters',type=int,default=900)
    cli.add_argument('--max-original-mib',type=int,
                     help='Opt in to 1-384 MiB streamed SHA per original; otherwise 64 MiB default')
    cli.add_argument('--original-root',type=Path,default=ORIGINALS)
    cli.add_argument('--derived-root',type=Path,default=KNOWMOREDIRT/'semantic/text')
    cli.add_argument('--catalog',type=Path,default=Path('/data/infra/etc/knowledge-library-sources.json'))
    cli.add_argument('--acquired-ledger',type=Path,default=ORIGINALS/'_management/status.json')
    cli.add_argument('--source-map',type=Path,default=KNOWMOREDIRT/'semantic/source-map.sqlite3')
    cli.add_argument('--native-db',type=Path,default=KNOWMOREDIRT/'filesystem.sqlite3')
    cli.add_argument('--output',type=Path,help='Fresh private source-audit JSON; otherwise stdout')
    args=cli.parse_args()
    destination=None
    if args.output is not None:
        destination=safe_private_result_path(
            args.output,source_root=args.original_root,derived_root=args.derived_root,
            native_filedb=args.native_db,source_map_db=args.source_map)
    report=compare_selected_original_sources(
        original_paths=args.original_path,query=args.query,
        top_per_original=args.top_per_original,
        snippet_characters=args.snippet_characters,max_original_mib=args.max_original_mib,
        original_root=args.original_root,derived_root=args.derived_root,
        catalog=args.catalog,acquired_ledger=args.acquired_ledger,
        source_map_db=args.source_map,native_db=args.native_db)
    report['verified_utc']=datetime.now(timezone.utc).isoformat()
    raw=(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode()
    if destination is None:
        sys.stdout.buffer.write(raw)
    else:
        fd=os.open(destination,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        with os.fdopen(fd,'wb') as output:
            output.write(raw);output.flush();os.fsync(output.fileno())
        print('EXPLICIT_APPROVED_PDF_ORIGINALS_COMPARED',report['selected_original_count'])
        print('INDEPENDENTLY_ORIGINAL_PDF_PAGES_VERIFIED',report['physically_verified_original_PDF_page_occurrences'])
        print('NOT_A_MERGED_CONFIDENCE_OR_FACTUAL_ANSWER',True)
        print('PRIVATE_RESULT',destination,'SHA256',hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main()
