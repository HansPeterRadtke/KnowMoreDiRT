#!/usr/bin/env python3
"""Optional offline, metadata-only discovery of ALREADY ACQUIRED originals.

Find approved originals even where their publisher PDF is image-only and
does not have reliable extracted source text. This never runs OCR or returns
a quote, factual answer, physical PDF page citation, or an embedding model.
Returned originals undergo full SHA, acquisition ledger, source-map identity
and native FileDB source-identity checks before any document navigation claim.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'src'))

from file_system_catalog.approved_original_catalog_discovery import search_original_catalog
from file_system_catalog.pdf_visual_link import safe_private_result_path

KMD=Path('/data/var/knowmoredirt/knowledge-library')
SOURCE=Path('/data/var/Knowledge Library')
CATALOG=Path('/data/infra/etc/knowledge-library-sources.json')


def main() -> None:
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--query',required=True)
    cli.add_argument('--top',type=int,default=5)
    cli.add_argument('--path-prefix',help='Optional exact source directory ending in slash')
    cli.add_argument('--catalog',type=Path,default=CATALOG)
    cli.add_argument('--acquired-ledger',type=Path,default=SOURCE/'_management/status.json')
    cli.add_argument('--original-root',type=Path,default=SOURCE)
    cli.add_argument('--derived-root',type=Path,default=KMD/'semantic/text')
    cli.add_argument('--source-map',type=Path,default=KMD/'semantic/source-map.sqlite3')
    cli.add_argument('--native-db',type=Path,default=KMD/'filesystem.sqlite3')
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    out=None
    if args.output is not None:
        out=safe_private_result_path(args.output,source_root=args.original_root,
                                     derived_root=args.derived_root,
                                     native_filedb=args.native_db,
                                     source_map_db=args.source_map)
    result=search_original_catalog(
        query=args.query,top=args.top,source_catalog=args.catalog,
        acquired_ledger=args.acquired_ledger,original_root=args.original_root,
        derived_root=args.derived_root,source_map=args.source_map,
        native_db=args.native_db,path_prefix=args.path_prefix)
    result['verified_utc']=datetime.now(timezone.utc).isoformat()
    raw=(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode()
    if out is None:
        sys.stdout.buffer.write(raw)
    else:
        fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_CLOEXEC,0o600)
        with os.fdopen(fd,'wb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        print('VERIFIED_APPROVED_ORIGINAL_DOCUMENTS',len(result['source_originals']))
        print('WITHOUT_TRUSTED_EXTRACTED_SOURCE_TEXT',
              sum(z['source_map_extraction_status']=='error'
                  for z in result['source_originals']))
        print('ORIGINALS_NOT_FACTUAL_CITATIONS',True)
        print('PRIVATE_RESULT',out,'SHA256',hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main()
