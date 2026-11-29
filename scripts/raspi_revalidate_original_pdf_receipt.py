#!/usr/bin/env python3
"""Re-check a previously saved original-PDF search receipt against current offline originals.

Only a new owner-private attestation file is written, without source text.
Do not treat attestation as an atomic cross-DB generation or factual answer.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"src"))
from file_system_catalog.frozen_original_pdf_receipt_check import revalidate_broad_pdf_receipt
from file_system_catalog.pdf_visual_link import safe_private_result_path

LIBRARY=Path("/data/var/Knowledge Library")
KMD=Path("/data/var/knowmoredirt/knowledge-library")
AUDIT=KMD/"search-audit"
MAX_INPUT=2*1024*1024


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt",type=Path,required=True,
                    help="Existing original-PDF source receipt: single, two/three-original comparison, or broad")
    ap.add_argument("--output",type=Path,required=True,
                    help="New exclusive private source-revalidation receipt; no source text")
    ap.add_argument("--catalog",type=Path,default=Path("/data/infra/etc/knowledge-library-sources.json"))
    ap.add_argument("--acquired-ledger",type=Path,default=LIBRARY/"_management/status.json")
    ap.add_argument("--original-root",type=Path,default=LIBRARY)
    ap.add_argument("--derived-root",type=Path,default=KMD/"semantic/text")
    ap.add_argument("--source-map",type=Path,default=KMD/"semantic/source-map.sqlite3")
    ap.add_argument("--native-db",type=Path,default=KMD/"filesystem.sqlite3")
    args=ap.parse_args()
    source=args.receipt
    if (not source.is_absolute() or not source.is_file() or source.is_symlink()
            or not 1 <= source.stat().st_size <= MAX_INPUT
            or not source.resolve().is_relative_to(AUDIT.resolve())):
        raise ValueError("source receipt must be an existing bounded private source-audit JSON")
    dest=safe_private_result_path(
        args.output,source_root=args.original_root,derived_root=args.derived_root,
        native_filedb=args.native_db,source_map_db=args.source_map,
    )
    if source.resolve()==dest.resolve():
        raise ValueError("prior evidence must never be overwritten")
    original=source.read_bytes()
    if not 1<=len(original)<=MAX_INPUT:
        raise ValueError("private receipt size changed during read")
    data=json.loads(original)
    checked=revalidate_broad_pdf_receipt(
        receipt=data,original_root=args.original_root,derived_root=args.derived_root,
        catalog=args.catalog,acquired_ledger=args.acquired_ledger,
        source_map_db=args.source_map,native_db=args.native_db,
    )
    checked["archived_receipt_full_sha256"]=hashlib.sha256(original).hexdigest()
    checked["validated_at_utc"]=datetime.now(timezone.utc).isoformat()
    if source.read_bytes()!=original:
        raise ValueError("private historical source receipt changed during attestation")
    payload=(json.dumps(checked,indent=2,ensure_ascii=False)+"\n").encode("utf8")
    fd=os.open(dest,os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_WRONLY|os.O_CLOEXEC,0o600)
    with os.fdopen(fd,"wb") as fp:
        fp.write(payload)
        fp.flush()
        os.fsync(fp.fileno())
    print("ARCHIVED_SELECTED_ORIGINALS_CURRENT_REVERIFIED",checked["current_attested_originals"])
    print("ARCHIVED_PHYSICAL_PDF_PAGE_PROOFS_REVERIFIED",checked["retained_verified_physical_pdf_page_occurrences"])
    print("CROSS_STORE_ATOMIC_GENERATION_CLAIMED",False)
    print("PRIVATE_REVALIDATION_RECEIPT",dest)
    print("REVALIDATION_RECEIPT_SHA256",hashlib.sha256(payload).hexdigest())


if __name__=="__main__":
    main()
