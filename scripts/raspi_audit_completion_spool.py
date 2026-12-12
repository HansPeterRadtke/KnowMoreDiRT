#!/usr/bin/env python3
"""Audit the next bounded events in an explicitly pinned completion spool.

This replaces per-turn copies of the archive-audit loop. The existing
incremental auditor remains the sole source-graph and cursor writer.
No live capture, publisher acquisition, inference or native index write.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from file_system_catalog.completion_journal_archive import CHAIN_SCHEMA, inspect_archive
from file_system_catalog.incremental_source_completion import MAX_EVENTS_PER_BATCH
from file_system_catalog.recent_source_tree_audit import MAX_EXTENDED_SOURCE_BYTES
from raspi_incremental_summary_integrity import (
    REPORT_SCHEMA, ensure_private_new_file, exclusive_private_cursor_auditor,
    run_incremental_batch, validated_cursor,
)

MAX_PAGES = 256
MAX_PIN_BYTES = 1024 * 1024


def read_pins(path):
    if (path.is_symlink() or not path.is_file()
            or not 1 <= path.stat().st_size <= MAX_PIN_BYTES
            or path.stat().st_uid != os.getuid()
            or stat.S_IMODE(path.stat().st_mode) != 0o600):
        raise ValueError('require a bounded private pinned archive manifest')
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_PAGES + 1:
        raise ValueError('expected seed and bounded ordered archive pins')
    if any(not isinstance(row, dict) or set(row) != {'path', 'sha256'}
           or not isinstance(row['path'], str) for row in rows):
        raise ValueError('each archive requires exact path and SHA256 pin')
    return [(Path(row['path']), row['sha256']) for row in rows]


def verify_chain(cursor_file, pins):
    if not 1 <= len(pins) <= MAX_PAGES + 1:
        raise ValueError('bounded spool archive chain required')
    if len({p for p, _ in pins}) != len(pins):
        raise ValueError('duplicate pinned archive path')
    pages = []
    previous = None
    seen = set()
    for seq, (path, digest) in enumerate(pins):
        if (path.parent != cursor_file.parent or path == cursor_file
                or not path.is_absolute()):
            raise ValueError('archive and verified cursor must be distinct private siblings')
        events, proof = inspect_archive(path, expected_sha256=digest)
        identities = proof['archive_record_identity_sha256']
        if seq == 0:
            if 'capture_chain' in proof:
                raise ValueError('first pin must be the original spool seed')
            seed_anchor = events[-1].cursor
            seen.update(event.cursor for event in events)
        else:
            chain = {'schema': CHAIN_SCHEMA, 'sequence': seq,
                     'seed_archive_sha256': pins[0][1],
                     'previous_archive_sha256': pins[seq-1][1]}
            if (proof.get('capture_chain') != chain or len(events) < 2
                    or events[0] != previous[0] or identities[0] != previous[1]
                    or any(event.cursor in seen for event in events[1:])):
                raise ValueError('pinned spool chain gap, changed record or duplicate event')
            seen.update(event.cursor for event in events[1:])
            pages.append((path, digest, events))
        previous = events[-1], identities[-1]
    return seed_anchor, pages


def audit_spool(a, pins):
    if (type(a.max_events) is not int or not 1 <= a.max_events <= MAX_EVENTS_PER_BATCH
            or type(a.batch_size) is not int or not 1 <= a.batch_size <= MAX_EVENTS_PER_BATCH
            or type(a.max_original_mib) is not int
            or not 1 <= a.max_original_mib <= MAX_EXTENDED_SOURCE_BYTES // (1024**2)):
        raise ValueError('bounded audit event, batch and original byte limits required')
    if not a.cursor_file.is_file():
        raise ValueError('spool audit requires existing verified cursor')
    with exclusive_private_cursor_auditor(a.cursor_file):
        start = validated_cursor(a.cursor_file, initial_since=None)
        seed, pages = verify_chain(a.cursor_file, pins)
        cursors = [seed] + [e.cursor for _, _, rows in pages for e in rows[1:]]
        anchor = start['last_successful_event_cursor']
        if anchor not in cursors:
            raise ValueError('verified audit cursor outside supplied pinned spool range')
        offset = cursors.index(anchor)
        remaining = len(cursors) - 1 - offset
        receipts = []
        current = start
        # A previous partial cursor transaction is not an invitation to
        # replay the batch, even when its receipt name is different.
        pending = a.cursor_file.with_name('.'+a.cursor_file.name+'.pending-owned')
        if not a.check_only and (pending.exists() or pending.is_symlink()):
            raise ValueError('uncertain previous cursor transaction; reconcile first')
        if not a.check_only:
            for path, digest, rows in pages:
                ids = [e.cursor for e in rows]
                while current['last_successful_event_cursor'] in ids[:-1]:
                    used = current['total_events_audited'] - start['total_events_audited']
                    count = min(a.batch_size, a.max_events - used)
                    if count <= 0:
                        break
                    pos = ids.index(current['last_successful_event_cursor'])
                    expected = ids[pos+1:pos+1+count]
                    # Stable name for this archive and starting anchor, independent
                    # of the caller's turn, batch size or retry request.
                    key = hashlib.sha256((digest+'\n'+ids[pos]).encode()).hexdigest()
                    output = a.cursor_file.parent / ('spool-audit-'+key+'.json')
                    ensure_private_new_file(output)
                    args = SimpleNamespace(source_map=a.source_map, native_db=a.native_db,
                        original_root=a.original_root, derived_root=a.derived_root,
                        completed_ledger=a.completed_ledger, cursor_file=a.cursor_file,
                        initial_since=None, capture_completion_archive=None,
                        completion_archive=path, completion_archive_sha256=digest,
                        batch_size=count, max_original_mib=a.max_original_mib)
                    with redirect_stdout(sys.stderr):
                        run_incremental_batch(args, output)
                    receipt = json.loads(output.read_bytes())
                    nxt = validated_cursor(a.cursor_file, initial_since=None)
                    receipt_sha = hashlib.sha256(output.read_bytes()).hexdigest()
                    if (receipt.get('schema') != REPORT_SCHEMA
                            or receipt.get('all_selected_originals_verified') is not True
                            or receipt.get('cursor_advanced') is not True
                            or receipt.get('previous_cursor') != ids[pos]
                            or receipt['completion_archive_proof']['archive_sha256'] != digest
                            or receipt['completion_archive_proof']['selected_event_cursors'] != expected
                            or nxt['last_successful_event_cursor'] != expected[-1]
                            or nxt['last_successful_audit_file'] != str(output)
                            or nxt['last_successful_original_receipt_sha256'] != receipt_sha
                            or nxt['total_events_audited'] != current['total_events_audited']+len(expected)):
                        raise ValueError('incremental auditor returned inconsistent receipt; preserve it')
                    receipts.append({'path': str(output), 'sha256': receipt_sha,
                        'events': len(expected), 'nodes': receipt['native_summary_nodes_physically_verified']})
                    current = nxt
                if current['total_events_audited'] - start['total_events_audited'] >= a.max_events:
                    break
        done = current['total_events_audited'] - start['total_events_audited']
        if done < 0 or done > remaining or cursors[offset+done] != current['last_successful_event_cursor']:
            raise ValueError('audit cursor continuity mismatch')
        return {'start_events': start['total_events_audited'], 'end_events': current['total_events_audited'],
            'pending_at_start': remaining, 'new_events_verified': done,
            'pending_in_pinned_chain': remaining-done, 'receipts': receipts,
            'check_only': a.check_only, 'last_pinned_archive_sha256': pins[-1][1],
            'verified_cursor_sha256': hashlib.sha256(a.cursor_file.read_bytes()).hexdigest(),
            'scope': 'Only explicitly pinned spool chain; not live queue, continuous historical coverage or summary factual accuracy.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cursor-file', 'pinned-archives-json', 'source-map', 'native-db',
                 'original-root', 'derived-root', 'completed-ledger'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-events', type=int, default=10)
    parser.add_argument('--max-original-mib', type=int, default=128)
    parser.add_argument('--check-only', action='store_true')
    a = parser.parse_args()
    print(json.dumps(audit_spool(a, read_pins(a.pinned_archives_json)), indent=2), flush=True)


if __name__ == '__main__':
    main()
