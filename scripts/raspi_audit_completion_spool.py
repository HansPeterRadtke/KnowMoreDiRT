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
import sqlite3
from contextlib import closing
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from file_system_catalog.completion_journal_archive import (CHAIN_SCHEMA, inspect_archive,
    cursor_identity_sha256, read_rollover_fence)
from file_system_catalog.incremental_source_completion import MAX_EVENTS_PER_BATCH, latest_source_events
from file_system_catalog.recent_source_tree_audit import MAX_EXTENDED_SOURCE_BYTES, MAX_DERIVED_BYTES
from file_system_catalog.source_review_audit import safe_file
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


def verify_chain(cursor_file, pins, *, return_details=False):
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
            prior_hashes, prior_count = read_rollover_fence(path, proof, events)
        else:
            chain = {'schema': CHAIN_SCHEMA, 'sequence': seq,
                     'seed_archive_sha256': pins[0][1],
                     'previous_archive_sha256': pins[seq-1][1]}
            if (proof.get('capture_chain') != chain or len(events) < 2
                    or events[0] != previous[0] or identities[0] != previous[1]
                    or any(event.cursor in seen
                           or (prior_hashes and cursor_identity_sha256(event.cursor) in prior_hashes)
                           for event in events[1:])):
                raise ValueError('pinned spool chain gap, changed record or duplicate event')
            seen.update(event.cursor for event in events[1:])
            pages.append((path, digest, events))
        previous = events[-1], identities[-1]
    if return_details:
        return seed_anchor, pages, {'prior_audited_events': prior_count,
            'prior_cursor_hashes': prior_hashes, 'seen_cursors': seen}
    return seed_anchor, pages


SIZE_REFUSAL = 'ValueError: original or derivative exceeds independent byte audit limit'


def reconcile_size_refusal(a, current, path, digest, entries, failed):
    """Authorize a distinct verification only for a proven noncommitted size refusal.

    This does not change ordinary receipt refusal or recover an uncertain
    success. The previous explicit bound of legacy receipts must be supplied
    from their actual retained invocation. The new bound stays within the
    existing streaming original-byte maximum.
    """
    pin = getattr(a, 'reconcile_size_refusal_sha256', None)
    old_mib = getattr(a, 'previous_max_original_mib', None)
    if (not isinstance(pin, str) or type(old_mib) is not int
            or not 1 <= old_mib < a.max_original_mib
            or failed.is_symlink() or not failed.is_file()
            or failed.stat().st_uid != os.getuid()
            or stat.S_IMODE(failed.stat().st_mode) != 0o600
            or not 1 <= failed.stat().st_size <= 4*1024*1024):
        raise ValueError('require exact private known size-refusal receipt and increased bounded limit')
    raw = failed.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('size-refusal receipt pin mismatch')
    z = json.loads(raw)
    expected = [e.cursor for e in entries]
    selected = latest_source_events(entries)
    checks = z.get('checks')
    if (z.get('schema') != REPORT_SCHEMA or z.get('project') != current['project']
            or z.get('cursor_advanced') is not False
            or z.get('all_selected_originals_verified') is not False
            or z.get('previous_cursor') != current['last_successful_event_cursor']
            or z.get('first_event_cursor') != expected[0]
            or z.get('last_event_cursor') != expected[-1]
            or z.get('selected_completion_events') != len(entries)
            or z.get('selected_unique_source_paths') != len(selected)
            or z.get('publisher_original_files_and_derived_files_unchanged') is not True
            or z.get('no_new_download_model_query_or_native_writer') is not True
            or z.get('completion_archive_proof', {}).get('archive_path') != str(path)
            or z.get('completion_archive_proof', {}).get('archive_sha256') != digest
            or z.get('completion_archive_proof', {}).get('selected_event_cursors') != expected
            or z.get('max_original_mib', old_mib) != old_mib
            or not isinstance(checks, list) or len(checks) != len(selected)):
        raise ValueError('receipt is not an exact noncommitted size-limited batch')
    by_cursor = {q.get('source_event_cursor'): q for q in checks}
    if set(by_cursor) != {e.cursor for e in selected}:
        raise ValueError('size-refusal receipt has inconsistent source checks')
    failures = []
    with closing(sqlite3.connect(a.source_map.resolve().as_uri()+'?mode=ro', uri=True, timeout=20)) as sm:
        sm.execute('PRAGMA query_only=ON')
        for e in selected:
            q = by_cursor[e.cursor]
            if q.get('status') == 'verified':
                if q.get('original_path') != e.source_path:
                    raise ValueError('verified peer source identity mismatch')
                continue
            if (q.get('status') != 'not_currently_verified' or q.get('source_path') != e.source_path
                    or q.get('must_not_advance_cursor') is not True or q.get('reason') != SIZE_REFUSAL):
                raise ValueError('only exact size refusals are eligible for reconciliation')
            row = sm.execute("SELECT original_bytes,derived_path FROM originals WHERE source_path=? AND status='complete'", (e.source_path,)).fetchall()
            if len(row) != 1:
                raise ValueError('size-refused original no longer uniquely mapped')
            original = safe_file(a.original_root,e.source_path)
            derivative = safe_file(a.derived_root,row[0][1])
            size = original.stat().st_size
            if (size != row[0][0] or not old_mib*1024**2 < size <= a.max_original_mib*1024**2
                    or derivative.stat().st_size > MAX_DERIVED_BYTES):
                raise ValueError('actual original size does not establish a corrected bounded limit')
            failures.append({'source':e.source_path,'original_bytes':size})
    if not failures:
        raise ValueError('no size refusal to reconcile')
    return {'failed_receipt':str(failed),'failed_receipt_sha256':pin,
            'previous_max_original_mib':old_mib,'previous_bound_recorded_in_receipt':'max_original_mib' in z,
            'new_max_original_mib':a.max_original_mib,'size_refusals':failures,
            'prior_successful_receipt_sha256':current['last_successful_original_receipt_sha256'],
            'scope':'Distinct read-only verification under existing explicit larger streaming bound; no failed receipt or uncertain effect replay.'}


def audit_spool(a, pins):
    if (type(a.max_events) is not int or not 1 <= a.max_events <= MAX_EVENTS_PER_BATCH
            or type(a.batch_size) is not int or not 1 <= a.batch_size <= MAX_EVENTS_PER_BATCH
            or type(a.max_original_mib) is not int
            or not 1 <= a.max_original_mib <= MAX_EXTENDED_SOURCE_BYTES // (1024**2)):
        raise ValueError('bounded audit event, batch and original byte limits required')
    reconcile = getattr(a, 'reconcile_size_refusal_sha256', None)
    if bool(reconcile) != (getattr(a, 'previous_max_original_mib', None) is not None):
        raise ValueError('reconciliation requires both failure pin and previous bound')
    if reconcile and (a.check_only or a.max_events != a.batch_size):
        raise ValueError('reconcile exactly one bounded failed batch')
    if not a.cursor_file.is_file():
        raise ValueError('spool audit requires existing verified cursor')
    with exclusive_private_cursor_auditor(a.cursor_file):
        start = validated_cursor(a.cursor_file, initial_since=None)
        seed, pages, details = verify_chain(a.cursor_file, pins, return_details=True)
        cursors = [seed] + [e.cursor for _, _, rows in pages for e in rows[1:]]
        anchor = start['last_successful_event_cursor']
        if anchor not in cursors:
            raise ValueError('verified audit cursor outside supplied pinned spool range')
        offset = cursors.index(anchor)
        if (details['prior_audited_events'] is not None
                and start['total_events_audited'] != details['prior_audited_events'] + offset):
            raise ValueError('rollover audit count disagrees with verified boundary')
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
                    reconciliation = None
                    if reconcile:
                        reconciliation = reconcile_size_refusal(a, current, path, digest,
                            rows[pos+1:pos+1+count], output)
                        # One deterministic successor per exact failed receipt,
                        # independent of a further changed limit or turn.
                        recovery_key = hashlib.sha256((key+'\n'+reconcile).encode()).hexdigest()
                        output = a.cursor_file.parent / ('spool-reconciled-size-'+recovery_key+'.json')
                    ensure_private_new_file(output)
                    args = SimpleNamespace(source_map=a.source_map, native_db=a.native_db,
                        original_root=a.original_root, derived_root=a.derived_root,
                        completed_ledger=a.completed_ledger, cursor_file=a.cursor_file,
                        initial_since=None, capture_completion_archive=None,
                        completion_archive=path, completion_archive_sha256=digest,
                        batch_size=count, max_original_mib=a.max_original_mib,
                        reconciled_size_refusal=reconciliation)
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
                    if reconcile:
                        break
                if reconcile and receipts or current['total_events_audited'] - start['total_events_audited'] >= a.max_events:
                    break
        done = current['total_events_audited'] - start['total_events_audited']
        if reconcile and not receipts:
            raise ValueError('no matching pending size-refused batch')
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
    parser.add_argument('--reconcile-size-refusal-sha256')
    parser.add_argument('--previous-max-original-mib', type=int)
    a = parser.parse_args()
    print(json.dumps(audit_spool(a, read_pins(a.pinned_archives_json)), indent=2), flush=True)


if __name__ == '__main__':
    main()
