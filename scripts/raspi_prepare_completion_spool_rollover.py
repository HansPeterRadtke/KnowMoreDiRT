#!/usr/bin/env python3
"""Prepare a new private capture epoch from a fully audited terminal predecessor.

No journal read, source audit, broker mutation, collector launch or change to
the old epoch. Require a separately admitted successor after this preparation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

from raspi_completion_capture_successor import (
    IDENTITY, JOB, BOOKING, read_private, broker_status, any_native_collector,
)
from raspi_completion_capture_spool import Spool, _spool_lock, MIN_FREE
from raspi_audit_completion_spool import read_pins, verify_chain, MAX_PIN_BYTES
from raspi_incremental_summary_integrity import (
    validated_cursor, exclusive_private_cursor_auditor, write_exclusive_json,
)
from file_system_catalog import completion_journal_archive as archive

FIELDS = {'predecessor', 'predecessor_end_at', 'old_cursor_file',
          'old_cursor_sha256', 'pinned_archives_json', 'pinned_archives_sha256',
          'next_epoch_directory'}
EPOCH = re.compile(r'completion-epoch-[a-z0-9-]{1,60}\Z')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_config(c):
    if not isinstance(c, dict) or set(c) != FIELDS:
        raise ValueError('invalid rollover configuration fields')
    p = c['predecessor']
    if (not isinstance(p, dict) or set(p) != set(IDENTITY)
            or not isinstance(p['id'], str) or not JOB.fullmatch(p['id'])
            or not isinstance(p['booking_id'], str) or not BOOKING.fullmatch(p['booking_id'])
            or type(p['generation']) is not int or p['generation'] < 1
            or any(not isinstance(p[k], str) or not 1 <= len(p[k]) <= 128
                   for k in ('request_key', 'template_id'))):
        raise ValueError('invalid exact rollover predecessor identity')
    end = c['predecessor_end_at']
    if end is not None and (type(end) not in (int, float) or not math.isfinite(end) or end <= 0):
        raise ValueError('invalid predecessor booking boundary')
    for k in ('old_cursor_file', 'pinned_archives_json', 'next_epoch_directory'):
        if not isinstance(c[k], str) or not Path(c[k]).is_absolute() or '..' in Path(c[k]).parts:
            raise ValueError('require exact absolute rollover paths')
    for k in ('old_cursor_sha256', 'pinned_archives_sha256'):
        if not isinstance(c[k], str) or not archive.DIGEST.fullmatch(c[k]):
            raise ValueError('require exact rollover evidence SHA256')
    old = Path(c['old_cursor_file'])
    new = Path(c['next_epoch_directory'])
    if new.parent != old.parent.parent or not EPOCH.fullmatch(new.name):
        raise ValueError('new completion epoch must be an exact new private sibling')
    if new.exists() or new.is_symlink() or new.parent.is_symlink():
        raise ValueError('new completion epoch already exists or is unsafe; preserve it')
    archive._private_parent(old)
    return c


def terminal_predecessor(c, rpc):
    p = c['predecessor']
    j = rpc('job_status', {'job_id': p['id']})
    b = rpc('get', {'booking_id': p['booking_id']})
    if (any(j.get(k) != p[k] for k in IDENTITY)
            or j.get('state') != 'finished' or j.get('desired') not in (0, False)
            or b.get('id') != p['booking_id'] or b.get('project') != archive.PROJECT
            or b.get('end_at') != c['predecessor_end_at']
            or b.get('state') not in ('released', 'expired') or b.get('desired') not in (0, False)):
        raise ValueError('rollover requires exact terminal predecessor job and booking')


def write_bytes(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def prepare_rollover(c, *, rpc=broker_status, native=any_native_collector):
    c = checked_config(c)
    old = Path(c['old_cursor_file'])
    pin_file = Path(c['pinned_archives_json'])
    new = Path(c['next_epoch_directory'])
    terminal_predecessor(c, rpc)
    if native():
        raise ValueError('native completion collector still exists; rollover refused')
    with _spool_lock(old.parent, 'completion-spool-rollover'), exclusive_private_cursor_auditor(old):
        terminal_predecessor(c, rpc)
        if native():
            raise ValueError('native completion collector still exists; rollover refused')
        pending = old.with_name('.'+old.name+'.pending-owned')
        if pending.exists() or pending.is_symlink():
            raise ValueError('uncertain prior audit transaction; reconcile before rollover')
        cursor_raw = read_private(old, 65536)
        pins_raw = read_private(pin_file, MAX_PIN_BYTES)
        if digest(cursor_raw) != c['old_cursor_sha256'] or digest(pins_raw) != c['pinned_archives_sha256']:
            raise ValueError('pinned prior rollover evidence changed')
        state = validated_cursor(old, initial_since=None)
        pins = read_pins(pin_file)
        if len(pins) < 2:
            raise ValueError('rollover requires a captured predecessor page')
        if set(old.parent.glob('completion-spool-*.json')) != {path for path, _ in pins[1:]}:
            raise ValueError('unrepresented predecessor spool pages; preserve them')
        anchor, pages, details = verify_chain(old, pins, return_details=True)
        last_path, last_sha, last_events = pages[-1]
        if state['last_successful_event_cursor'] != last_events[-1].cursor:
            raise ValueError('predecessor audit has not reached its exact captured tail')
        new_events = sum(len(events)-1 for _, _, events in pages)
        if (details['prior_audited_events'] is not None
                and state['total_events_audited'] != details['prior_audited_events'] + new_events):
            raise ValueError('predecessor rollover count is inconsistent')
        tail_raw = read_private(last_path, archive.MAX_ARCHIVE_BYTES)
        if digest(tail_raw) != last_sha:
            raise ValueError('prior tail archive changed')
        records = json.loads(tail_raw)['records']
        if archive._validated_records(records) != last_events:
            raise ValueError('prior tail record identity changed')
        prior_receipt = Path(state['last_successful_audit_file'])
        receipt_raw = read_private(prior_receipt, 4*1024*1024)
        if digest(receipt_raw) != state['last_successful_original_receipt_sha256']:
            raise ValueError('prior successful audit receipt changed')
        prior_proof = json.loads(receipt_raw).get('completion_archive_proof', {})
        selected = prior_proof.get('selected_event_cursors')
        if (prior_proof.get('archive_path') != str(last_path)
                or prior_proof.get('archive_sha256') != last_sha
                or not isinstance(selected, list) or not selected
                or selected[-1] != last_events[-1].cursor
                or selected != [e.cursor for e in last_events[-len(selected):]]):
            raise ValueError('prior audit receipt does not prove exact predecessor tail')
        hashes = set(details['prior_cursor_hashes'])
        hashes.update(archive.cursor_identity_sha256(v) for v in details['seen_cursors'])
        if not 1 <= len(hashes) <= archive.MAX_ROLLOVER_CURSORS:
            raise ValueError('bounded prior cursor fence exhausted; retain prior epoch')
        v = os.statvfs(new.parent)
        if v.f_bavail * v.f_frsize < MIN_FREE + archive.MAX_ROLLOVER_FENCE_BYTES + 8*1024*1024:
            raise ValueError('completion rollover storage reserve reached')
        # All input and terminal gates precede exclusive creation. A partial
        # directory after failure remains evidence and is never overwritten.
        new.mkdir(mode=0o700)
        copied_receipt = new/'prior-audit-receipt.json'
        write_bytes(copied_receipt, receipt_raw)
        cursor = new/'cursor.json'
        successor = dict(state, last_successful_audit_file=str(copied_receipt))
        cursor_sha = write_exclusive_json(cursor, successor)
        fence_sha = archive.publish_rollover_fence(new/archive.ROLLOVER_FENCE_FILENAME, hashes)
        marker = {'schema': archive.ROLLOVER_SCHEMA, 'prior_tail_archive_sha256': last_sha,
                  'prior_tail_record_sha256': archive.record_identity_sha256(records[-1]),
                  'prior_cursor_fence_sha256': fence_sha,
                  'prior_audited_events': state['total_events_audited']}
        seed = new/'rollover-seed.json'
        seed_sha = archive.publish_observed_archive(seed, anchor=last_events[0].cursor,
                                                    records=records, rollover=marker)
        test = Spool(cursor_file=cursor, seed_archive=seed, seed_sha256=seed_sha,
                     prefix='completion-spool-rollover')
        if (test.restore() != successor or test.prior_hashes != hashes
                or test.last.cursor != state['last_successful_event_cursor']
                or test.last_record != marker['prior_tail_record_sha256']):
            raise ValueError('new completion epoch readback mismatch')
        new_anchor, new_pages = verify_chain(cursor, [(seed, seed_sha)])
        if new_anchor != test.last.cursor or new_pages:
            raise ValueError('new completion epoch audit readback mismatch')
        if (read_private(old, 65536) != cursor_raw or read_private(pin_file, MAX_PIN_BYTES) != pins_raw
                or read_private(prior_receipt, 4*1024*1024) != receipt_raw
                or read_private(last_path, archive.MAX_ARCHIVE_BYTES) != tail_raw
                or set(old.parent.glob('completion-spool-*.json')) != {path for path, _ in pins[1:]}):
            raise ValueError('predecessor evidence changed during rollover preparation')
        terminal_predecessor(c, rpc)
        if native():
            raise ValueError('unexpected collector appeared during rollover preparation')
        ready = {'schema': 'kmd.private_completion_rollover_ready.v1',
                 'predecessor': c['predecessor'], 'old_cursor_file': str(old),
                 'old_cursor_sha256': c['old_cursor_sha256'],
                 'pinned_archives_json': str(pin_file),
                 'pinned_archives_sha256': c['pinned_archives_sha256'],
                 'prior_tail_archive': str(last_path), 'prior_tail_archive_sha256': last_sha,
                 'prior_receipt_sha256': digest(receipt_raw), 'cursor_file': str(cursor),
                 'cursor_sha256': cursor_sha, 'seed_archive': str(seed), 'seed_sha256': seed_sha,
                 'prior_cursor_fence_sha256': fence_sha, 'prior_cursor_hashes': len(hashes),
                 'verified_audited_events_unchanged': state['total_events_audited'],
                 'watermark_cursor': test.last.cursor,
                 'scope': 'Prepared only; no source audit, journal read, collector launch or historical-gap recovery.'}
        write_exclusive_json(new/'rollover-ready.json', ready)
        for directory in (new, new.parent):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_rollover(json.loads(read_private(args.config, 32768))), indent=2))


if __name__ == '__main__':
    main()
