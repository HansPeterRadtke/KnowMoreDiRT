#!/usr/bin/env python3
"""Broker-managed, bounded completion observation spool (never a source writer).

The immutable archive pages are their own restart checkpoints: no mutable
watermark file can claim an event not present in the published bytes. One
explicitly pinned seed and an exact linked chain are required. The source
audit cursor is validated at startup but never advanced by this operator.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from file_system_catalog import completion_journal_archive as archive
from raspi_incremental_summary_integrity import validated_cursor

MAX_PAGES = 256
PREFIX = re.compile(r'completion-spool-[a-z0-9-]{1,60}\Z')
MIN_FREE = 32 * 1024**3


def _private_file_sha(path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                or stat.S_IMODE(st.st_mode) != 0o600
                or not 1 <= st.st_size <= archive.MAX_ARCHIVE_BYTES):
            raise ValueError('unsafe completion spool archive')
        raw = f.read(archive.MAX_ARCHIVE_BYTES + 1)
    if len(raw) > archive.MAX_ARCHIVE_BYTES:
        raise ValueError('oversized completion spool archive')
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def _spool_lock(root, prefix):
    fd = os.open(root / '.completion-spool.lock',
                 os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                or stat.S_IMODE(st.st_mode) != 0o600 or st.st_nlink != 1):
            raise ValueError('unsafe completion spool lock')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('completion spool already active') from exc
        yield
    finally:
        os.close(fd)


class Spool:
    def __init__(self, *, cursor_file, seed_archive, seed_sha256, prefix,
                 max_pages=MAX_PAGES):
        self.cursor_file = Path(cursor_file)
        self.seed = Path(seed_archive)
        self.root = self.cursor_file.parent
        self.seed_sha = seed_sha256
        if not isinstance(prefix, str) or not PREFIX.fullmatch(prefix):
            raise ValueError('invalid completion spool prefix')
        if type(max_pages) is not int or not 1 <= max_pages <= MAX_PAGES:
            raise ValueError('invalid completion spool page bound')
        self.prefix = prefix
        self.max_pages = max_pages
        if (not self.root.is_dir() or self.root.is_symlink()
                or self.root.stat().st_uid != os.getuid()
                or stat.S_IMODE(self.root.stat().st_mode) != 0o700
                or self.seed.parent != self.root
                or self.seed == self.cursor_file or self.seed.name.startswith(prefix + '-')
                or self.cursor_file.is_symlink()):
            raise ValueError('completion spool requires private sibling files')
        self.sequence = 0

    def name(self, sequence):
        return self.root / f'{self.prefix}-{sequence:06d}.json'

    def chain(self, sequence, prev):
        return {'schema': archive.CHAIN_SCHEMA, 'sequence': sequence,
                'seed_archive_sha256': self.seed_sha,
                'previous_archive_sha256': prev}

    def restore(self):
        # The supplied seed is independently pinned. Subsequent owner-private
        # files are inspected and linked by digest. This is not a signature
        # against a privileged writer changing the unpinned last archive.
        self.sequence = 0
        events, proof = archive.inspect_archive(self.seed, expected_sha256=self.seed_sha)
        self.last = events[-1]
        self.last_record = proof['archive_record_identity_sha256'][-1]
        self.previous_sha = self.seed_sha
        self.seen = {event.cursor for event in events}
        self.prior_hashes, self.prior_audited_events = archive.read_rollover_fence(
            self.seed, proof, events)
        self.audit_offsets = {self.last.cursor: 0}
        valid_audit_anchors = {self.last.cursor}
        pages = sorted(self.root.glob(self.prefix + '-*.json'))
        if set(self.root.glob('completion-spool-*.json')) != set(pages):
            raise ValueError('another completion spool chain exists in this epoch')
        if len(pages) > self.max_pages:
            raise ValueError('completion spool page bound exceeded')
        for seq, path in enumerate(pages, 1):
            if path != self.name(seq):
                raise ValueError('completion spool page gap or unexpected filename')
            digest = _private_file_sha(path)
            rows, info = archive.inspect_archive(path, expected_sha256=digest)
            if info.get('capture_chain') != self.chain(seq, self.previous_sha):
                raise ValueError('completion spool archive chain mismatch')
            self.check_next(rows, info['archive_record_identity_sha256'][0])
            self.accept(rows, info['archive_record_identity_sha256'][-1], digest)
            self.sequence = seq
            valid_audit_anchors.update(event.cursor for event in rows[1:])
            for event in rows[1:]:
                self.audit_offsets[event.cursor] = len(self.audit_offsets)
        self.audit_anchors = valid_audit_anchors
        return self.check_audit_anchor()

    def check_audit_anchor(self):
        current = validated_cursor(self.cursor_file, initial_since=None)
        if current is None or current['last_successful_event_cursor'] not in self.audit_anchors:
            raise ValueError('current verified audit cursor is outside this spool chain')
        if (self.prior_audited_events is not None
                and current['total_events_audited'] != self.prior_audited_events
                + self.audit_offsets[current['last_successful_event_cursor']]):
            raise ValueError('rollover audit count disagrees with verified boundary')
        return current

    def check_next(self, rows, first_record):
        if (len(rows) < 2 or rows[0] != self.last or first_record != self.last_record
                or any(event.cursor in self.seen
                       or (self.prior_hashes and archive.cursor_identity_sha256(event.cursor) in self.prior_hashes)
                       for event in rows[1:])):
            raise ValueError('completion spool gap, changed anchor or replayed event')

    def accept(self, rows, last_record, digest):
        self.seen.update(event.cursor for event in rows[1:])
        self.last = rows[-1]
        self.last_record = last_record
        self.previous_sha = digest

    def step(self):
        if self.sequence >= self.max_pages:
            raise ValueError('completion spool page bound reached; preserve all pages')
        v = os.statvfs(self.root)
        if v.f_bavail * v.f_frsize < MIN_FREE + archive.MAX_ARCHIVE_BYTES:
            raise ValueError('completion spool storage reserve reached')
        self.check_audit_anchor()
        records = archive.capture_records(self.last.cursor)
        self.check_audit_anchor()
        rows = archive._validated_records(records)
        if rows[0] != self.last or archive.record_identity_sha256(records[0]) != self.last_record:
            raise ValueError('completion spool retained anchor changed')
        if len(rows) == 1:
            return None
        self.check_next(rows, archive.record_identity_sha256(records[0]))
        seq = self.sequence + 1
        path = self.name(seq)
        digest = archive.publish_observed_archive(path, anchor=self.last.cursor,
                        records=records, chain=self.chain(seq, self.previous_sha))
        # If interrupted before this readback, restore discovers the exact
        # single-file atomic publication. No separate checkpoint can be lost.
        observed, proof = archive.inspect_archive(path, expected_sha256=digest)
        if (observed != rows or proof['capture_chain'] != self.chain(seq, self.previous_sha)
                or proof['archive_record_identity_sha256'] !=
                    [archive.record_identity_sha256(line) for line in records]):
            raise ValueError('published completion spool archive readback mismatch')
        self.accept(observed, proof['archive_record_identity_sha256'][-1], digest)
        self.audit_anchors.update(event.cursor for event in observed[1:])
        for event in observed[1:]:
            self.audit_offsets[event.cursor] = len(self.audit_offsets)
        self.sequence = seq
        return {'event': 'completion_page_preserved', 'sequence': seq,
                'archive_path': str(path), 'archive_sha256': digest,
                'new_events': len(rows) - 1, 'watermark_cursor': self.last.cursor,
                'source_graph_verification_performed': False, 'audit_cursor_advanced': False}


def emit(event):
    print(json.dumps(event, sort_keys=True), flush=True)


def run(spool, *, once, poll_seconds, duration_seconds, stop, continuous=False):
    if once and continuous:
        raise ValueError('single capture cannot use continuous windows')
    if not 10 <= poll_seconds <= 300 or not 1 <= duration_seconds <= 21600:
        raise ValueError('poll or duration outside bounded collector policy')
    with _spool_lock(spool.root, spool.prefix):
        current = spool.restore()
        emit({'event': 'completion_spool_ready', 'sequence': spool.sequence,
              'watermark_cursor': spool.last.cursor, 'archive_sha256': spool.previous_sha,
              'verified_audit_events_at_start': current['total_events_audited']})
        end = time.monotonic() + duration_seconds
        last_health = None
        while not stop.is_set():
            if time.monotonic() >= end:
                if not continuous:
                    break
                # A continuous admitted job retains the one epoch lock and
                # revalidates the bounded chain at each window boundary.
                # A changed last page must not be accepted as a fresh seed.
                tail = (spool.sequence, spool.last, spool.last_record,
                        spool.previous_sha)
                current = spool.restore()
                if tail != (spool.sequence, spool.last, spool.last_record,
                            spool.previous_sha):
                    raise ValueError('continuous spool tail changed at window boundary')
                if stop.is_set():
                    break
                emit({'event': 'completion_spool_window_reverified',
                      'sequence': spool.sequence,
                      'archive_sha256': spool.previous_sha,
                      'watermark_cursor': spool.last.cursor,
                      'verified_audit_events': current['total_events_audited']})
                end = time.monotonic() + duration_seconds
            result = spool.step()
            if result is not None:
                emit(result)
            now = time.monotonic()
            if not once and (last_health is None or now - last_health >= 300):
                emit({'event': 'completion_spool_poll_ok', 'sequence': spool.sequence,
                      'archive_sha256': spool.previous_sha,
                      'watermark_cursor': spool.last.cursor,
                      'new_page': result is not None,
                      'source_graph_verification_performed': False})
                last_health = now
            if once:
                return
            # A full page may leave additional retained events; drain it
            # promptly instead of waiting one entire poll interval.
            if result and result['new_events'] == archive.MAX_EVENTS_PER_BATCH:
                continue
            stop.wait(min(poll_seconds, max(0, end - time.monotonic())))
        emit({'event': 'completion_spool_stopped', 'sequence': spool.sequence,
              'archive_sha256': spool.previous_sha,
              'watermark_cursor': spool.last.cursor})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cursor-file', required=True, type=Path)
    parser.add_argument('--seed-archive', required=True, type=Path)
    parser.add_argument('--seed-sha256', required=True)
    parser.add_argument('--prefix', required=True)
    lifetime = parser.add_mutually_exclusive_group()
    lifetime.add_argument('--once', action='store_true')
    lifetime.add_argument('--continuous', action='store_true',
                          help='Repeat bounded verification windows within an explicitly admitted long-lived job; retain all archive and storage guards')
    parser.add_argument('--poll-seconds', type=int, default=30)
    parser.add_argument('--duration-seconds', type=int, default=3600)
    args = parser.parse_args()
    if not 10 <= args.poll_seconds <= 300 or not 1 <= args.duration_seconds <= 21600:
        parser.error('poll or duration outside bounded collector policy')
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    spool = Spool(cursor_file=args.cursor_file, seed_archive=args.seed_archive,
                  seed_sha256=args.seed_sha256, prefix=args.prefix)
    run(spool, once=args.once, poll_seconds=args.poll_seconds,
        duration_seconds=args.duration_seconds, stop=stop, continuous=args.continuous)


if __name__ == '__main__':
    main()
