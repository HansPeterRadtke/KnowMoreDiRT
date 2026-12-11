#!/usr/bin/env python3
"""Preserve one bounded completion-journal page independently of source auditing.

Requires the existing verified audit cursor and, optionally, an ordered,
explicitly SHA-pinned chain of captures not yet completely audited. This
operator never opens the source databases or advances the audit cursor.
Run via the supported resource-broker job path; it is not a scheduler.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from file_system_catalog.completion_journal_archive import (
    capture_archive, inspect_archive,
)
from file_system_catalog.incremental_source_completion import MAX_EVENTS_PER_BATCH
from raspi_incremental_summary_integrity import (
    ensure_private_new_file, exclusive_private_cursor_auditor,
    validated_cursor, write_exclusive_json,
)

SCHEMA = 'kmd.private_capture_only_completion_page.v1'
PROJECT = 'owner-20261101-knowledge-library-growth-newchat'
MAX_PRIOR_CAPTURES = 16


def capture_page_only(*, cursor_file: Path, archive: Path, output: Path,
                      previous_archives=()) -> dict:
    cursor_file, archive, output = map(Path, (cursor_file, archive, output))
    if (not isinstance(previous_archives, (list, tuple))
            or len(previous_archives) > MAX_PRIOR_CAPTURES):
        raise ValueError('bounded previous completion archive chain required')
    refs = []
    for item in previous_archives:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('each previous archive requires path and exact SHA256 pin')
        refs.append((Path(item[0]), item[1]))
    paths = [cursor_file, archive, output, *(p for p, _ in refs)]
    parent = cursor_file.parent
    if (any(p.parent != parent for p in paths)
            or len(set(paths)) != len(paths)
            or not parent.is_dir() or parent.is_symlink()
            or parent.stat().st_uid != os.getuid()
            or stat.S_IMODE(parent.stat().st_mode) != 0o700):
        raise ValueError('capture chain requires distinct files in one owner-private directory')
    if (not cursor_file.is_file() or cursor_file.is_symlink()
            or cursor_file.stat().st_uid != os.getuid()):
        raise ValueError('capture-only requires existing owner-private verified audit cursor')
    ensure_private_new_file(archive)
    ensure_private_new_file(output)
    with exclusive_private_cursor_auditor(cursor_file):
        state = validated_cursor(cursor_file, initial_since=None)
        if state is None:
            raise ValueError('capture-only cannot establish initial audit history')
        cursor_sha = hashlib.sha256(cursor_file.read_bytes()).hexdigest()
        verified_anchor = state['last_successful_event_cursor']
        anchor = verified_anchor
        previous_event = None
        previous_record_sha = None
        seen = {verified_anchor}
        prior_proofs = []
        for i, (path, sha) in enumerate(refs):
            events, proof = inspect_archive(path, expected_sha256=sha)
            if i == 0:
                matches = [j for j, event in enumerate(events) if event.cursor == anchor]
                if len(matches) != 1:
                    raise ValueError('verified audit anchor missing from first pinned capture')
                offset = matches[0]
            else:
                if (events[0] != previous_event or
                        proof['archive_record_identity_sha256'][0] != previous_record_sha):
                    raise ValueError('previous captured page has a gap or mismatched shared anchor')
                offset = 0
            new = events[offset + 1:]
            if any(event.cursor in seen for event in new):
                raise ValueError('duplicate non-anchor event across completion capture chain')
            seen.update(event.cursor for event in new)
            previous_event = events[-1]
            previous_record_sha = proof['archive_record_identity_sha256'][-1]
            anchor = previous_event.cursor
            prior_proofs.append({**proof, 'new_events_after_chain_anchor': len(new)})
        digest = capture_archive(archive, anchor=anchor)
        events, proof = inspect_archive(archive, expected_sha256=digest)
        if (events[0].cursor != anchor or (previous_event is not None and
                (events[0] != previous_event or
                 proof['archive_record_identity_sha256'][0] != previous_record_sha))):
            raise ValueError('new completion capture has a mismatched shared anchor; preserve bytes')
        if any(event.cursor in seen for event in events[1:]):
            raise ValueError('new completion capture repeats a non-anchor event; preserve bytes')
        if hashlib.sha256(cursor_file.read_bytes()).hexdigest() != cursor_sha:
            raise ValueError('verified audit cursor changed during capture; preserve archive')
        report = {
            'schema': SCHEMA, 'project': PROJECT,
            'captured_utc': datetime.now(timezone.utc).isoformat(),
            'verified_audit_cursor_file': str(cursor_file),
            'verified_audit_cursor_sha256': cursor_sha,
            'verified_audit_event_cursor': verified_anchor,
            'verified_audit_events': state['total_events_audited'],
            'previous_pinned_captures': prior_proofs,
            'new_capture': proof,
            'new_captured_events': len(events) - 1,
            'capture_watermark_cursor': events[-1].cursor,
            'capture_page_full': len(events) == MAX_EVENTS_PER_BATCH + 1,
            'source_graph_verification_performed': False,
            'audit_cursor_advanced': False,
            'scope': 'Durable observed completion records only; not verified source graphs, live queue completeness, or continuous history outside the captured chain.',
        }
        receipt_sha = write_exclusive_json(output, report)
        parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        return {'receipt_path': str(output), 'receipt_sha256': receipt_sha, **report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cursor-file', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--previous-archive', action='append', nargs=2,
                        metavar=('PATH', 'SHA256'), default=[])
    args = parser.parse_args()
    result = capture_page_only(cursor_file=args.cursor_file, archive=args.archive,
                               output=args.output, previous_archives=args.previous_archive)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
