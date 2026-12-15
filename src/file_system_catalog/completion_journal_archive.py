"""Private, explicitly pinned evidence from retained completion-journal pages.

A capture is an observed bounded inclusive journal stream, not a certificate
of unobserved history or of current source-tree correctness. The existing
native source-tree auditor must still verify every selected source.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

from .incremental_source_completion import (
    MAX_EVENT_BYTES, MAX_EVENTS_PER_BATCH, PREFIX, SOURCE_UNITS,
    parse_completion_entry, validate_cursor,
)

SCHEMA = 'kmd.private_observed_completion_journal_page.v1'
PROJECT = 'owner-20261101-knowledge-library-growth-newchat'
MAX_ARCHIVE_BYTES = 512 * 1024
DIGEST = re.compile(r'[0-9a-f]{64}\Z')


def _validated_records(records):
    if (not isinstance(records, list)
            or not 1 <= len(records) <= MAX_EVENTS_PER_BATCH + 1):
        raise ValueError('invalid bounded archived completion record count')
    result = []
    seen = set()
    for line in records:
        event = parse_completion_entry(line)
        obj = json.loads(line)
        if obj.get('_SYSTEMD_UNIT') not in SOURCE_UNITS:
            raise ValueError('archived completion from unexpected worker unit')
        if event.cursor in seen:
            raise ValueError('duplicate archived completion cursor')
        if result and result[-1].journal_timestamp_us > event.journal_timestamp_us:
            raise ValueError('archived completion records out of order')
        seen.add(event.cursor)
        result.append(event)
    return result


def capture_records(anchor):
    """Read one bounded inclusive stream; never seek past a missing anchor."""
    validate_cursor(anchor)
    cmd = ['/usr/bin/timeout', '--signal=TERM', '45', 'journalctl',
           *(word for unit in SOURCE_UNITS for word in ('-u', unit)),
           '--no-pager', '--output=json', '--output-fields=MESSAGE,_SYSTEMD_UNIT',
           '--grep=^' + PREFIX, '--cursor=' + anchor]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True,
                               encoding='utf8', errors='strict',
                               env={**os.environ, 'TZ': 'UTC'}, bufsize=1)
    records = []
    intentional_stop = False
    try:
        assert process.stdout is not None
        while len(records) < MAX_EVENTS_PER_BATCH + 1:
            line = process.stdout.readline(MAX_EVENT_BYTES + 2)
            if not line:
                break
            if (not line.endswith('\n')
                    or len(line.encode('utf8')) > MAX_EVENT_BYTES):
                raise ValueError('unbounded or partial completion archive line')
            records.append(line)
            if len(records) == 1:
                if _validated_records(records)[0].cursor != anchor:
                    raise ValueError('exact archived completion anchor unavailable; no safe capture')
        if len(records) == MAX_EVENTS_PER_BATCH + 1 and process.poll() is None:
            intentional_stop = True
            process.terminate()
        try:
            code = process.wait(timeout=6)
        except subprocess.TimeoutExpired as exc:
            raise ValueError('bounded completion capture did not terminate') from exc
        if not records:
            raise ValueError('exact archived completion anchor unavailable; no safe capture')
        if code != 0 and not (intentional_stop and code in (-15, 143)):
            raise ValueError('completion capture failed or timed out; no archive published')
        events = _validated_records(records)
        if events[0].cursor != anchor:
            raise ValueError('exact archived completion anchor unavailable; no safe capture')
        return records
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()


def _private_parent(path):
    path = Path(path)
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise ValueError('completion archive parent must be an existing private directory')
    info = path.parent.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError('completion archive parent must be owner-only')
    return path


CHAIN_SCHEMA = 'kmd.private_completion_capture_chain.v1'


def _validate_chain(chain):
    if (not isinstance(chain, dict)
            or set(chain) != {'schema', 'sequence', 'seed_archive_sha256',
                              'previous_archive_sha256'}
            or chain['schema'] != CHAIN_SCHEMA
            or type(chain['sequence']) is not int
            or not 1 <= chain['sequence'] <= 999999
            or any(not isinstance(chain[k], str) or not DIGEST.fullmatch(chain[k])
                   for k in ('seed_archive_sha256', 'previous_archive_sha256'))):
        raise ValueError('invalid completion capture chain identity')
    return chain


def record_identity_sha256(line):
    return hashlib.sha256(json.dumps(json.loads(line), sort_keys=True,
        ensure_ascii=False, separators=(',', ':')).encode('utf8')).hexdigest()


ROLLOVER_SCHEMA = 'kmd.private_completion_epoch_seed.v1'
ROLLOVER_FENCE_SCHEMA = 'kmd.private_completion_prior_cursor_fence.v1'
ROLLOVER_FENCE_FILENAME = 'rollover-prior-cursors.json'
MAX_ROLLOVER_CURSORS = 750000
MAX_ROLLOVER_FENCE_BYTES = 64 * 1024 * 1024


def cursor_identity_sha256(cursor):
    validate_cursor(cursor)
    return hashlib.sha256(cursor.encode('utf8')).hexdigest()


def validate_rollover_marker(marker):
    fields = {'schema', 'prior_tail_archive_sha256', 'prior_tail_record_sha256',
              'prior_cursor_fence_sha256', 'prior_audited_events'}
    if (not isinstance(marker, dict) or set(marker) != fields
            or marker['schema'] != ROLLOVER_SCHEMA
            or type(marker['prior_audited_events']) is not int
            or marker['prior_audited_events'] < 1
            or any(not isinstance(marker[k], str) or not DIGEST.fullmatch(marker[k])
                   for k in ('prior_tail_archive_sha256', 'prior_tail_record_sha256',
                             'prior_cursor_fence_sha256'))):
        raise ValueError('invalid completion rollover marker')
    return marker


def _fence_values(values):
    if (not isinstance(values, list) or not 1 <= len(values) <= MAX_ROLLOVER_CURSORS
            or any(not isinstance(v, str) or not DIGEST.fullmatch(v) for v in values)
            or any(a >= b for a, b in zip(values, values[1:]))):
        raise ValueError('invalid bounded sorted rollover cursor fence')
    return set(values)


def publish_rollover_fence(path, cursor_hashes):
    """Persist exact prior cursor identities before publishing a rollover seed."""
    path = _private_parent(path)
    if path.name != ROLLOVER_FENCE_FILENAME or path.exists() or path.is_symlink():
        raise ValueError('unsafe or existing completion rollover fence')
    values = sorted(cursor_hashes)
    _fence_values(values)
    raw = (json.dumps({'schema': ROLLOVER_FENCE_SCHEMA, 'cursor_sha256': values},
                      separators=(',', ':')) + '\n').encode('utf8')
    if not 1 <= len(raw) <= MAX_ROLLOVER_FENCE_BYTES:
        raise ValueError('completion rollover fence byte bound exceeded')
    fd, tmp = tempfile.mkstemp(prefix='.completion-rollover-fence-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path, follow_symlinks=False)
        parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()


def read_rollover_fence(seed_path, proof, events):
    marker = proof.get('rollover')
    if marker is None:
        return set(), None
    marker = validate_rollover_marker(marker)
    path = _private_parent(Path(seed_path).with_name(ROLLOVER_FENCE_FILENAME))
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                or stat.S_IMODE(st.st_mode) != 0o600
                or not 1 <= st.st_size <= MAX_ROLLOVER_FENCE_BYTES):
            raise ValueError('unsafe completion rollover cursor fence')
        raw = f.read(MAX_ROLLOVER_FENCE_BYTES + 1)
    if (len(raw) > MAX_ROLLOVER_FENCE_BYTES
            or hashlib.sha256(raw).hexdigest() != marker['prior_cursor_fence_sha256']):
        raise ValueError('completion rollover fence digest mismatch')
    obj = json.loads(raw)
    if (not isinstance(obj, dict) or set(obj) != {'schema', 'cursor_sha256'}
            or obj['schema'] != ROLLOVER_FENCE_SCHEMA):
        raise ValueError('invalid completion rollover fence schema')
    hashes = _fence_values(obj['cursor_sha256'])
    if (not events or any(cursor_identity_sha256(e.cursor) not in hashes for e in events)
            or proof['archive_record_identity_sha256'][-1] != marker['prior_tail_record_sha256']):
        raise ValueError('rollover seed does not retain prior tail identity')
    return hashes, marker['prior_audited_events']


def publish_observed_archive(path, *, anchor, records, chain=None, rollover=None):
    """Persist one already observed bounded page as a single immutable file.

    Optional chain metadata belongs to the same atomic publication as the
    journal records. It is not a separate cursor or source-audit receipt.
    """
    path = _private_parent(path)
    if path.exists() or path.is_symlink():
        raise ValueError('completion archive already exists; preserve it')
    validate_cursor(anchor)
    events = _validated_records(records)
    if events[0].cursor != anchor:
        raise ValueError('observed completion page anchor mismatch')
    payload = {'schema': SCHEMA, 'project': PROJECT,
               'captured_utc': datetime.now(timezone.utc).isoformat(),
               'anchor': anchor, 'source_units': list(SOURCE_UNITS),
               'records': records}
    if chain is not None:
        payload['capture_chain'] = _validate_chain(chain)
    if rollover is not None:
        if chain is not None:
            raise ValueError('rollover seed cannot be an ordinary chain page')
        payload['rollover'] = validate_rollover_marker(rollover)
        read_rollover_fence(path, {'rollover': rollover,
            'archive_record_identity_sha256': [record_identity_sha256(x) for x in records]}, events)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + '\n').encode('utf8')
    if not 1 <= len(raw) <= MAX_ARCHIVE_BYTES:
        raise ValueError('completion archive byte bound exceeded')
    fd, tmp = tempfile.mkstemp(prefix='.completion-capture-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path, follow_symlinks=False)
        parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()


def capture_archive(path, *, anchor):
    """Capture and publish immutable bytes without replacing an existing file."""
    path = _private_parent(path)
    if path.exists() or path.is_symlink():
        raise ValueError('completion archive already exists; preserve it')
    return publish_observed_archive(path, anchor=anchor,
                                    records=capture_records(anchor))


def inspect_archive(path, *, expected_sha256):
    """Read all validated records of one bounded, explicitly pinned private capture.

    No live journal or source database access occurs. The returned event
    identities are observation evidence, not completed source audits.
    """
    if (not isinstance(expected_sha256, str)
            or not DIGEST.fullmatch(expected_sha256)):
        raise ValueError('completion archive requires exact SHA256 pin')
    path = _private_parent(path)
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(f.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600
                or not 1 <= info.st_size <= MAX_ARCHIVE_BYTES):
            raise ValueError('completion archive must be a bounded owner-private file')
        raw = f.read(MAX_ARCHIVE_BYTES + 1)
    if (len(raw) > MAX_ARCHIVE_BYTES
            or hashlib.sha256(raw).hexdigest() != expected_sha256):
        raise ValueError('completion archive SHA256 mismatch')
    obj = json.loads(raw)
    if (not isinstance(obj, dict) or obj.get('schema') != SCHEMA
            or obj.get('project') != PROJECT
            or obj.get('source_units') != list(SOURCE_UNITS)):
        raise ValueError('completion archive has wrong schema or source scope')
    events = _validated_records(obj.get('records'))
    if events[0].cursor != obj.get('anchor'):
        raise ValueError('completion archive first record is not its declared anchor')
    proof = {
        'scope': 'explicitly pinned previously observed bounded completion journal page; not live queue or history completeness',
        'archive_path': str(path),
        'archive_sha256': expected_sha256,
        'archive_anchor_cursor': events[0].cursor,
        'archive_last_cursor': events[-1].cursor,
        'archive_record_count_including_anchor': len(events),
        # Include the producer unit and exact journal message in shared
        # record identity; key ordering of journalctl JSON is not semantic.
        'archive_record_identity_sha256': [
            record_identity_sha256(line) for line in obj['records']
        ],
    }
    if 'capture_chain' in obj:
        proof['capture_chain'] = _validate_chain(obj['capture_chain'])
    if 'rollover' in obj:
        if 'capture_chain' in obj:
            raise ValueError('rollover seed cannot be an ordinary chain page')
        proof['rollover'] = validate_rollover_marker(obj['rollover'])
        if proof['archive_record_identity_sha256'][-1] != proof['rollover']['prior_tail_record_sha256']:
            raise ValueError('rollover seed tail record identity mismatch')
    return events, proof


def read_archive(path, *, expected_sha256, previous_cursor, limit):
    """Resume only from an exact anchor inside an explicitly pinned archive.

    No live journal access occurs here. Absence of further records only
    establishes exhaustion of the captured page, not live queue emptiness.
    """
    validate_cursor(previous_cursor)
    if type(limit) is not int or not 1 <= limit <= MAX_EVENTS_PER_BATCH:
        raise ValueError('invalid archived completion batch size')
    events, proof = inspect_archive(path, expected_sha256=expected_sha256)
    if 'rollover' in proof:
        raise ValueError('rollover seed is copied prior evidence, not a new audit page')
    indices = [i for i, event in enumerate(events) if event.cursor == previous_cursor]
    if len(indices) != 1:
        raise ValueError('previous verified cursor absent from pinned completion archive')
    start = indices[0] + 1
    selected = events[start:start + limit]
    proof.update({
        'previous_cursor_position': start - 1,
        'selected_event_cursors': [event.cursor for event in selected],
        'captured_range_exhausted': start + len(selected) == len(events),
    })
    return selected, proof
