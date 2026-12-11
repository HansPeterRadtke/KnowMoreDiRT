"""Lossless bounded capture and pinned offline resumption; no live services."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from file_system_catalog import completion_journal_archive as archive


def line(i, *, unit=archive.SOURCE_UNITS[0], cursor=None, stamp=None, path=None):
    return json.dumps({
        '__CURSOR': cursor or f's=deadbeef;i={i:05x};t={i:08x}',
        '__REALTIME_TIMESTAMP': str(stamp or (1796950000000000 + i*1000000)),
        '_SYSTEMD_UNIT': unit,
        'MESSAGE': archive.PREFIX + '2026-12-11T03:00:00+00:00 ' + (path or f'papers/{i:03}.pdf'),
    }) + '\n'


def cursor(i):
    return json.loads(line(i))['__CURSOR']


class FinishedProcess:
    def __init__(self, body, code=0):
        self.stdout = io.StringIO(body)
        self.stderr = io.StringIO('')
        self.code = code
    def poll(self):
        return self.code
    def wait(self, timeout=None):
        return self.code


class CompletionArchiveTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.root.chmod(0o700)
        self.path = self.root / 'capture.json'

    def capture(self, records=None):
        if records is None:
            records = [line(i) for i in range(1, 8)]
        with mock.patch.object(archive, 'capture_records', return_value=records):
            return archive.capture_archive(self.path, anchor=cursor(1))

    def test_exact_capture_and_multiple_offline_pages(self):
        sha = self.capture()
        self.assertEqual(0o600, self.path.stat().st_mode & 0o777)
        self.assertEqual(sha, hashlib.sha256(self.path.read_bytes()).hexdigest())
        first, proof = archive.read_archive(self.path, expected_sha256=sha, previous_cursor=cursor(1), limit=2)
        self.assertEqual([cursor(2), cursor(3)], [e.cursor for e in first])
        self.assertFalse(proof['captured_range_exhausted'])
        # An absent/rotated journal is never called while reading the retained capture.
        with mock.patch.object(archive.subprocess, 'Popen', side_effect=AssertionError('live journal forbidden')):
            second, proof = archive.read_archive(self.path, expected_sha256=sha, previous_cursor=cursor(3), limit=4)
            self.assertEqual([cursor(i) for i in range(4, 8)], [e.cursor for e in second])
            self.assertTrue(proof['captured_range_exhausted'])
            empty, proof = archive.read_archive(self.path, expected_sha256=sha, previous_cursor=cursor(7), limit=4)
            self.assertEqual([], empty)
            self.assertTrue(proof['captured_range_exhausted'])
        self.assertFalse(set(e.cursor for e in first) & set(e.cursor for e in second))

    def test_wrong_digest_and_missing_anchor_refuse(self):
        sha = self.capture()
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            archive.read_archive(self.path, expected_sha256='0'*64, previous_cursor=cursor(1), limit=2)
        with self.assertRaisesRegex(ValueError, 'absent from pinned'):
            archive.read_archive(self.path, expected_sha256=sha, previous_cursor=cursor(9), limit=2)

    def test_capture_is_immutable_and_requires_private_file(self):
        sha = self.capture()
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.capture()
        self.assertEqual(before, self.path.read_bytes())
        self.path.chmod(0o644)
        with self.assertRaisesRegex(ValueError, 'owner-private'):
            archive.read_archive(self.path, expected_sha256=sha, previous_cursor=cursor(1), limit=2)

    def test_archive_rejects_bad_scope_order_duplicates_and_anchor(self):
        self.capture()
        original = json.loads(self.path.read_bytes())
        for patch in (
            {'project': 'wrong'},
            {'source_units': ['other.service']},
            {'anchor': cursor(2)},
            {'records': [line(1), line(1)]},
            {'records': [line(1), line(3), line(2)]},
            {'records': [line(1), line(2, unit='wrong.service')]},
            {'records': [line(1)] + [line(i) for i in range(2,28)]},
        ):
            with self.subTest(patch=patch.keys()):
                raw = json.dumps({**original, **patch}).encode()
                self.path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    archive.read_archive(self.path, expected_sha256=hashlib.sha256(raw).hexdigest(),
                                         previous_cursor=cursor(1), limit=3)

    def test_single_live_inclusive_stream_refuses_missing_or_wrong_anchor(self):
        for body in ('', line(2), line(1, unit='wrong.service'), line(1).rstrip('\n')):
            with self.subTest(body=body[:20]), mock.patch.object(archive.subprocess, 'Popen', return_value=FinishedProcess(body)):
                with self.assertRaises(ValueError):
                    archive.capture_records(cursor(1))
        with mock.patch.object(archive.subprocess, 'Popen', return_value=FinishedProcess(line(1) + line(2))) as proc:
            self.assertEqual([line(1), line(2)], archive.capture_records(cursor(1)))
            cmd = proc.call_args.args[0]
            self.assertIn('--cursor=' + cursor(1), cmd)
            self.assertFalse(any(x.startswith('--after-cursor=') for x in cmd))

    def test_failed_live_capture_cannot_publish_archive(self):
        with mock.patch.object(archive.subprocess, 'Popen', return_value=FinishedProcess(line(1) + line(2), 124)):
            with self.assertRaisesRegex(ValueError, 'failed or timed out'):
                archive.capture_archive(self.path, anchor=cursor(1))
        self.assertFalse(self.path.exists())

    def test_same_source_revisions_keep_distinct_event_cursors(self):
        sha = self.capture([line(1), line(2, path='papers/revised.pdf'), line(3, path='papers/revised.pdf')])
        events, proof = archive.read_archive(self.path, expected_sha256=sha, previous_cursor=cursor(1), limit=25)
        self.assertEqual([cursor(2), cursor(3)], [e.cursor for e in events])
        self.assertEqual(2, len(proof['selected_event_cursors']))

    def test_symlink_refused(self):
        sha = self.capture()
        alias = self.root / 'alias.json'
        alias.symlink_to(self.path)
        with self.assertRaises(OSError):
            archive.read_archive(alias, expected_sha256=sha, previous_cursor=cursor(1), limit=2)


if __name__ == '__main__':
    unittest.main()
