"""Capture may advance only its observation watermark, never the audit cursor."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import raspi_capture_completion_page as capture
from file_system_catalog import completion_journal_archive as archive


def line(i, *, path=None, stamp=None, unit=None):
    return json.dumps({
        '__CURSOR': f's=deadbeef;i={i:05x};t={i:08x}',
        '__REALTIME_TIMESTAMP': str(stamp or (1796950000000000 + i*1000000)),
        '_SYSTEMD_UNIT': unit or archive.SOURCE_UNITS[0],
        'MESSAGE': archive.PREFIX + '2026-12-11T03:00:00+00:00 ' + (path or f'papers/{i:03}.pdf'),
    }) + '\n'


def cursor(i):
    return json.loads(line(i))['__CURSOR']


class CaptureOnlyCompletionPageTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.root.chmod(0o700)
        self.cursor = self.root / 'cursor.json'
        prior = self.root / 'prior-audit.json'
        self.write(prior, {'schema':'kmd.private_incremental_current_source_summary_provenance_cursor_batch.v1',
            'last_event_cursor':cursor(2), 'cursor_advanced':True, 'all_selected_originals_verified':True})
        self.write(self.cursor, {'schema':'kmd.private_read_only_completed_original_journal_cursor.v1',
            'project':capture.PROJECT, 'last_successful_event_cursor':cursor(2),
            'last_successful_audit_file':str(prior), 'last_successful_original_receipt_sha256':self.sha(prior),
            'total_events_audited':2})
        self.before = self.cursor.read_bytes()

    @staticmethod
    def write(path, obj):
        path.write_text(json.dumps(obj))
        path.chmod(0o600)

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def make_archive(self, name, records):
        path = self.root / name
        with mock.patch.object(archive, 'capture_records', return_value=records):
            digest = archive.capture_archive(path, anchor=json.loads(records[0])['__CURSOR'])
        return path, digest

    def run_capture(self, records, *, refs=(), name='next', expected_anchor=2):
        def read(anchor):
            self.assertEqual(cursor(expected_anchor), anchor)
            return records
        with mock.patch.object(archive, 'capture_records', side_effect=read):
            return capture.capture_page_only(cursor_file=self.cursor,
                archive=self.root / (name+'.json'), output=self.root / (name+'-receipt.json'),
                previous_archives=refs)

    def test_capture_is_not_a_source_audit_or_cursor_advance(self):
        result = self.run_capture([line(2), line(3), line(4)])
        self.assertEqual(2,result['new_captured_events'])
        self.assertEqual(cursor(4),result['capture_watermark_cursor'])
        self.assertFalse(result['audit_cursor_advanced'])
        self.assertFalse(result['source_graph_verification_performed'])
        self.assertEqual(self.before,self.cursor.read_bytes())
        self.assertEqual(result['receipt_sha256'],self.sha(self.root/'next-receipt.json'))
        self.assertEqual(result['new_capture']['archive_sha256'],self.sha(self.root/'next.json'))
        events, proof = archive.read_archive(self.root/'next.json',
            expected_sha256=result['new_capture']['archive_sha256'],previous_cursor=cursor(2),limit=25)
        self.assertEqual([cursor(3),cursor(4)],[x.cursor for x in events])

    def test_unverified_watermark_chain_resume_interior_verified_anchor(self):
        first = self.make_archive('first.json',[line(1),line(2),line(3),line(4)])
        second = self.make_archive('second.json',[line(4),line(5)])
        result = self.run_capture([line(5),line(6),line(7)],refs=[first,second],expected_anchor=5)
        self.assertEqual([2,1],[x['new_events_after_chain_anchor'] for x in result['previous_pinned_captures']])
        self.assertEqual(cursor(7),result['capture_watermark_cursor'])
        self.assertEqual(self.before,self.cursor.read_bytes())

    def test_wrong_pin_missing_anchor_and_nonlinked_page_refuse_before_new_capture(self):
        first = self.make_archive('first.json',[line(2),line(3)])
        gap = self.make_archive('gap.json',[line(4),line(5)])
        missing = self.make_archive('missing.json',[line(1)])
        for refs in ([ (first[0],'0'*64) ], [missing], [first,gap]):
            with self.subTest(refs=refs),mock.patch.object(archive,'capture_records',side_effect=AssertionError('no live read')):
                with self.assertRaises(ValueError):
                    capture.capture_page_only(cursor_file=self.cursor,archive=self.root/'next.json',
                        output=self.root/'next-receipt.json',previous_archives=refs)
        self.assertFalse((self.root/'next.json').exists())
        self.assertEqual(self.before,self.cursor.read_bytes())

    def test_same_cursor_different_event_and_nonanchor_duplicate_rejected(self):
        first = self.make_archive('first.json',[line(2),line(3)])
        changed = self.make_archive('changed.json',[line(3,path='papers/other.pdf'),line(4)])
        different_worker = self.make_archive('different-worker.json',
            [line(3,unit=archive.SOURCE_UNITS[1]),line(4)])
        repeated = self.make_archive('repeated.json',
            [line(3),line(2,stamp=1796950005000000)])
        for refs in ([first,changed],[first,different_worker],[first,repeated],[first,first]):
            with self.subTest(refs=refs),mock.patch.object(archive,'capture_records',side_effect=AssertionError('no live read')):
                with self.assertRaises(ValueError):
                    capture.capture_page_only(cursor_file=self.cursor,archive=self.root/'next.json',
                        output=self.root/'next-receipt.json',previous_archives=refs)
        self.assertEqual(self.before,self.cursor.read_bytes())

    def test_empty_capture_is_observation_only_and_existing_paths_are_not_replaced(self):
        result = self.run_capture([line(2)])
        self.assertEqual(0,result['new_captured_events'])
        self.assertEqual(cursor(2),result['capture_watermark_cursor'])
        before=(self.root/'next.json').read_bytes()
        with self.assertRaises(ValueError):self.run_capture([line(2),line(3)])
        self.assertEqual(before,(self.root/'next.json').read_bytes())
        self.assertEqual(self.before,self.cursor.read_bytes())

    def test_invalid_prior_audit_receipt_and_private_path_fail_closed(self):
        (self.root/'prior-audit.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'receipt digest changed'):
            self.run_capture([line(2),line(3)])
        self.assertFalse((self.root/'next.json').exists())
        self.assertEqual(self.before,self.cursor.read_bytes())


if __name__ == '__main__':
    unittest.main()
