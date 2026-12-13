"""Atomic observed-page restart and audit separation; no live service fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import sys
import threading
import unittest
from unittest import mock
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import raspi_completion_capture_spool as spool
from file_system_catalog import completion_journal_archive as archive


def line(i, *, unit=None, path=None, stamp=None):
    return json.dumps({'__CURSOR':f's=deadbeef;i={i:05x};t={i:08x}',
        '__REALTIME_TIMESTAMP':str(stamp or (1796950000000000+i*1000000)),
        '_SYSTEMD_UNIT':unit or archive.SOURCE_UNITS[0],
        'MESSAGE':archive.PREFIX+'2026-12-11T03:00:00+00:00 '+(path or f'papers/{i:03}.pdf')})+'\n'


def cursor(i):
    return json.loads(line(i))['__CURSOR']


class CompletionSpoolTests(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name);self.root.chmod(0o700)
        self.cursor=self.root/'cursor.json'
        self.seed=self.root/'seed.json'
        self.seed_sha=archive.publish_observed_archive(self.seed,anchor=cursor(1),records=[line(1),line(2)])
        self.set_cursor(2)
        patch=mock.patch.object(spool.os,'statvfs',return_value=SimpleNamespace(f_bavail=2**24,f_frsize=4096))
        patch.start();self.addCleanup(patch.stop)

    def set_cursor(self,n):
        prior=self.root/f'audit-{n}.json'
        prior.write_text(json.dumps({'schema':'kmd.private_incremental_current_source_summary_provenance_cursor_batch.v1',
            'last_event_cursor':cursor(n),'cursor_advanced':True,'all_selected_originals_verified':True}))
        prior.chmod(0o600)
        self.cursor.write_text(json.dumps({'schema':'kmd.private_read_only_completed_original_journal_cursor.v1',
            'project':archive.PROJECT,'last_successful_event_cursor':cursor(n),
            'last_successful_audit_file':str(prior),
            'last_successful_original_receipt_sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),
            'total_events_audited':n}))
        self.cursor.chmod(0o600)

    def new(self,**kw):
        return spool.Spool(cursor_file=self.cursor,seed_archive=self.seed,seed_sha256=self.seed_sha,
                           prefix='completion-spool-test',**kw)

    def step(self,s,records):
        with mock.patch.object(archive,'capture_records',return_value=records):
            return s.step()

    def test_idle_writes_no_page_and_does_not_advance_audit(self):
        s=self.new();s.restore()
        before=self.cursor.read_bytes()
        self.assertIsNone(self.step(s,[line(2)]))
        self.assertFalse(s.name(1).exists())
        self.assertEqual(before,self.cursor.read_bytes())

    def test_atomic_chain_and_restart_after_audit_advances(self):
        s=self.new();s.restore();before=self.cursor.read_bytes()
        a=self.step(s,[line(2),line(3),line(4)])
        self.assertEqual(2,a['new_events'])
        self.assertFalse(a['audit_cursor_advanced'])
        self.assertEqual(before,self.cursor.read_bytes())
        self.set_cursor(3)  # independently verified interior anchor
        t=self.new();t.restore()
        self.assertEqual(cursor(4),t.last.cursor)
        b=self.step(t,[line(4),line(5)])
        self.assertEqual(2,b['sequence'])
        ev,proof=archive.inspect_archive(t.name(2),expected_sha256=b['archive_sha256'])
        self.assertEqual(a['archive_sha256'],proof['capture_chain']['previous_archive_sha256'])
        self.assertEqual([cursor(4),cursor(5)],[x.cursor for x in ev])
        self.assertEqual(3,json.loads(self.cursor.read_bytes())['total_events_audited'])

    def test_interruption_after_publication_reconciles_without_second_write(self):
        s=self.new();s.restore()
        real=archive.publish_observed_archive
        def interrupted(*a,**kw):
            real(*a,**kw)
            raise RuntimeError('interrupted after atomic publication')
        with mock.patch.object(archive,'capture_records',return_value=[line(2),line(3)]),mock.patch.object(archive,'publish_observed_archive',side_effect=interrupted):
            with self.assertRaises(RuntimeError):s.step()
        raw=s.name(1).read_bytes()
        t=self.new();t.restore()
        self.assertEqual(1,t.sequence)
        self.assertIsNone(self.step(t,[line(3)]))
        self.assertEqual(raw,t.name(1).read_bytes())
        self.assertFalse(t.name(2).exists())

    def test_changed_anchor_and_nonanchor_duplicate_fail_closed(self):
        s=self.new();s.restore()
        for recs in ([line(2,unit=archive.SOURCE_UNITS[1]),line(3)],
                     [line(2),line(1,stamp=1796950003000000)]):
            with self.assertRaisesRegex(ValueError,'anchor|replayed'):
                self.step(s,recs)
        self.assertFalse(s.name(1).exists())

    def test_missing_page_and_changed_chain_digest_refuse(self):
        s=self.new();s.restore()
        self.step(s,[line(2),line(3)])
        self.step(s,[line(3),line(4)])
        p=s.name(1)
        raw=json.loads(p.read_bytes());raw['captured_utc']='changed'
        p.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,'chain mismatch'):self.new().restore()
        p.unlink()  # test-owned synthetic scratch only
        with self.assertRaisesRegex(ValueError,'page gap'):self.new().restore()

    def test_outside_audit_cursor_and_wrong_seed_pin_refuse(self):
        s=self.new();s.restore();self.step(s,[line(2),line(3)])
        self.set_cursor(9)
        with self.assertRaisesRegex(ValueError,'outside'):self.new().restore()
        t=self.new();t.seed_sha='0'*64
        with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):t.restore()

    def test_lock_and_page_reserve_guards(self):
        s=self.new(max_pages=1);s.restore()
        with spool._spool_lock(s.root,s.prefix):
            with self.assertRaisesRegex(ValueError,'already active'):
                with spool._spool_lock(s.root,'completion-spool-other'):pass
        with mock.patch.object(spool.os,'statvfs',return_value=SimpleNamespace(f_bavail=1,f_frsize=4096)),mock.patch.object(archive,'capture_records',side_effect=AssertionError('no read after reserve')):
            with self.assertRaisesRegex(ValueError,'reserve'):s.step()
        self.step(s,[line(2),line(3)])
        with self.assertRaisesRegex(ValueError,'page bound'):s.step()

    def test_other_chain_and_live_outside_audit_cursor_are_refused(self):
        s=self.new();s.restore()
        self.step(s,[line(2),line(3)])
        other=spool.Spool(cursor_file=self.cursor,seed_archive=self.seed,seed_sha256=self.seed_sha,
                          prefix='completion-spool-other')
        with self.assertRaisesRegex(ValueError,'another completion spool chain'):other.restore()
        self.set_cursor(9)
        with mock.patch.object(archive,'capture_records',side_effect=AssertionError('no live read')):
            with self.assertRaisesRegex(ValueError,'outside'):s.step()
        self.assertFalse(s.name(2).exists())

    def test_run_once_persists_actual_page_not_audit(self):
        s=self.new();before=self.cursor.read_bytes()
        with mock.patch.object(archive,'capture_records',return_value=[line(2),line(3)]),mock.patch.object(spool,'emit') as emit:
            spool.run(s,once=True,poll_seconds=10,duration_seconds=10,stop=threading.Event())
        self.assertEqual(['completion_spool_ready','completion_page_preserved'],[x.args[0]['event'] for x in emit.call_args_list])
        self.assertEqual(before,self.cursor.read_bytes())


    def test_continuous_windows_keep_lock_and_resume_exact_tail(self):
        s=self.new();before=self.cursor.read_bytes()
        clock=[0];stopped=threading.Event()
        class Stop:
            def is_set(self):return stopped.is_set()
            def wait(self,delay):
                clock[0]+=delay
                if clock[0]>=30:stopped.set()
        calls=[]
        def capture(anchor):
            calls.append(anchor)
            with self.assertRaisesRegex(ValueError,'already active'):
                with spool._spool_lock(s.root,s.prefix):pass
            i=len(calls)+1
            return [line(i),line(i+1)]
        with mock.patch.object(spool.time,'monotonic',side_effect=lambda:clock[0]),mock.patch.object(archive,'capture_records',side_effect=capture),mock.patch.object(spool,'emit') as emit:
            spool.run(s,once=False,poll_seconds=10,duration_seconds=10,stop=Stop(),continuous=True)
        self.assertEqual(calls,[cursor(2),cursor(3),cursor(4)])
        events=[x.args[0]['event'] for x in emit.call_args_list]
        self.assertEqual(events.count('completion_spool_ready'),1)
        self.assertEqual(events.count('completion_spool_window_reverified'),2)
        self.assertEqual(events.count('completion_page_preserved'),3)
        self.assertEqual(events[-1],'completion_spool_stopped')
        self.assertEqual(self.cursor.read_bytes(),before)
        self.assertEqual(self.new().restore()['total_events_audited'],2)
        self.assertEqual(s.sequence,3)

    def test_continuous_revalidation_refuses_changed_unpinned_tail(self):
        s=self.new();clock=[0]
        class Stop:
            def is_set(self):return False
            def wait(self,delay):
                clock[0]+=delay
                p=s.name(1)
                raw=json.loads(p.read_bytes())
                raw['captured_utc']='2026-12-11T03:01:00+00:00'
                p.write_text(json.dumps(raw))
        with mock.patch.object(spool.time,'monotonic',side_effect=lambda:clock[0]),mock.patch.object(archive,'capture_records',return_value=[line(2),line(3)]) as capture,mock.patch.object(spool,'emit'):
            with self.assertRaisesRegex(ValueError,'tail changed'):
                spool.run(s,once=False,poll_seconds=10,duration_seconds=10,stop=Stop(),continuous=True)
        self.assertEqual(capture.call_count,1)
        self.assertFalse(s.name(2).exists())

    def test_continuous_windows_do_not_raise_archive_bound(self):
        s=self.new(max_pages=1);clock=[0]
        class Stop:
            def is_set(self):return False
            def wait(self,delay):clock[0]+=delay
        with mock.patch.object(spool.time,'monotonic',side_effect=lambda:clock[0]),mock.patch.object(archive,'capture_records',return_value=[line(2),line(3)]) as capture,mock.patch.object(spool,'emit'):
            with self.assertRaisesRegex(ValueError,'page bound'):
                spool.run(s,once=False,poll_seconds=10,duration_seconds=10,stop=Stop(),continuous=True)
        self.assertEqual(capture.call_count,1)
        self.assertFalse(s.name(2).exists())

    def test_finite_window_still_stops_and_invalid_lifetime_refuses(self):
        s=self.new();clock=[0]
        class Stop:
            def is_set(self):return False
            def wait(self,delay):clock[0]+=delay
        with mock.patch.object(spool.time,'monotonic',side_effect=lambda:clock[0]),mock.patch.object(archive,'capture_records',return_value=[line(2)]) as capture,mock.patch.object(spool,'emit') as emit:
            spool.run(s,once=False,poll_seconds=10,duration_seconds=10,stop=Stop())
        self.assertEqual(capture.call_count,1)
        self.assertEqual(emit.call_args_list[-1].args[0]['event'],'completion_spool_stopped')
        with self.assertRaisesRegex(ValueError,'single capture'):
            spool.run(s,once=True,poll_seconds=10,duration_seconds=10,stop=Stop(),continuous=True)
        with self.assertRaisesRegex(ValueError,'bounded collector'):
            spool.run(s,once=False,poll_seconds=10,duration_seconds=21601,stop=Stop(),continuous=True)


if __name__=='__main__':unittest.main()
