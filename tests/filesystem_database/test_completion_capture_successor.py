"""Successor is read-only before exact terminal proof; no broker/live effects."""
from pathlib import Path
from unittest import TestCase,mock
import sys
import threading
from tempfile import TemporaryDirectory
import json
import hashlib
import test_completion_capture_spool as fixture

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import raspi_completion_capture_successor as successor


class CompletionSuccessorTests(TestCase):
    def config(self):
        return dict(predecessor=dict(id='job_'+'a'*24,booking_id='bk_'+'b'*32,
                   request_key='old-run',template_id='old-template',generation=1),
                   predecessor_end_at=100,predecessor_log='/private/old.log',
                   anchor_sequence=3,anchor_sha256='1'*64,cursor_file='/private/cursor.json',
                   seed_archive='/private/seed.json',seed_sha256='2'*64,
                   prefix='completion-spool-test',poll_seconds=10,window_seconds=120)

    def test_exact_terminal_state_and_identity(self):
        c=successor.checked_config(self.config())
        def rpc(op,args):
            if op=='job_status':
                return dict(c['predecessor'],state='finished',desired=0)
            return dict(id=c['predecessor']['booking_id'],end_at=100)
        self.assertTrue(successor.predecessor_state(c,rpc))
        c['predecessor_end_at']=101
        with self.assertRaisesRegex(ValueError,'identity'):
            successor.predecessor_state(c,rpc)

    def test_waiting_does_not_verify_or_start_capture(self):
        c=self.config();stop=threading.Event()
        class Stop:
            def is_set(self):return stop.is_set()
            def wait(self,n):stop.set()
        def rpc(op,args):
            if op=='job_status':return dict(c['predecessor'],state='running',desired=1)
            return dict(id=c['predecessor']['booking_id'],end_at=100)
        with mock.patch.object(successor,'emit') as emit:
            result=successor.wait_for_predecessor(c,None,Stop(),rpc=rpc,
                 native=mock.Mock(side_effect=AssertionError('no native scan before terminal')),
                 verify=mock.Mock(side_effect=AssertionError('no anchor read before terminal')),
                 clock=lambda:50)
        self.assertIsNone(result)
        self.assertEqual(emit.call_args.args[0]['event'],'completion_successor_waiting')

    def test_exact_terminal_anchor_required_before_transition(self):
        c=self.config();stop=threading.Event()
        def rpc(op,args):
            if op=='job_status':return dict(c['predecessor'],state='finished',desired=0)
            return dict(id=c['predecessor']['booking_id'],end_at=100)
        with self.assertRaisesRegex(ValueError,'native collector'):
            successor.wait_for_predecessor(c,None,stop,rpc=rpc,native=lambda:True)
        with self.assertRaisesRegex(ValueError,'anchor changed'):
            successor.wait_for_predecessor(c,None,stop,rpc=rpc,native=lambda:False,
                verify=mock.Mock(side_effect=ValueError('anchor changed')))
        anchor={'sequence':3,'archive_sha256':'1'*64,'watermark_cursor':'exact'}
        with mock.patch.object(successor,'emit'):
            self.assertEqual(successor.wait_for_predecessor(c,None,stop,rpc=rpc,native=lambda:False,
                verify=lambda *a:anchor),anchor)

    def test_unknown_lifecycle_and_expired_wait_fail_closed(self):
        c=self.config()
        def rpc(op,args):
            if op=='job_status':return dict(c['predecessor'],state='unknown',desired=1)
            return dict(id=c['predecessor']['booking_id'],end_at=100)
        with self.assertRaisesRegex(ValueError,'unverified'):
            successor.wait_for_predecessor(c,None,threading.Event(),rpc=rpc)
        def running(op,args):
            if op=='job_status':return dict(c['predecessor'],state='running',desired=1)
            return dict(id=c['predecessor']['booking_id'],end_at=100)
        with self.assertRaisesRegex(ValueError,'deadline'):
            successor.wait_for_predecessor(c,None,threading.Event(),rpc=running,clock=lambda:1001)

    def test_private_config_file_guard(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'config.json';p.write_text(json.dumps(self.config()))
            p.chmod(0o600)
            self.assertEqual(successor.checked_config(json.loads(successor.read_private(p,32768))),self.config())
            p.chmod(0o644)
            with self.assertRaisesRegex(ValueError,'unsafe'):
                successor.read_private(p,32768)

    def test_terminal_anchor_real_archive_and_later_extension(self):
        # Real archive parser, fsynced page writer, cursor and chain lock.
        f=fixture.CompletionSpoolTests(methodName='test_idle_writes_no_page_and_does_not_advance_audit')
        f.setUp()
        self.addCleanup(f.doCleanups)
        s=f.new();s.restore()
        first=f.step(s,[fixture.line(2),fixture.line(3)])
        second=f.step(s,[fixture.line(3),fixture.line(4)])
        log=f.root/'predecessor.log'
        z={'event':'completion_spool_stopped','sequence':2,
           'archive_sha256':second['archive_sha256'],'watermark_cursor':fixture.cursor(4)}
        log.write_text(json.dumps(z)+'\n');log.chmod(0o600)
        c=self.config()
        c.update(anchor_sequence=1,anchor_sha256=first['archive_sha256'],predecessor_log=str(log))
        before=f.cursor.read_bytes()
        self.assertEqual(successor.terminal_anchor(c,s)['sequence'],2)
        f.step(s,[fixture.line(4),fixture.line(5)])
        self.assertEqual(successor.terminal_anchor(c,s)['sequence'],2)
        self.assertEqual(s.sequence,3)
        self.assertEqual(f.cursor.read_bytes(),before)
        z['watermark_cursor']=fixture.cursor(9)
        log.write_text(json.dumps(z)+'\n')
        with self.assertRaisesRegex(ValueError,'cursor mismatch'):
            successor.terminal_anchor(c,s)
        z['watermark_cursor']=fixture.cursor(4)
        z['event']='completion_spool_poll_ok'
        log.write_text(json.dumps(z)+'\n')
        with self.assertRaisesRegex(ValueError,'graceful terminal'):
            successor.terminal_anchor(c,s)
        c['anchor_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'pinned archive changed'):
            successor.terminal_anchor(c,s)
