"""Private synthetic rollover fixtures; no journal, broker or native DB access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import sys
import unittest
from unittest import mock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
import raspi_completion_capture_spool as spool
import raspi_audit_completion_spool as audit
import raspi_prepare_completion_spool_rollover as rollover
from file_system_catalog import completion_journal_archive as archive


def line(i):
    return json.dumps({'__CURSOR': cursor(i),
        '__REALTIME_TIMESTAMP': '1796950000000000',
        '_SYSTEMD_UNIT': archive.SOURCE_UNITS[0],
        'MESSAGE': archive.PREFIX+'2026-12-11T03:00:00+00:00 '+f'papers/{i:03}.pdf'})+'\n'


def cursor(i):
    return f's=deadbeef;i={i:05x};t={i:08x}'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, obj):
    path.write_text(json.dumps(obj))
    path.chmod(0o600)


class RolloverTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = self.root/'completion-epoch-old'
        self.old.mkdir(mode=0o700)
        self.seed = self.old/'seed.json'
        self.cursor = self.old/'cursor.json'
        self.seed_sha = archive.publish_observed_archive(
            self.seed, anchor=cursor(1), records=[line(1),line(2)])
        self.set_cursor(self.old, 2)
        patch = mock.patch.object(spool.os, 'statvfs',
             return_value=SimpleNamespace(f_bavail=2**24, f_frsize=4096))
        patch.start()
        self.addCleanup(patch.stop)
        s = self.collector(self.old, self.seed, self.seed_sha, 'completion-spool-old')
        s.restore()
        self.step(s, [2,3])
        self.page = s.name(1)
        self.set_cursor(self.old, 3, self.page)
        self.p = {'id':'job_'+'1'*24, 'booking_id':'bk_'+'2'*32,
                  'request_key':'fixture-request', 'template_id':'fixture-template',
                  'generation':1}
        self.config = self.make_config(self.old, self.seed, self.page, 'completion-epoch-next')
        self.next = Path(self.config['next_epoch_directory'])

    def set_cursor(self, directory, n, page=None):
        receipt = directory/f'audit-{n}.json'
        proof = {} if page is None else {'archive_path': str(page),
            'archive_sha256': sha(page), 'selected_event_cursors':[cursor(n)]}
        put(receipt, {'schema':audit.REPORT_SCHEMA, 'project':archive.PROJECT,
            'last_event_cursor':cursor(n), 'cursor_advanced':True,
            'all_selected_originals_verified':True, 'completion_archive_proof':proof})
        put(directory/'cursor.json', {'schema':'kmd.private_read_only_completed_original_journal_cursor.v1',
            'project':archive.PROJECT, 'last_successful_event_cursor':cursor(n),
            'last_successful_audit_file':str(receipt),
            'last_successful_original_receipt_sha256':sha(receipt), 'total_events_audited':n})

    def make_config(self, old, seed, page, name):
        pins = old/'pins.json'
        put(pins, [{'path':str(x),'sha256':sha(x)} for x in (seed,page)])
        return {'predecessor':self.p, 'predecessor_end_at':None,
                'old_cursor_file':str(old/'cursor.json'), 'old_cursor_sha256':sha(old/'cursor.json'),
                'pinned_archives_json':str(pins), 'pinned_archives_sha256':sha(pins),
                'next_epoch_directory':str(self.root/name)}

    def rpc(self, op, args):
        if op == 'job_status':
            self.assertEqual(args,{'job_id':self.p['id']})
            return {**self.p, 'state':'finished', 'desired':0}
        self.assertEqual(op,'get')
        self.assertEqual(args,{'booking_id':self.p['booking_id']})
        return {'id':self.p['booking_id'],'project':archive.PROJECT,
                'state':'released','desired':0,'end_at':None}

    def prepare(self, config=None, **kw):
        return rollover.prepare_rollover(config or self.config,
            rpc=kw.get('rpc',self.rpc),native=kw.get('native',lambda:False))

    def collector(self, root, seed, digest, prefix='completion-spool-rollover'):
        return spool.Spool(cursor_file=root/'cursor.json',seed_archive=seed,
                           seed_sha256=digest,prefix=prefix)

    def step(self, s, numbers):
        with mock.patch.object(archive,'capture_records',return_value=[line(i) for i in numbers]):
            return s.step()

    def next_collector(self, ready):
        return self.collector(Path(ready['cursor_file']).parent,
                              Path(ready['seed_archive']),ready['seed_sha256'])

    def test_exact_terminal_rollover_and_restart_fence(self):
        before = {p:sha(p) for p in self.old.iterdir() if p.is_file()}
        ready = self.prepare()
        self.assertEqual(ready['verified_audited_events_unchanged'],3)
        self.assertEqual(ready['prior_cursor_hashes'],3)
        self.assertTrue((self.next/'rollover-ready.json').is_file())
        self.assertTrue(all(sha(p)==h for p,h in before.items()))
        s = self.next_collector(ready)
        self.assertEqual(s.restore()['total_events_audited'],3)
        with self.assertRaisesRegex(ValueError,'replayed'):
            self.step(s,[3,1])
        self.assertFalse(s.name(1).exists())
        self.step(s,[3,4])
        t = self.next_collector(ready)
        self.assertEqual(t.restore()['total_events_audited'],3)
        with self.assertRaisesRegex(ValueError,'replayed'):
            self.step(t,[4,1])
        self.assertFalse(t.name(2).exists())
        self.set_cursor(self.next,4,t.name(1))
        self.assertEqual(t.restore()['total_events_audited'],4)
        second = self.make_config(self.next,Path(ready['seed_archive']),t.name(1),'completion-epoch-third')
        next_ready = self.prepare(second)
        u = self.next_collector(next_ready)
        self.assertEqual(u.restore()['total_events_audited'],4)
        self.assertEqual(next_ready['prior_cursor_hashes'],4)
        with self.assertRaisesRegex(ValueError,'replayed'):
            self.step(u,[4,1])
        self.step(u,[4,5])
        self.assertTrue(u.name(1).exists())

    def test_independent_auditor_rejects_replayed_page(self):
        ready = self.prepare()
        s = self.next_collector(ready)
        s.restore()
        seed = Path(ready['seed_archive'])
        h = archive.publish_observed_archive(s.name(1),anchor=cursor(3),
            records=[line(3),line(1)],chain=s.chain(1,ready['seed_sha256']))
        pins = [(seed,ready['seed_sha256']),(s.name(1),h)]
        with self.assertRaisesRegex(ValueError,'duplicate'):
            audit.verify_chain(s.cursor_file,pins)
        with self.assertRaisesRegex(ValueError,'replayed'):
            self.next_collector(ready).restore()

    def test_copied_seed_not_audit_page_and_count_fence(self):
        ready = self.prepare()
        s = self.next_collector(ready)
        s.restore()
        seed=Path(ready['seed_archive'])
        with self.assertRaisesRegex(ValueError,'copied prior evidence'):
            archive.read_archive(seed,expected_sha256=ready['seed_sha256'],
                                 previous_cursor=cursor(2),limit=1)
        self.step(s,[3,4])
        pins=[(seed,ready['seed_sha256']),(s.name(1),sha(s.name(1)))]
        a=SimpleNamespace(cursor_file=s.cursor_file, max_events=12,batch_size=2,
                          max_original_mib=128,check_only=True)
        result=audit.audit_spool(a,pins)
        self.assertEqual(result['start_events'],3)
        self.assertEqual(result['pending_in_pinned_chain'],1)
        state=json.loads(s.cursor_file.read_bytes())
        state['total_events_audited']=4
        put(s.cursor_file,state)
        with self.assertRaisesRegex(ValueError,'audit count'):
            s.restore()
        with self.assertRaisesRegex(ValueError,'audit count'):
            audit.audit_spool(a,pins)

    def test_fence_tampering_refused(self):
        ready=self.prepare()
        fence=self.next/archive.ROLLOVER_FENCE_FILENAME
        fence.write_bytes(fence.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'fence digest'):
            self.next_collector(ready).restore()
        with self.assertRaisesRegex(ValueError,'fence digest'):
            audit.verify_chain(self.next/'cursor.json',
                               [(Path(ready['seed_archive']),ready['seed_sha256'])])

    def test_active_predecessor_and_native_collector_refused(self):
        def active(op,args):
            r=self.rpc(op,args)
            if op=='job_status':
                r['state']='running'
            return r
        with self.assertRaisesRegex(ValueError,'terminal predecessor'):
            self.prepare(rpc=active)
        with self.assertRaisesRegex(ValueError,'collector still exists'):
            self.prepare(native=lambda:True)
        self.assertFalse(self.next.exists())

    def test_unrepresented_page_and_changed_pin_refused(self):
        extra=self.old/'completion-spool-other-000001.json'
        put(extra,{})
        with self.assertRaisesRegex(ValueError,'unrepresented'):
            self.prepare()
        extra.unlink()
        self.config['pinned_archives_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'evidence changed'):
            self.prepare()
        self.assertFalse(self.next.exists())

    def test_unproven_predecessor_tail_refused(self):
        self.set_cursor(self.old,3)
        self.config['old_cursor_sha256']=sha(self.cursor)
        with self.assertRaisesRegex(ValueError,'does not prove'):
            self.prepare()
        self.assertFalse(self.next.exists())

    def test_behind_cursor_and_pending_transaction_refused(self):
        self.set_cursor(self.old,2)
        self.config['old_cursor_sha256']=sha(self.cursor)
        with self.assertRaisesRegex(ValueError,'not reached'):
            self.prepare()
        put(self.old/'.cursor.json.pending-owned',{})
        with self.assertRaisesRegex(ValueError,'uncertain prior audit'):
            self.prepare()
        self.assertFalse(self.next.exists())
