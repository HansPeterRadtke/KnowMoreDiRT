"""Regression tests for the pinned spool audit driver, using disposable inputs."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import raspi_audit_completion_spool as driver
import raspi_incremental_summary_integrity as audit
from file_system_catalog import completion_journal_archive as archive


def line(i):
    return json.dumps({'__CURSOR': f's=deadbeef;i={i:05x};t={i:08x}',
        '__REALTIME_TIMESTAMP': str(1796950000000000 + i * 1000000),
        '_SYSTEMD_UNIT': archive.SOURCE_UNITS[0],
        'MESSAGE': archive.PREFIX + '2026-12-11T03:00:00+00:00 papers/%03d.pdf' % i}) + '\n'


def cursor(i):
    return json.loads(line(i))['__CURSOR']


class AuditSpoolTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.root.chmod(0o700)
        self.cur = self.root / 'cursor.json'
        seed = self.root / 'seed.json'
        self.seed_sha = archive.publish_observed_archive(seed, anchor=cursor(1), records=[line(1),line(2)])
        self.pins = [(seed,self.seed_sha)]
        self.page(3, [2,3,4])
        self.page(4, [4,5,6])
        prior = self.root / 'prior.json'
        prior.write_text(json.dumps({'schema':audit.REPORT_SCHEMA, 'last_event_cursor':cursor(2),
           'cursor_advanced':True, 'all_selected_originals_verified':True}))
        prior.chmod(0o600)
        self.cur.write_text(json.dumps({'schema':audit.CURSOR_SCHEMA, 'project':audit.PROJECT,
           'last_successful_event_cursor':cursor(2),'last_successful_audit_file':str(prior),
           'last_successful_original_receipt_sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),
           'total_events_audited':72}))
        self.cur.chmod(0o600)
        self.args = SimpleNamespace(cursor_file=self.cur,max_events=3,batch_size=2,
           max_original_mib=64,check_only=False,source_map=self.root/'source.sqlite3',
           native_db=self.root/'native.sqlite3', original_root=self.root/'publisher',
           derived_root=self.root/'derived',completed_ledger=self.root/'ledger.json')
        for p in (self.args.source_map,self.args.native_db):
            with sqlite3.connect(p) as c:
                c.execute('CREATE TABLE fixture(x)')
        p=mock.patch.object(audit,'ledger_receipts',return_value=({},'a'*64))
        p.start(); self.addCleanup(p.stop)
        self.checked=[]
        def check(**kw):
            self.checked.append(kw['original_path'])
            return {'original_path':kw['original_path'],'current_native_summary_nodes_fully_verified':3}
        p=mock.patch.object(audit,'audit_current_source_tree',side_effect=check)
        self.check=p.start();self.addCleanup(p.stop)

    def page(self, name, ns):
        p=self.root/f'page-{name}.json'
        seq=len(self.pins)
        chain={'schema':archive.CHAIN_SCHEMA,'sequence':seq,'seed_archive_sha256':self.seed_sha,
               'previous_archive_sha256':self.pins[-1][1]}
        h=archive.publish_observed_archive(p,anchor=cursor(ns[0]),records=[line(i) for i in ns],chain=chain)
        self.pins.append((p,h))

    def test_bounded_cross_page_resume_without_repeating_events(self):
        x=driver.audit_spool(self.args,self.pins)
        self.assertEqual((72,75,1),(x['start_events'],x['end_events'],x['pending_in_pinned_chain']))
        self.assertEqual([2,1],[r['events'] for r in x['receipts']])
        y=driver.audit_spool(self.args,self.pins)
        self.assertEqual((75,76,0),(y['start_events'],y['end_events'],y['pending_in_pinned_chain']))
        self.assertEqual([f'papers/{i:03d}.pdf' for i in (3,4,5,6)],self.checked)
        before=self.cur.read_bytes()
        z=driver.audit_spool(self.args,self.pins)
        self.assertEqual([],z['receipts']);self.assertEqual(0,z['new_events_verified'])
        self.assertEqual(before,self.cur.read_bytes())

    def test_check_only_preserves_cursor_and_does_not_audit(self):
        self.args.check_only=True
        before=self.cur.read_bytes()
        x=driver.audit_spool(self.args,self.pins)
        self.assertEqual(4,x['pending_in_pinned_chain'])
        self.assertEqual([],self.checked);self.assertEqual([],x['receipts'])
        self.assertEqual(before,self.cur.read_bytes())

    def test_bad_later_pin_refuses_before_any_first_page_effect(self):
        before=self.cur.read_bytes()
        pins=self.pins[:-1]+[(self.pins[-1][0],'0'*64)]
        with self.assertRaises(ValueError):driver.audit_spool(self.args,pins)
        self.assertEqual(before,self.cur.read_bytes());self.assertEqual([],self.checked)

    def test_missing_page_and_duplicate_refuse_before_audit(self):
        for pins in ([self.pins[0],self.pins[2]],self.pins+[self.pins[-1]]):
            with self.assertRaises(ValueError):driver.audit_spool(self.args,pins)
        self.assertEqual([],self.checked)

    def test_uncommitted_receipt_refuses_replay(self):
        before=self.cur.read_bytes()
        with mock.patch.object(audit,'save_cursor_atomically',side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):driver.audit_spool(self.args,self.pins)
        self.assertEqual(before,self.cur.read_bytes())
        self.assertEqual(2,len(self.checked))
        files=list(self.root.glob('spool-audit-*.json'))
        self.assertEqual(1,len(files));raw=files[0].read_bytes()
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.assertEqual(raw,files[0].read_bytes());self.assertEqual(2,len(self.checked))

    def test_existing_pending_cursor_and_failed_source_refuse(self):
        pending=self.cur.with_name('.'+self.cur.name+'.pending-owned')
        pending.write_text('uncertain')
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.assertEqual([],self.checked)
        pending.unlink()
        self.check.side_effect=ValueError('not verified')
        with self.assertRaises(SystemExit):driver.audit_spool(self.args,self.pins)
        self.assertEqual(72,json.loads(self.cur.read_text())['total_events_audited'])
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)

    def size_refusal(self):
        self.args.max_events = self.args.batch_size = 2
        self.args.max_original_mib = 1
        (self.args.original_root/'papers').mkdir(parents=True)
        self.args.derived_root.mkdir()
        original = self.args.original_root/'papers/003.pdf'
        with original.open('wb') as f:
            f.truncate(1536*1024)
        (self.args.derived_root/'003.txt').write_text('fixture')
        with sqlite3.connect(self.args.source_map) as c:
            c.execute('CREATE TABLE originals (source_path, original_bytes, derived_path, status)')
            c.execute('INSERT INTO originals VALUES (?,?,?,?)',
                ('papers/003.pdf', original.stat().st_size, '003.txt', 'complete'))
        def bounded(**kw):
            self.checked.append(kw['original_path'])
            if kw['original_path']=='papers/003.pdf' and kw['max_original_bytes'] < original.stat().st_size:
                raise ValueError('original or derivative exceeds independent byte audit limit')
            return {'original_path':kw['original_path'], 'current_native_summary_nodes_fully_verified':3}
        self.check.side_effect = bounded
        with self.assertRaises(SystemExit):
            driver.audit_spool(self.args,self.pins)
        failed, = self.root.glob('spool-audit-*.json')
        raw = failed.read_bytes()
        self.assertFalse(json.loads(raw)['cursor_advanced'])
        self.assertEqual(72,json.loads(self.cur.read_text())['total_events_audited'])
        self.args.reconcile_size_refusal_sha256 = hashlib.sha256(raw).hexdigest()
        self.args.previous_max_original_mib = 1
        self.args.max_original_mib = 2
        return failed, raw

    def test_known_size_refusal_distinct_bounded_verification(self):
        failed, raw = self.size_refusal()
        x=driver.audit_spool(self.args,self.pins)
        self.assertEqual((72,74,2),(x['start_events'],x['end_events'],x['pending_in_pinned_chain']))
        self.assertEqual(raw,failed.read_bytes())
        successor=Path(x['receipts'][0]['path'])
        self.assertNotEqual(failed,successor)
        z=json.loads(successor.read_text())
        self.assertEqual(hashlib.sha256(raw).hexdigest(),z['reconciled_size_refusal']['failed_receipt_sha256'])
        self.assertEqual(2,z['max_original_mib'])
        self.assertEqual(['papers/003.pdf','papers/004.pdf']*2,self.checked)
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.args.reconcile_size_refusal_sha256=None
        self.args.previous_max_original_mib=None
        self.assertEqual(76,driver.audit_spool(self.args,self.pins)['end_events'])

    def test_wrong_pin_same_bound_and_other_failure_refused(self):
        failed, raw = self.size_refusal()
        good=self.args.reconcile_size_refusal_sha256
        self.args.reconcile_size_refusal_sha256='0'*64
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.args.reconcile_size_refusal_sha256=good
        self.args.max_original_mib=1
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.args.max_original_mib=2
        z=json.loads(raw);z['checks'][0]['reason']='ValueError: different source revision'
        failed.write_text(json.dumps(z))
        self.args.reconcile_size_refusal_sha256=hashlib.sha256(failed.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.assertEqual(2,len(self.checked))
        self.assertEqual(72,json.loads(self.cur.read_text())['total_events_audited'])

    def test_reconciled_receipt_interruption_never_retried(self):
        failed, raw=self.size_refusal()
        with mock.patch.object(audit,'save_cursor_atomically',side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):driver.audit_spool(self.args,self.pins)
        self.assertEqual(raw,failed.read_bytes())
        self.assertEqual(72,json.loads(self.cur.read_text())['total_events_audited'])
        self.assertEqual(4,len(self.checked))
        self.args.max_original_mib=3
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.assertEqual(4,len(self.checked))

    def test_uncertain_success_and_pending_transaction_not_reconciled(self):
        failed, raw=self.size_refusal()
        z=json.loads(raw);z['cursor_advanced']=True;z['all_selected_originals_verified']=True
        failed.write_text(json.dumps(z))
        self.args.reconcile_size_refusal_sha256=hashlib.sha256(failed.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        failed.write_bytes(raw)
        self.args.reconcile_size_refusal_sha256=hashlib.sha256(raw).hexdigest()
        pending=self.cur.with_name('.'+self.cur.name+'.pending-owned')
        pending.write_text('uncertain')
        with self.assertRaises(ValueError):driver.audit_spool(self.args,self.pins)
        self.assertEqual(2,len(self.checked))

    def test_private_pin_manifest(self):
        manifest=self.root/'pins.json'
        manifest.write_text(json.dumps([{'path':str(p),'sha256':h} for p,h in self.pins]))
        manifest.chmod(0o600)
        self.assertEqual(self.pins,driver.read_pins(manifest))
        manifest.chmod(0o644)
        with self.assertRaises(ValueError):driver.read_pins(manifest)


if __name__=='__main__':unittest.main()
