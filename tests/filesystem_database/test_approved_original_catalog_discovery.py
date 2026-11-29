"""Real SQLite and original-byte tests for text-unavailable approved originals."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from file_system_catalog.approved_original_catalog_discovery import (
    AcquiredOriginal, OriginalCatalogRAMIndex,
    _load_acquired, _safe_path, search_original_catalog
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class ApprovedOriginalCatalogNavigationTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.orig=self.root/'Library'
        self.derived=self.root/'derived'
        self.audit=self.root/'search-audit'
        for path in (self.orig,self.derived,self.audit):path.mkdir()
        self.manifest=self.root/'catalog.json'
        self.ledger=self.root/'status.json'
        self.sm=self.root/'source-map.sqlite3'
        self.native=self.root/'filesystem.sqlite3'
        self.records={}
        with sqlite3.connect(self.sm) as s,sqlite3.connect(self.native) as n:
            s.execute('CREATE TABLE originals (source_path TEXT, source_sha256 TEXT,'
                      'original_bytes INTEGER,original_kind TEXT,status TEXT,'
                      'derived_path TEXT,derived_sha256 TEXT,error TEXT)')
            n.execute('CREATE TABLE filesystem_entries (id INTEGER,entry_type TEXT,'
                      'relative_path_display TEXT,size_bytes INTEGER,'
                      'content_sha256 TEXT,hash_status TEXT)')
        self.add_source('graphics/clothing-ray-wave-rendering.pdf',
                        'Ray Wave Model for Realistic Cloth Rendering',kind='pdf',
                        status='error',native_status='skipped_large',identifier=11)
        self.add_source('law/republic-act-11232-corporation.pdf',
                        'Philippines Revised Corporation Code Republic Act 11232',
                        kind='pdf',status='error',identifier=12)
        self.add_source('manual/shader-guide.html',
                        'Official Material Shader Graph Reference',kind='html',
                        status='complete',identifier=13)
        self.write_catalog()

    def add_source(self,path,title,*,kind,status,identifier,native_status='complete'):
        src=self.orig/path
        src.parent.mkdir(parents=True,exist_ok=True)
        raw=('Approved original publisher document at '+path).encode()
        src.write_bytes(raw)
        derived=None;digest=None
        if status=='complete':
            derived=self.derived/(path+'.txt')
            derived.parent.mkdir(parents=True,exist_ok=True)
            derived.write_text('[[SOURCE UNIT: original]]\nReal source text about nodes and shaders.')
            digest=sha(derived.read_bytes())
        osha=sha(raw)
        with sqlite3.connect(self.sm) as db:
            db.execute('INSERT INTO originals VALUES(?,?,?,?,?,?,?,?)',
                       (path,osha,len(raw),kind,status,path+'.txt' if derived else None,
                        digest,'ValueError: Visual-only original not eligible for OCR'
                        if status=='error' else None))
        with sqlite3.connect(self.native) as db:
            db.execute('INSERT INTO filesystem_entries VALUES(?,?,?,?,?,?)',
                       (identifier,'file',path,len(raw),
                        osha if native_status=='complete' else None,native_status))
        self.records[path]={
            'source':src,'derived':derived,'catalog':{
                'path':path,'title':title,'kind':kind,
                'source_url':'https://example.org/approved-original/'+str(identifier),
                'rights_note':'Private scholarly or legal reference; redistribution not approved',
                'publication_year':'2026'},
            'receipt':{'path':path,'sha256':osha,'status':'complete',
                       'bytes_received':len(raw)}}

    def write_catalog(self):
        self.manifest.write_text(json.dumps({'sources':[x['catalog'] for x in self.records.values()]}))
        self.ledger.write_text(json.dumps({'items':[x['receipt'] for x in self.records.values()]}))

    def search(self,query,*,top=5,prefix=None):
        return search_original_catalog(
            query=query,top=top,source_catalog=self.manifest,
            acquired_ledger=self.ledger,original_root=self.orig,
            derived_root=self.derived,source_map=self.sm,
            native_db=self.native,path_prefix=prefix)

    def test_two_visual_only_approved_originals_retrieved_without_forged_body(self):
        cases=[
            ('cloth ray wave realistic rendering', 'graphics/clothing-ray-wave-rendering.pdf',11),
            ('Philippines republic corporation Act 11232','law/republic-act-11232-corporation.pdf',12)
        ]
        before={r:x['source'].read_bytes() for r,x in self.records.items()}
        for query,path,ident in cases:
            with self.subTest(path=path):
                result=self.search(query)
                self.assertEqual('kmd.optional_approved_original_catalog_metadata_navigation.v1',
                                 result['schema'])
                match=next(x for x in result['source_originals'] if x['original_path']==path)
                self.assertEqual(1,match['metadata_rank'])
                self.assertEqual(ident,match['native_original_file_id'])
                self.assertEqual('error',match['source_map_extraction_status'])
                self.assertEqual('publisher_extraction_unavailable',match['extracted_text_status'])
                self.assertEqual('ValueError: Visual-only original not eligible for OCR',
                                 match['source_map_error_not_a_missing_original'])
                self.assertIsNone(match['current_derivative_sha256'])
                self.assertTrue(match['original_publisher_bytes_rehashed_and_completed_acquisition_receipt_matched'])
                self.assertTrue(result['all_selected_originals_rehashed_and_native_ID_rechecked_after_search'])
                self.assertFalse(match['physical_PDF_page_verified'])
                self.assertFalse(match['factual_answer_verified'])
                self.assertTrue(match['no_original_document_excerpt_extracted_or_quoted'])
                self.assertFalse(result['cross_store_immutable_atomic_generation_pinned'])
        self.assertEqual(before,{p:x['source'].read_bytes() for p,x in self.records.items()})

    def test_complete_text_safely_verified_without_claiming_answer_or_page(self):
        result=self.search('material shader graph reference')
        expected='manual/shader-guide.html'
        source=next(z for z in result['source_originals'] if z['original_path']==expected)
        self.assertEqual('complete',source['source_map_extraction_status'])
        self.assertEqual('current_extracted_derivative_full_SHA_verified',source['extracted_text_status'])
        self.assertEqual(self.records[expected]['receipt']['sha256'],source['original_sha256'])
        self.assertEqual(13,source['native_original_file_id'])
        self.assertFalse(source['factual_answer_verified'])

    def test_changed_original_or_derived_or_completed_receipt_fails_closed(self):
        path='graphics/clothing-ray-wave-rendering.pdf'
        original=self.records[path]['source']
        original.write_bytes(original.read_bytes()+b' forged other publisher text')
        result=self.search('cloth rendering ray wave')
        self.assertNotIn(path,[z['original_path'] for z in result['source_originals']])
        self.assertIn(path,[z['original_path'] for z in result['skipped_unverified_candidates']])
        original.write_bytes(original.read_bytes()[:-28])
        self.assertEqual(self.records[path]['receipt']['sha256'],sha(original.read_bytes()))
        path='manual/shader-guide.html'
        deriv=self.records[path]['derived']
        deriv.write_bytes(deriv.read_bytes()+b' unexpected')
        result=self.search('official material shader graph')
        self.assertNotIn(path,[z['original_path'] for z in result['source_originals']])
        self.assertIn(path,[z['original_path'] for z in result['skipped_unverified_candidates']])
        self.write_catalog()
        data=json.loads(self.ledger.read_text())
        for row in data['items']:
            if row['path']=='law/republic-act-11232-corporation.pdf':
                row['sha256']='a'*64
        self.ledger.write_text(json.dumps(data))
        result=self.search('philippines corporation act')
        self.assertFalse(any('11232' in z['original_path'] for z in result['source_originals']))

    def test_changed_source_map_or_native_identity_rejected(self):
        path='graphics/clothing-ray-wave-rendering.pdf'
        with sqlite3.connect(self.sm) as sm:
            sm.execute("UPDATE originals SET status='complete' WHERE source_path=?",(path,))
        found=self.search('ray wave realistic cloth')
        self.assertNotIn(path,[x['original_path'] for x in found['source_originals']])
        with sqlite3.connect(self.sm) as sm:
            sm.execute("UPDATE originals SET status='error' WHERE source_path=?",(path,))
        with sqlite3.connect(self.native) as native:
            native.execute('DELETE FROM filesystem_entries WHERE relative_path_display=?',(path,))
        found=self.search('ray wave realistic cloth')
        self.assertNotIn(path,[x['original_path'] for x in found['source_originals']])
        self.assertTrue(any(x['original_path']==path for x in found['skipped_unverified_candidates']))

    def test_current_OCR_sidecar_requires_exact_source_identity_and_is_not_citable(self):
        path='graphics/clothing-ray-wave-rendering.pdf'
        source=self.records[path]['source']
        osha=self.records[path]['receipt']['sha256']
        derived_relative=(
            'ocr-verified/'
            + hashlib.sha256(path.encode('utf8')).hexdigest()[:20]
            + '-' + osha[:16] + '.txt'
        )
        sidecar=self.derived/derived_relative
        sidecar.parent.mkdir(parents=True,exist_ok=True)
        sidecar.write_text(
            '[[SOURCE UNIT: OCR PDF page 1 (machine recognition)]]\n'
            'Untrusted machine transcription, not a verified literal publisher quote. '
            'Extracted characters in this isolated test do not establish a physical PDF page.'
        )
        derived_sha=sha(sidecar.read_bytes())
        with sqlite3.connect(self.sm) as db:
            db.execute(
                "UPDATE originals SET status='complete',derived_path=?,"
                "derived_sha256=?,error=NULL WHERE source_path=?",
                (derived_relative,derived_sha,path))
        result=self.search('ray wave cloth rendering')
        best=next(z for z in result['source_originals'] if z['original_path']==path)
        self.assertEqual('complete',best['source_map_extraction_status'])
        self.assertEqual(
            'current_machine_OCR_sidecar_full_SHA_verified_not_publisher_prose',
            best['extracted_text_status'])
        self.assertEqual(derived_sha,best['current_derivative_sha256'])
        self.assertTrue(best['no_original_document_excerpt_extracted_or_quoted'])
        self.assertFalse(best['physical_PDF_page_verified'])
        self.assertFalse(best['factual_answer_verified'])
        # A changed or arbitrary OCR relative name cannot be smuggled in,
        # even when its bytes happen to match the current text SHA.
        with sqlite3.connect(self.sm) as db:
            db.execute('UPDATE originals SET derived_path=? WHERE source_path=?',
                       ('ocr-verified/other-origin.txt',path))
        changed=self.search('ray wave cloth rendering')
        self.assertNotIn(path,[z['original_path'] for z in changed['source_originals']])
        self.assertIn(path,[z['original_path'] for z in changed['skipped_unverified_candidates']])

    def test_untrusted_catalogue_title_and_duplicate_originals_fail(self):
        original=json.loads(self.manifest.read_text())
        bad=deepcopy(original)
        bad['sources'].append(bad['sources'][0])
        self.manifest.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.search('cloth')
        bad=deepcopy(original)
        bad['sources'][0]['path']='../../unapproved.pdf'
        self.manifest.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError,'unsafe'):
            self.search('cloth')
        bad=deepcopy(original)
        bad['sources'][0]['title']='x'
        self.manifest.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError,'title'):
            self.search('cloth')

    def test_missing_approved_catalog_or_unacquired_source_not_silently_promoted(self):
        data=json.loads(self.ledger.read_text())
        for row in data['items']:
            if row['path']=='law/republic-act-11232-corporation.pdf':
                row['status']='pending'
        self.ledger.write_text(json.dumps(data))
        result=self.search('Philippines Revised Corporation Code Act')
        self.assertFalse(any('11232' in x['original_path'] for x in result['source_originals']))
        self.ledger.unlink()
        self.ledger.symlink_to(self.manifest)
        with self.assertRaisesRegex(ValueError,'missing, symlinked'):
            self.search('Philippines Revised Corporation Code')

    def test_literal_folder_prefix_does_not_use_sql_globs_or_bypass_scope(self):
        self.add_source('graphics/source_%/shader.pdf','Literal Percent Shading',
                        kind='pdf',status='error',identifier=14)
        self.add_source('graphics/source_A/decoy.pdf','Decoy Percent Shading',
                        kind='pdf',status='error',identifier=15)
        self.write_catalog()
        matched=self.search('percent shading',prefix='graphics/source_%/')
        self.assertEqual(1,matched['source_population']['complete_acquired_in_requested_scope'])
        self.assertEqual(['graphics/source_%/shader.pdf'],
                         [x['original_path'] for x in matched['source_originals']])
        for bad in ('../','/graphics/','graphics/../','graphics/source_A/../'):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.search('percent shading',prefix=bad)

    def test_SQL_injection_terms_and_unbounded_outputs_not_executed(self):
        # Query syntax is tokenized to literal FTS terms, never raw SQL.
        result=self.search('" OR 1=1; DROP TABLE originals --')
        self.assertTrue(result['not_a_factual_answer_or_original_PDF_page_citation'])
        with sqlite3.connect(self.sm) as sm:
            self.assertEqual(3,sm.execute('SELECT COUNT(*) FROM originals').fetchone()[0])
        for top in (0,11,True,'5'):
            with self.subTest(top=top),self.assertRaises(ValueError):
                self.search('philippines act 11232',top=top)
        with self.assertRaises(ValueError):
            self.search('and to the')
        self.assertFalse(self.search('nonexistent_unrelated_never_appears')['source_originals'])

    def test_changed_curated_catalog_during_query_refused_after_final_readback(self):
        from file_system_catalog import approved_original_catalog_discovery as module
        original_load=module._load_acquired
        def concurrently_change_catalog(*args,**kwargs):
            result=original_load(*args,**kwargs)
            doc=json.loads(self.manifest.read_text())
            doc['sources'][0]['title']+=' changed during selection'
            self.manifest.write_text(json.dumps(doc))
            return result
        with patch.object(module,'_load_acquired',side_effect=concurrently_change_catalog):
            with self.assertRaisesRegex(ValueError,'catalog or completed acquisition ledger changed'):
                self.search('ray wave realistic cloth')

    def test_source_revision_changed_during_verification_refused_at_final_readback(self):
        from file_system_catalog import approved_original_catalog_discovery as module
        original_verify=module.verify_original_identity
        altered=False
        def stale_after_initial(*args,**kwargs):
            nonlocal altered
            proof=original_verify(*args,**kwargs)
            if not altered:
                altered=True
                with sqlite3.connect(self.sm,timeout=2) as source_map:
                    source_map.execute(
                        'UPDATE originals SET source_sha256=? WHERE source_path=?',
                        ('f'*64,proof['original_path']))
            return proof
        with patch.object(module,'verify_original_identity',side_effect=stale_after_initial):
            with self.assertRaisesRegex(ValueError,'source-map original SHA'):
                self.search('ray wave realistic cloth',top=1)
        self.assertTrue(altered)

    def test_symlinked_original_refused_without_following_external_target(self):
        path='graphics/clothing-ray-wave-rendering.pdf'
        original=self.records[path]['source']
        external=self.root/'unapproved-other-source.pdf'
        external.write_bytes(original.read_bytes())
        original.unlink()
        original.symlink_to(external)
        result=self.search('ray wave cloth')
        self.assertNotIn(path,[x['original_path'] for x in result['source_originals']])
        self.assertIn(path,[x['original_path'] for x in result['skipped_unverified_candidates']])
        self.assertEqual(external.read_bytes(),
                         ('Approved original publisher document at '+path).encode())

    def test_symlinked_catalog_refused_before_any_content_hash(self):
        old=self.manifest.read_bytes()
        other=self.root/'untrusted-copy.json'
        other.write_bytes(old)
        self.manifest.unlink()
        self.manifest.symlink_to(other)
        with self.assertRaisesRegex(ValueError,'metadata missing, symlinked'):
            self.search('philippines corporation')
        self.assertEqual(old,other.read_bytes())

    def test_explicit_cli_report_is_new_private_and_refuses_protected_original_output(self):
        cli=Path(__file__).resolve().parents[2]/'scripts/raspi_approved_original_catalog_discovery.py'
        args=[sys.executable,str(cli),'--query','Philippines Revised Corporation Act 11232',
              '--catalog',str(self.manifest),'--acquired-ledger',str(self.ledger),
              '--original-root',str(self.orig),'--derived-root',str(self.derived),
              '--source-map',str(self.sm),'--native-db',str(self.native),'--top','2']
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':'src:.'}
        candidate=self.audit/'result.json'
        completed=subprocess.run([*args,'--output',str(candidate)],cwd=cli.parents[1],
                                 capture_output=True,text=True,env=env,timeout=20)
        self.assertEqual(0,completed.returncode,completed.stderr[-800:])
        self.assertEqual(0o600,candidate.stat().st_mode & 0o777)
        self.assertEqual('kmd.optional_approved_original_catalog_metadata_navigation.v1',
                         json.loads(candidate.read_text())['schema'])
        refused=subprocess.run([*args,'--output',str(candidate)],cwd=cli.parents[1],
                               capture_output=True,text=True,env=env,timeout=20)
        self.assertNotEqual(0,refused.returncode)
        self.assertTrue(candidate.exists())
        out=self.orig/'should-not-create.json'
        refused=subprocess.run([*args,'--output',str(out)],cwd=cli.parents[1],
                               capture_output=True,text=True,env=env,timeout=20)
        self.assertNotEqual(0,refused.returncode)
        self.assertFalse(out.exists())


if __name__=='__main__':
    unittest.main()
