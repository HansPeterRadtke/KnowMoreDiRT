"""Original SHA, current extraction, native ID and bounded full-PDF passage tests."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest
from unittest import mock

import test_approved_original_catalog_discovery as base_fixture
import file_system_catalog.large_original_source_lookup as large


class ReadOnlyLargeOriginalSourceTests(unittest.TestCase):
    def setUp(self):
        f=base_fixture.ApprovedOriginalCatalogNavigationTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f=f
        self.path='graphics/clothing-ray-wave-rendering.pdf'
        self.file=f.records[self.path]['source']
        self.derived=f.derived/(self.path+'.txt')
        self.derived.parent.mkdir(parents=True,exist_ok=True)
        self.source_text=(
            'KMD source provenance:\n'
            '[[SOURCE UNIT: PDF page 1]]\n'
            'Vulkan pipeline barriers coordinate execution and memory visibility. '
            'A caller uses VkCmdPipelineBarrier2 with VkDependencyInfo to express '
            'source stage and destination stage synchronization. '
            'The original source text describes the dependency, not whether '
            'this paragraph proves a correct practical API call.\n'
            '[[SOURCE UNIT: PDF page 2]]\n'
            'Other graphics commands use resource access masks and queue families.\n'
        )
        self.derived.write_bytes(self.source_text.encode())
        with sqlite3.connect(f.sm) as db:
            db.execute(
                "UPDATE originals SET status='complete',derived_path=?,derived_sha256=?,error=NULL "
                "WHERE source_path=?",
                (self.path+'.txt',hashlib.sha256(self.derived.read_bytes()).hexdigest(),
                 self.path))
        self.expected_verified=lambda p,s,rows:[{
            'status':'verified','page':1,'page_text_sha256':'a'*64,
            'basis':'derivative_label_confirmed','start_char':1,'end_char':85,
        } for _ in rows]

    def lookup(self,query='Vulkan pipeline synchronization barrier',**kwargs):
        options={'top':2,'snippet_characters':350,'page_verifier':self.expected_verified}
        options.update(kwargs)
        return large.search_large_original_source(
            original_path=self.path,query=query,original_root=self.f.orig,
            derived_root=self.f.derived,catalog=self.f.manifest,
            acquired_ledger=self.f.ledger,source_map_db=self.f.sm,native_db=self.f.native,
            **options)

    def test_positive_original_with_no_native_summary_has_verified_source_span_and_page(self):
        before=[(p,p.read_bytes()) for p in (self.file,self.derived,self.f.manifest,self.f.ledger,self.f.sm,self.f.native)]
        result=self.lookup()
        self.assertEqual('kmd.readonly_full_extracted_approved_original_pdf_search.v1',result['schema'])
        self.assertEqual(self.path,result['original_path'])
        self.assertEqual(11,result['native_filedb_original_id'])
        self.assertGreaterEqual(result['returned_extracted_source_passage_candidates'],1)
        self.assertGreaterEqual(result['temporary_source_units_scanned'],2)
        self.assertTrue(all(x['independent_physical_PDF_page_verified']
                            for x in result['source_excerpt_candidates']))
        self.assertFalse(result['cross_store_atomic_immutable_source_generation_pinned'])
        self.assertTrue(all(not x['factual_answer_verified']
                            for x in result['source_excerpt_candidates']))
        self.assertTrue(result['no_model_inference_original_download_persistent_index_or_native_DB_mutation'])
        self.assertEqual(before,[(p,p.read_bytes()) for p,_ in before])

    def test_missing_extracted_original_refuses_metadata_only_fallback(self):
        with sqlite3.connect(self.f.sm) as db:
            db.execute(
                "UPDATE originals SET status='error',derived_path=NULL,derived_sha256=NULL "
                "WHERE source_path=?", (self.path,))
        with self.assertRaisesRegex(ValueError,'no complete trustworthy extracted source'):
            self.lookup()

    def test_mutated_publisher_original_or_derivative_refuses_lookup(self):
        self.file.write_bytes(self.file.read_bytes()+b' forged source change')
        with self.assertRaisesRegex(ValueError,'changed from acquisition SHA'):
            self.lookup()
        self.file.write_bytes(self.file.read_bytes()[:-21])
        self.assertEqual(self.f.records[self.path]['receipt']['sha256'],
                         hashlib.sha256(self.file.read_bytes()).hexdigest())
        self.derived.write_bytes(self.derived.read_bytes()+b' injected source')
        with self.assertRaisesRegex(ValueError,'differs from source map'):
            self.lookup()

    def test_original_mutation_during_passage_ranking_rejected_after_search(self):
        actual=large.source_evidence_candidates
        def tamper(*args,**kwargs):
            result=actual(*args,**kwargs)
            self.derived.write_bytes(self.derived.read_bytes()+b' mutation during FTS')
            return result
        with mock.patch.object(large,'source_evidence_candidates',side_effect=tamper):
            with self.assertRaisesRegex(ValueError,'differs from source map'):
                self.lookup()

    def test_source_map_and_native_changes_during_search_fail_closed(self):
        with sqlite3.connect(self.f.native) as db:
            db.execute('DELETE FROM filesystem_entries WHERE relative_path_display=?',(self.path,))
        with self.assertRaisesRegex(ValueError,'no unique canonical native FileDB entry'):
            self.lookup()

    def test_catalogue_and_receipt_change_during_query_fail_closed(self):
        actual=large.source_evidence_candidates
        def mutate(*args,**kwargs):
            response=actual(*args,**kwargs)
            o=json.loads(self.f.manifest.read_text())
            o['sources'][0]['title']='Completely different title during original scan'
            self.f.manifest.write_text(json.dumps(o))
            return response
        with mock.patch.object(large,'source_evidence_candidates',side_effect=mutate):
            with self.assertRaisesRegex(ValueError,'approved catalog or acquisition receipt changed'):
                self.lookup()

    def test_native_and_source_revision_changed_during_original_page_check_refused(self):
        def change_source_map(_source,_sha,rows):
            with sqlite3.connect(self.f.sm,timeout=2) as db:
                db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",
                           ('f'*64,self.path))
            return [{'status':'unverified','reason':'changed during page verification'}
                    for _ in rows]
        with self.assertRaisesRegex(ValueError,'differs from source map'):
            self.lookup(page_verifier=change_source_map)
        with sqlite3.connect(self.f.sm,timeout=2) as db:
            db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",
                       (hashlib.sha256(self.derived.read_bytes()).hexdigest(),self.path))
        def change_native_id(_source,_sha,rows):
            with sqlite3.connect(self.f.native,timeout=2) as db:
                db.execute("UPDATE filesystem_entries SET id=19 WHERE relative_path_display=?",
                           (self.path,))
            return [{'status':'unverified','reason':'native changed during page verification'}
                    for _ in rows]
        with self.assertRaisesRegex(ValueError,'identity changed during search'):
            self.lookup(page_verifier=change_native_id)

    def test_derived_file_symlink_or_wrong_original_file_type_fails_closed(self):
        alternate=self.f.root/'unapproved-extracted-source.txt'
        alternate.write_bytes(self.derived.read_bytes())
        self.derived.unlink()
        self.derived.symlink_to(alternate)
        with self.assertRaisesRegex(ValueError,'symlinked'):
            self.lookup()
        self.derived.unlink()
        self.derived.write_bytes(alternate.read_bytes())
        catalog=json.loads(self.f.manifest.read_text())
        for record in catalog['sources']:
            if record['path']==self.path:
                record['kind']='html'
        self.f.manifest.write_text(json.dumps(catalog))
        with self.assertRaisesRegex(ValueError,'approved publisher PDF'):
            self.lookup()

    def test_bad_physical_page_verifier_cannot_forge_verified_page(self):
        def malformed(_path,_sha,rows):
            return [{'status':'verified','page':True,'page_text_sha256':'invalid',
                     'basis':'derivative_label_confirmed'} for _ in rows]
        with self.assertRaisesRegex(ValueError,'valid physical text digest'):
            large.search_large_original_source(
                original_path=self.path,query='Vulkan pipeline',original_root=self.f.orig,
                derived_root=self.f.derived,catalog=self.f.manifest,
                acquired_ledger=self.f.ledger,source_map_db=self.f.sm,native_db=self.f.native,
                page_verifier=malformed,top=2)
        def absent(_path,_sha,rows):
            return [{'status':'unverified','reason':'publisher text layer unavailable'} for _ in rows]
        result=large.search_large_original_source(
            original_path=self.path,query='Vulkan pipeline',original_root=self.f.orig,
            derived_root=self.f.derived,catalog=self.f.manifest,
            acquired_ledger=self.f.ledger,source_map_db=self.f.sm,native_db=self.f.native,
            page_verifier=absent,top=2)
        self.assertEqual(0,result['independently_physically_verified_publisher_PDF_pages'])
        self.assertFalse(result['source_excerpt_candidates'][0]['independent_physical_PDF_page_verified'])

    def test_unknown_revision_missing_rights_and_unsafe_source_path_refused(self):
        for bad in ('../bad.pdf','/etc/passwd','graphics//bad.pdf',
                    'graphics'+chr(92)+'malicious.pdf'):
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'safe approved'):
                large.search_large_original_source(
                    original_path=bad,query='vulkan pipeline',original_root=self.f.orig,
                    derived_root=self.f.derived,catalog=self.f.manifest,
                    acquired_ledger=self.f.ledger,source_map_db=self.f.sm,native_db=self.f.native)
        doc=json.loads(self.f.manifest.read_text())
        for row in doc['sources']:
            if row['path']==self.path:row.pop('rights_note')
        self.f.manifest.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError,'rights provenance'):
            self.lookup()

    def test_unbounded_query_top_and_derived_source_fails_closed(self):
        for top in (0,6,True,2.2):
            with self.subTest(top=top),self.assertRaisesRegex(ValueError,'bounded'):
                self.lookup(top=top)
        with self.assertRaisesRegex(ValueError,'bounded'):
            self.lookup(query='vulkan '+('A'*700))
        with mock.patch.object(large,'MAX_DERIVATIVE_BYTES',self.derived.stat().st_size-1):
            with self.assertRaisesRegex(ValueError,'bounded RAM-only'):
                self.lookup()
        # Reject overly long but otherwise approved original publisher files
        # before allocating any ephemeral FTS rows.
        with mock.patch.object(large,'MAX_ORIGINAL_BYTES',self.file.stat().st_size-1):
            with self.assertRaisesRegex(ValueError,'bounded full-source scan'):
                self.lookup()

    def test_extended_large_original_MiB_cap_requires_explicit_bounded_opt_in(self):
        # Simulate a large original without allocating 320MiB of mock data.
        # A caller must explicitly select an enlarged complete-original SHA
        # streaming budget; the default can never silently broaden.
        actual_bytes=self.file.stat().st_size
        self.assertGreater(actual_bytes,1)
        with mock.patch.object(large,'MAX_ORIGINAL_BYTES',actual_bytes-1):
            with self.assertRaisesRegex(ValueError,'bounded full-source scan'):
                self.lookup()
            extended=self.lookup(max_original_mib=1)
            self.assertEqual(1024*1024,extended['publisher_original_selected_byte_cap'])
            highest=self.lookup(max_original_mib=384)
            self.assertEqual(384*1024*1024,highest['publisher_original_selected_byte_cap'])
            self.assertTrue(extended['extended_streaming_original_SHA_bound_explicitly_requested'])
            self.assertTrue(extended['original_PDF_attestation_streamed_not_loaded_into_derived_FTS_RAM'])
        self.assertEqual(64*1024*1024,self.lookup()['publisher_original_selected_byte_cap'])
        self.assertFalse(self.lookup()['extended_streaming_original_SHA_bound_explicitly_requested'])
        for bad in (0,-1,385,True,2.5,'384',False,1000000):
            with self.subTest(limit=bad),self.assertRaisesRegex(ValueError,'MiB opt-in'):
                self.lookup(max_original_mib=bad)
        # Even with a requested explicit cap, the normal extracted-source
        # memory budget and source revision/physical page verifiers persist.
        with mock.patch.object(large,'MAX_DERIVATIVE_BYTES',self.derived.stat().st_size-1):
            with self.assertRaisesRegex(ValueError,'bounded RAM-only'):
                self.lookup(max_original_mib=384)

    def test_cli_rejects_impossible_or_boolean_MiB_budget_without_artefact(self):
        cli=Path(__file__).resolve().parents[2]/'scripts/raspi_large_original_pdf_source_search.py'
        base=[
            sys.executable,str(cli),'--original-path',self.path,'--query','Vulkan pipeline',
            '--original-root',str(self.f.orig),'--derived-root',str(self.f.derived),
            '--catalog',str(self.f.manifest),'--acquired-ledger',str(self.f.ledger),
            '--source-map',str(self.f.sm),'--native-db',str(self.f.native),
        ]
        output=self.f.audit/'extended-original-source.json'
        allowed=subprocess.run([*base,'--max-original-mib','1','--output',str(output)],
            capture_output=True,text=True,cwd=cli.parents[1],timeout=25,
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        self.assertEqual(0,allowed.returncode,allowed.stderr[-500:])
        self.assertEqual(0o600,output.stat().st_mode&0o777)
        receipt=json.loads(output.read_text())
        self.assertTrue(receipt['extended_streaming_original_SHA_bound_explicitly_requested'])
        self.assertEqual(1024*1024,receipt['publisher_original_selected_byte_cap'])
        for invalid in ('0','385','-1','True'):
            denied=self.f.audit/('not-created-'+invalid+'.json')
            response=subprocess.run([*base,'--max-original-mib',invalid,
                '--output',str(denied)],capture_output=True,text=True,
                cwd=cli.parents[1],timeout=25)
            self.assertNotEqual(0,response.returncode)
            self.assertFalse(denied.exists())

    def test_private_cli_output_no_overwrite_or_original_data_location(self):
        cli=Path(__file__).resolve().parents[2]/'scripts/raspi_large_original_pdf_source_search.py'
        output=self.f.audit/'source.json'
        argv=[
            sys.executable,str(cli),
            '--original-path',self.path,'--query','Vulkan pipeline',
            '--original-root',str(self.f.orig),'--derived-root',str(self.f.derived),
            '--catalog',str(self.f.manifest),'--acquired-ledger',str(self.f.ledger),
            '--source-map',str(self.f.sm),'--native-db',str(self.f.native),
            '--top','2',
        ]
        run=subprocess.run([*argv,'--output',str(output)],capture_output=True,text=True,
                           cwd=cli.parents[1],timeout=25,env={
                             **os.environ,'PYTHONDONTWRITEBYTECODE':'1',
                           })
        # Fake fixture original is not an actual PDF: its page proof must be
        # explicitly unverified rather than a fabricated physical page.
        self.assertEqual(0,run.returncode,run.stderr[-600:])
        self.assertTrue(output.is_file())
        self.assertEqual(0o600,output.stat().st_mode & 0o777)
        d=json.loads(output.read_text())
        self.assertEqual(0,d['independently_physically_verified_publisher_PDF_pages'])
        duplicate=subprocess.run([*argv,'--output',str(output)],capture_output=True,text=True,
                                 cwd=cli.parents[1],timeout=25)
        self.assertNotEqual(0,duplicate.returncode)
        denied=self.f.orig/'illegal-output.json'
        response=subprocess.run([*argv,'--output',str(denied)],capture_output=True,text=True,
                                cwd=cli.parents[1],timeout=25)
        self.assertNotEqual(0,response.returncode)
        self.assertFalse(denied.exists())

if __name__=='__main__':
    unittest.main()
