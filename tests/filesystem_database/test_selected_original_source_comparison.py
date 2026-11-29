"""Selected-PDF cross-source evidence must be current, bounded and per-original."""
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

import test_approved_original_catalog_discovery as catalog_fixture
import file_system_catalog.selected_original_source_comparison as compare


class SelectedSourceComparisonTests(unittest.TestCase):
    def setUp(self):
        f=catalog_fixture.ApprovedOriginalCatalogNavigationTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f=f
        self.paths=['graphics/clothing-ray-wave-rendering.pdf',
                    'law/republic-act-11232-corporation.pdf']
        self.derivatives={}
        for i,path in enumerate(self.paths):
            derived=f.derived/(path+'.txt')
            derived.parent.mkdir(parents=True,exist_ok=True)
            derived.write_text(
                'KMD source provenance:\n'
                '[[SOURCE UNIT: PDF page 1]]\n'
                'Vulkan pipeline graphics material rendering source content '
                'contains independent book-level source evidence. '
                f'Original selected index {i} and source name {path}.\n'
                '[[SOURCE UNIT: PDF page 2]]\n'
                'A pipeline barrier does not prove an answer without a '
                'corresponding physically verified publisher PDF page.\n',
                encoding='utf8')
            self.derivatives[path]=derived
            with sqlite3.connect(f.sm) as db:
                db.execute(
                    "UPDATE originals SET status='complete',derived_path=?,"
                    "derived_sha256=?,error=NULL WHERE source_path=?",
                    (path+'.txt',hashlib.sha256(derived.read_bytes()).hexdigest(),path))
        self.fake_page_verifier=lambda _file,_sha,passages:[
            {'status':'verified','page':1,'page_text_sha256':'a'*64,
             'basis':'derivative_label_confirmed','start_char':0,'end_char':80}
            for _ in passages]

    def search(self,**overrides):
        args={
            'original_paths':self.paths,'query':'Vulkan pipeline graphics rendering',
            'top_per_original':2,'snippet_characters':400,
            'original_root':self.f.orig,'derived_root':self.f.derived,
            'catalog':self.f.manifest,'acquired_ledger':self.f.ledger,
            'source_map_db':self.f.sm,'native_db':self.f.native,
            'page_verifier':self.fake_page_verifier,
        }
        args.update(overrides)
        return compare.compare_selected_original_sources(**args)

    def test_two_explicit_originals_each_keep_independent_rank_and_real_sha(self):
        watched=[self.f.manifest,self.f.ledger,self.f.sm,self.f.native]
        watched+=list(x['source'] for x in self.f.records.values())
        watched+=list(self.derivatives.values())
        before={x:x.read_bytes() for x in watched}
        report=self.search()
        self.assertEqual('kmd.readonly_explicit_multi_original_PDF_source_comparison.v1',
                         report['schema'])
        self.assertEqual(self.paths,
                         report['selected_original_paths_in_explicit_caller_order'])
        self.assertEqual(2,report['selected_original_count'])
        # Each source can have fewer relevant source units than its top
        # budget; do not fabricate a second passage for each book.
        self.assertGreaterEqual(report['physically_verified_original_PDF_page_occurrences'],2)
        self.assertEqual(report['returned_extracted_original_passage_candidates'],
                         report['physically_verified_original_PDF_page_occurrences'])
        self.assertTrue(report['each_selected_current_original_and_derived_full_SHA_and_native_ID_rechecked_after_all_results'])
        self.assertTrue(report['no_global_cross_original_relevance_score_or_source_rank_fusion'])
        self.assertFalse(report['cross_store_atomic_immutable_source_generation_pinned'])
        self.assertEqual([11,12],[row['native_filedb_original_id']
                        for row in report['independently_source_ranked_results_in_selected_order']])
        for i,row in enumerate(report['independently_source_ranked_results_in_selected_order']):
            self.assertGreaterEqual(row['returned_extracted_source_passage_candidates'],1)
            self.assertEqual(self.paths[i],row['original_path'])
            self.assertEqual(self.f.records[self.paths[i]]['receipt']['sha256'],
                             row['original_sha256'])
            self.assertTrue(all(v['independent_physical_PDF_page_verified']
                                and not v['factual_answer_verified']
                                and not v['quoted_publisher_original_PDF_bytes_directly']
                                for v in row['source_excerpt_candidates']))
        self.assertEqual(before,{x:x.read_bytes() for x in watched})

    def test_bad_selected_list_or_query_is_rejected_before_large_reader(self):
        invalid=(
            [],
            [self.paths[0]],
            self.paths+[self.paths[0]],
            [self.paths[0],self.paths[0]],
            [self.paths[0],'../../etc/passwd'],
            [self.paths[0],'/absolute/path.pdf'],
            (self.paths[0],'law/../escape.pdf'),
        )
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=AssertionError('must not search invalid batch')):
            for names in invalid:
                with self.subTest(names=names),self.assertRaises(ValueError):
                    self.search(original_paths=names)
            for bad in (' ', 'x'*700, 'Vulkan\npipeline',123):
                with self.subTest(query=bad),self.assertRaises(ValueError):
                    self.search(query=bad)
            for top in (0,4,True,1.7):
                with self.subTest(top=top),self.assertRaises(ValueError):
                    self.search(top_per_original=top)
            for setting in (0,385,True,-1,1.5,'384'):
                with self.subTest(setting=setting),self.assertRaises(ValueError):
                    self.search(max_original_mib=setting)

    def test_unacquired_or_no_verified_extracted_text_fails_whole_comparison(self):
        with sqlite3.connect(self.f.sm) as db:
            db.execute(
                "UPDATE originals SET status='error',derived_path=NULL,"
                "derived_sha256=NULL WHERE source_path=?",(self.paths[1],))
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=AssertionError('no source can run before complete preflight')):
            with self.assertRaisesRegex(ValueError,'unique current complete extracted revision'):
                self.search()
        with sqlite3.connect(self.f.sm) as db:
            db.execute(
                "UPDATE originals SET status='complete',derived_path=?,"
                "derived_sha256=? WHERE source_path=?",
                (self.paths[1]+'.txt',
                 hashlib.sha256(self.derivatives[self.paths[1]].read_bytes()).hexdigest(),
                 self.paths[1]))
        receipt=json.loads(self.f.ledger.read_text())
        for row in receipt['items']:
            if row['path']==self.paths[1]:row['status']='pending'
        self.f.ledger.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError,'not uniquely approved and acquired'):
            self.search()

    def test_empty_rights_note_does_not_authorize_multi_source_comparison(self):
        metadata=json.loads(self.f.manifest.read_text())
        for item in metadata['sources']:
            if item['path']==self.paths[1]:
                item['rights_note']='  '
        self.f.manifest.write_text(json.dumps(metadata))
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=AssertionError('must refuse rights gap before scan')):
            with self.assertRaisesRegex(ValueError,'rights provenance'):
                self.search()

    def test_combined_original_and_derived_budgets_fail_before_any_source_search(self):
        total_orig=sum(self.f.records[p]['source'].stat().st_size for p in self.paths)
        total_der=sum(self.derivatives[p].stat().st_size for p in self.paths)
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=AssertionError('must fail preflight')):
            with mock.patch.object(compare,'MAX_COMBINED_ORIGINAL_BYTES',total_orig-1):
                with self.assertRaisesRegex(ValueError,'aggregate streaming SHA'):
                    self.search()
            with mock.patch.object(compare,'MAX_COMBINED_DERIVED_BYTES',total_der-1):
                with self.assertRaisesRegex(ValueError,'aggregate RAM input'):
                    self.search()
        with mock.patch.object(compare,'MAX_ORIGINAL_BYTES',
                               max(self.f.records[p]['source'].stat().st_size
                                   for p in self.paths)-1):
            with self.assertRaisesRegex(ValueError,'bounded full-source scan'):
                self.search()
            result=self.search(max_original_mib=1)
            self.assertTrue(result['max_original_mib_explicitly_requested']==1)

    def test_first_book_mutated_during_second_book_rejected_at_final_pair_check(self):
        original_search=compare.search_large_original_source
        first=self.f.records[self.paths[0]]['source']
        def second_changed_prior(**kw):
            result=original_search(**kw)
            if kw['original_path']==self.paths[1]:
                first.write_bytes(first.read_bytes()+b' changed after first per-book result')
            return result
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=second_changed_prior):
            with self.assertRaisesRegex(ValueError,'changed from acquisition SHA'):
                self.search()

    def test_prior_book_source_map_and_native_changed_after_next_book_is_rejected(self):
        original_search=compare.search_large_original_source
        def changed_source_map(**kw):
            result=original_search(**kw)
            if kw['original_path']==self.paths[1]:
                with sqlite3.connect(self.f.sm) as db:
                    db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",
                               ('f'*64,self.paths[0]))
            return result
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=changed_source_map):
            with self.assertRaisesRegex(ValueError,'source-map revision changed'):
                self.search()
        with sqlite3.connect(self.f.sm) as db:
            db.execute("UPDATE originals SET derived_sha256=? WHERE source_path=?",
                       (hashlib.sha256(self.derivatives[self.paths[0]].read_bytes()).hexdigest(),
                        self.paths[0]))
        def changed_native(**kw):
            result=original_search(**kw)
            if kw['original_path']==self.paths[1]:
                with sqlite3.connect(self.f.native) as db:
                    db.execute("UPDATE filesystem_entries SET id=? WHERE relative_path_display=?",
                               (99,self.paths[0]))
            return result
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=changed_native):
            with self.assertRaisesRegex(ValueError,'native FileDB identity changed'):
                self.search()

    def test_catalog_or_ledger_change_during_second_book_fails_closed(self):
        original_search=compare.search_large_original_source
        def changed_receipt(**kw):
            result=original_search(**kw)
            if kw['original_path']==self.paths[1]:
                d=json.loads(self.f.ledger.read_text())
                d['untrusted_extra_field']='changed receipt during second book'
                self.f.ledger.write_text(json.dumps(d))
            return result
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=changed_receipt):
            with self.assertRaisesRegex(ValueError,'acquisition catalog or receipts changed'):
                self.search()

    def test_bad_or_missing_physical_page_proof_cannot_be_promoted(self):
        def missing(_file,_sha,passages):
            return [{'status':'unverified','reason':'physical PDF text unavailable'}
                    for _ in passages]
        r=self.search(page_verifier=missing)
        self.assertEqual(0,r['physically_verified_original_PDF_page_occurrences'])
        self.assertTrue(r['unverified_physical_pages_remain_explicitly_unverified'])
        for source in r['independently_source_ranked_results_in_selected_order']:
            self.assertTrue(all(not p['independent_physical_PDF_page_verified']
                                and not p['factual_answer_verified']
                                for p in source['source_excerpt_candidates']))
        def bad(_file,_sha,passages):
            return [{'status':'verified','page':True,'page_text_sha256':'invalid',
                     'basis':'derivative_label_confirmed'} for _ in passages]
        with self.assertRaisesRegex(ValueError,'valid physical text digest'):
            self.search(page_verifier=bad)

    def test_native_file_id_collision_between_selected_paths_fails_preflight(self):
        with sqlite3.connect(self.f.native) as db:
            db.execute("UPDATE filesystem_entries SET id=11 WHERE relative_path_display=?",
                       (self.paths[1],))
        with mock.patch.object(compare,'search_large_original_source',
                               side_effect=AssertionError('no source should be searched')):
            with self.assertRaisesRegex(ValueError,'nonunique or stale native FileDB identity'):
                self.search()

    def test_three_explicit_source_originals_with_current_provenance(self):
        third='graphics/third-verified-source.pdf'
        self.f.add_source(third,'Third original rendering evidence',
                          kind='pdf',status='complete',identifier=14)
        self.f.write_catalog()
        text=self.f.records[third]['derived']
        text.write_text(
            '[[SOURCE UNIT: PDF page 1]]\\n'
            'Vulkan pipeline graphics rendering must be source-verified '
            'before being quoted as an answer.')
        with sqlite3.connect(self.f.sm) as db:
            db.execute(
                "UPDATE originals SET derived_sha256=? WHERE source_path=?",
                (hashlib.sha256(text.read_bytes()).hexdigest(),third))
        out=self.search(original_paths=self.paths+[third])
        self.assertEqual(3,out['selected_original_count'])
        self.assertEqual([11,12,14],
           [d['native_filedb_original_id']
            for d in out['independently_source_ranked_results_in_selected_order']])
        self.assertGreaterEqual(out['physically_verified_original_PDF_page_occurrences'],2)
        self.assertTrue(out['each_selected_current_original_and_derived_full_SHA_and_native_ID_rechecked_after_all_results'])

    def test_no_matching_terms_does_not_invent_original_pdf_pages(self):
        out=self.search(query='hyperquasar metachronopter omphalic metamaterial')
        self.assertEqual(2,out['selected_original_count'])
        self.assertEqual(0,out['returned_extracted_original_passage_candidates'])
        self.assertEqual(0,out['physically_verified_original_PDF_page_occurrences'])
        self.assertTrue(all(not x['source_excerpt_candidates']
                    for x in out['independently_source_ranked_results_in_selected_order']))

    def test_symlinked_approved_metadata_is_refused_before_source_read(self):
        trusted=self.f.root/'original-approved-catalog.json'
        self.f.manifest.rename(trusted)
        self.f.manifest.symlink_to(trusted)
        with self.assertRaisesRegex(ValueError,'existing regular file'):
            self.search()

    def test_cli_only_writes_new_private_result_and_keeps_fake_PDF_unverified(self):
        cli=Path(__file__).resolve().parents[2]/'scripts/raspi_selected_original_pdf_source_comparison.py'
        arguments=[
            sys.executable,str(cli),
            '--original-path',self.paths[0],
            '--original-path',self.paths[1],
            '--query','Vulkan pipeline graphics rendering',
            '--top-per-original','2',
            '--original-root',str(self.f.orig),
            '--derived-root',str(self.f.derived),
            '--catalog',str(self.f.manifest),
            '--acquired-ledger',str(self.f.ledger),
            '--source-map',str(self.f.sm),
            '--native-db',str(self.f.native),
        ]
        destination=self.f.audit/'books.json'
        out=subprocess.run([*arguments,'--output',str(destination)],
                           capture_output=True,text=True,timeout=26,cwd=cli.parents[1],
                           env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        self.assertEqual(0,out.returncode,out.stderr[-900:])
        self.assertEqual(0o600,destination.stat().st_mode & 0o777)
        doc=json.loads(destination.read_text())
        self.assertEqual(2,doc['selected_original_count'])
        # Mock publisher originals in the fixture are plain bytes, not PDFs.
        # Page verification must fail to confirm any physical PDF page.
        self.assertEqual(0,doc['physically_verified_original_PDF_page_occurrences'])
        duplicate=subprocess.run([*arguments,'--output',str(destination)],
                                  capture_output=True,text=True,timeout=26,cwd=cli.parents[1])
        self.assertNotEqual(0,duplicate.returncode)
        denied=self.f.orig/'forbidden.json'
        forbidden=subprocess.run([*arguments,'--output',str(denied)],
                                 capture_output=True,text=True,timeout=26,cwd=cli.parents[1])
        self.assertNotEqual(0,forbidden.returncode)
        self.assertFalse(denied.exists())


if __name__=='__main__':
    unittest.main()
