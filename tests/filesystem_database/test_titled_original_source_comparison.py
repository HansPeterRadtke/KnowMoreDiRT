"""Approved title metadata is NOT source evidence until all original page checks."""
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

import test_approved_original_catalog_discovery as fixture_module
import file_system_catalog.titled_original_source_comparison as titled


class TitledSourceComparisonTests(unittest.TestCase):
    def setUp(self):
        f=fixture_module.ApprovedOriginalCatalogNavigationTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f=f
        self.paths=[
            'graphics/clothing-ray-wave-rendering.pdf',
            'graphics/another-ray-wave-sampling-guide.pdf',
        ]
        f.add_source(self.paths[1],'Ray Wave Sampling Further Rendering Reference',
                     kind='pdf',status='complete',identifier=15)
        for number,path in enumerate(self.paths):
            der=f.derived/(path+'.txt')
            der.parent.mkdir(parents=True,exist_ok=True)
            der.write_text(
                'KMD source provenance:\n'
                '[[SOURCE UNIT: PDF page 1]]\n'
                'Vulkan ray wave graphics material rendering and sampling '
                'explanation, current publisher text from source '
                +str(number)+'.\n'
                '[[SOURCE UNIT: PDF page 2]]\n'
                'A source cannot be cited as literal PDF words merely '
                'because its catalog title matched.\n',
                encoding='utf8')
            with sqlite3.connect(f.sm) as sm:
                sm.execute(
                    "UPDATE originals SET status='complete',derived_path=?,"
                    "derived_sha256=?,error=NULL WHERE source_path=?",
                    (path+'.txt',hashlib.sha256(der.read_bytes()).hexdigest(),path))
        f.write_catalog()
        self.expected_page=lambda _path,_sha,items:[
            {'status':'verified','page':1,'page_text_sha256':'a'*64,
             'basis':'derivative_label_confirmed','start_char':2,'end_char':58}
            for _ in items]

    def run_search(self,**kw):
        opts={
            'catalog_query':'Ray Wave',
            'source_query':'Vulkan ray wave graphics rendering',
            'source_directory':'graphics/',
            'documents':2,
            'original_root':self.f.orig,
            'derived_root':self.f.derived,
            'catalog':self.f.manifest,
            'acquired_ledger':self.f.ledger,
            'source_map_db':self.f.sm,
            'native_db':self.f.native,
            'top_per_original':2,
            'snippet_characters':360,
            'page_verifier':self.expected_page,
        }
        opts.update(kw)
        return titled.discover_and_compare_approved_originals(**opts)

    def test_approved_title_rank_only_selects_and_physically_checks_sources(self):
        watched=[self.f.manifest,self.f.ledger,self.f.sm,self.f.native]
        watched += [self.f.records[path]['source'] for path in self.paths]
        watched += [self.f.derived/(path+'.txt') for path in self.paths]
        baseline=[(p,p.read_bytes()) for p in watched]
        result=self.run_search()
        self.assertEqual('kmd.readonly_title_scoped_verified_original_PDF_source_comparison.v1',
                         result['schema'])
        self.assertEqual(2,result['originals_selected_by_approved_title_metadata_only'])
        self.assertEqual('graphics/',result['literal_selected_approved_source_directory'])
        self.assertEqual(2,result['independently_verified_physical_PDF_page_occurrences'])
        self.assertTrue(result['current_publisher_original_and_extracted_source_SHA_native_ID_rights_final_checked'])
        self.assertTrue(result['title_catalog_bm25_not_a_source_passage_rank_or_factual_answer'])
        self.assertTrue(result['no_global_original_source_rank_or_confidence_fusion'])
        self.assertFalse(result['cross_store_immutable_atomic_source_generation_pinned'])
        first=result['title_navigation_original_provenance']
        self.assertEqual(set(self.paths),{x['original_path'] for x in first})
        for i,row in enumerate(first,1):
            self.assertEqual(i,row['title_navigation_rank_only'])
            self.assertTrue(row['metadata_title_rank_not_content_relevance_confidence'])
            self.assertGreaterEqual(row['source_excerpts_independently_physically_verified'],1)
        self.assertEqual(baseline,[(p,p.read_bytes()) for p,_ in baseline])

    def test_unknown_title_is_not_silently_replaced_by_unrelated_original(self):
        with mock.patch.object(titled,'compare_selected_original_sources',
                               side_effect=AssertionError('must not run if no approved titles')):
            with self.assertRaisesRegex(ValueError,'insufficient complete'):
                self.run_search(catalog_query='hyperquasar metachronopter neverlisted')

    def test_visual_only_selected_original_refused_without_ocr_or_proxy_excerpt(self):
        with sqlite3.connect(self.f.sm) as sm:
            sm.execute("UPDATE originals SET status='error',derived_path=NULL,"
                       "derived_sha256=NULL WHERE source_path=?",(self.paths[1],))
        with mock.patch.object(titled,'compare_selected_original_sources',
                               side_effect=AssertionError('no source body for visual-only')):
            with self.assertRaisesRegex(ValueError,'source-verified complete approved PDF'):
                self.run_search()

    def test_invalid_source_directory_and_document_count_fail_closed(self):
        for directory in (None,'','graphics','graphics/../','/graphics/',
                          '../graphics/','graphics//','graphics/%\\evil/'):
            with self.subTest(directory=directory),self.assertRaises(ValueError):
                self.run_search(source_directory=directory)
        for num in (0,1,4,-1,True,2.5,'2'):
            with self.subTest(documents=num),self.assertRaises(ValueError):
                self.run_search(documents=num)

    def test_catalog_shas_or_source_changed_during_comparison_rejected(self):
        original=titled.compare_selected_original_sources
        def changed_catalog(**kw):
            result=original(**kw)
            j=json.loads(self.f.manifest.read_text())
            j['note']='altered while examining second source'
            self.f.manifest.write_text(json.dumps(j))
            return result
        with mock.patch.object(titled,'compare_selected_original_sources',side_effect=changed_catalog):
            with self.assertRaisesRegex(ValueError,'catalog.*changed'):
                self.run_search()

    def test_native_revision_and_identity_disagreement_not_accepted(self):
        original=titled.compare_selected_original_sources
        def false_identity(**kw):
            actual=original(**kw)
            actual['independently_source_ranked_results_in_selected_order'][0][
                'native_filedb_original_id']=999
            return actual
        with mock.patch.object(titled,'compare_selected_original_sources',side_effect=false_identity):
            with self.assertRaisesRegex(ValueError,'SHA/native ID/rights changed'):
                self.run_search()

    def test_original_mutation_between_title_and_content_search_is_not_hidden(self):
        original=titled.compare_selected_original_sources
        def mutate_original(**kw):
            source=self.f.records[self.paths[0]]['source']
            source.write_bytes(source.read_bytes()+b' not the current publisher source')
            return original(**kw)
        with mock.patch.object(titled,'compare_selected_original_sources',side_effect=mutate_original):
            with self.assertRaisesRegex(ValueError,'changed from acquisition SHA'):
                self.run_search()

    def test_strict_metadata_source_and_rank_book_order_preserved(self):
        report=self.run_search()
        selected=report['title_navigation_original_provenance']
        orig=report['actual_original_source_comparison']
        self.assertEqual([x['original_path'] for x in selected],
                         orig['selected_original_paths_in_explicit_caller_order'])
        self.assertEqual([x['native_original_file_id'] for x in selected],
                         [v['native_filedb_original_id']
                          for v in orig['independently_source_ranked_results_in_selected_order']])
        self.assertEqual(2,orig['selected_original_count'])
        self.assertTrue(all(not z['factual_answer_verified']
                            for result in orig['independently_source_ranked_results_in_selected_order']
                            for z in result['source_excerpt_candidates']))

    def test_unverified_physical_pages_remain_explicitly_unverified(self):
        unresolved=lambda p,s,rows:[
            {'status':'unverified','reason':'original publisher page text unavailable'}
            for _ in rows]
        report=self.run_search(page_verifier=unresolved)
        self.assertEqual(0,report['independently_verified_physical_PDF_page_occurrences'])
        self.assertTrue(all(not v['independent_physical_PDF_page_verified']
                            for source in report['actual_original_source_comparison'][
                                'independently_source_ranked_results_in_selected_order']
                            for v in source['source_excerpt_candidates']))

    def test_first_stage_rejects_oversized_title_match_before_original_bytes_are_hashed(self):
        size=max(self.f.records[path]['source'].stat().st_size for path in self.paths)
        with mock.patch.object(titled,'MAX_ORIGINAL_BYTES',size-1):
            with mock.patch.object(titled,'search_original_catalog',
                                   side_effect=AssertionError('must not scan oversized publisher PDF')):
                with self.assertRaisesRegex(ValueError,'before hashing'):
                    self.run_search()
        with mock.patch.object(titled,'MAX_COMBINED_ORIGINAL_BYTES',
                               sum(self.f.records[path]['source'].stat().st_size
                                   for path in self.paths)-1):
            with mock.patch.object(titled,'search_original_catalog',
                                   side_effect=AssertionError('must refuse combined source prehash')):
                with self.assertRaisesRegex(ValueError,'aggregate prehash'):
                    self.run_search()

    def test_claimed_original_size_does_not_hide_larger_physical_file_before_hashing(self):
        path=self.paths[0]
        f=self.f.records[path]['source']
        f.write_bytes(f.read_bytes()+b' unapproved original file size expansion')
        with mock.patch.object(titled,'search_original_catalog',
                               side_effect=AssertionError('must refuse stale original size before original full SHA')):
            with self.assertRaisesRegex(ValueError,'physical bytes disagree'):
                self.run_search()

    def test_title_rank_drift_cannot_substitute_another_selected_book(self):
        actual=titled.search_original_catalog
        def swapped_rank(**args):
            real=actual(**args)
            real['source_originals'].reverse()
            return real
        with mock.patch.object(titled,'search_original_catalog',side_effect=swapped_rank):
            with mock.patch.object(titled,'compare_selected_original_sources',
                                   side_effect=AssertionError('source search should not begin after drift')):
                with self.assertRaisesRegex(ValueError,'insufficient complete current'):
                    self.run_search()

    def test_unbounded_approved_catalog_metadata_refuses_before_full_file_hash(self):
        # Sparse synthetic file, not sixty-four MiB of physical test content.
        huge=self.f.root/'oversized-untrusted-catalogue.json'
        with huge.open('wb') as output:
            output.truncate(64*1024*1024+1)
        self.assertGreater(huge.stat().st_size,64*1024*1024)
        with mock.patch.object(titled,'sha_file',
                               side_effect=AssertionError('must refuse before hashing oversized JSON')):
            with self.assertRaisesRegex(ValueError,'bounded regular'):
                self.run_search(catalog=huge)

    def test_invalid_queries_and_size_cap_fail_before_approved_title_scan(self):
        for title in (3,' ','hyperquasar\nescape','A'*700):
            with self.subTest(title=title),mock.patch.object(
                    titled,'search_original_catalog',
                    side_effect=AssertionError('invalid title should not read publisher original')):
                with self.assertRaises(ValueError):
                    self.run_search(catalog_query=title)
        for source in ('   ','Vulkan\npipeline',42,'a'*800):
            with self.subTest(source=source),mock.patch.object(
                    titled,'search_original_catalog',
                    side_effect=AssertionError('invalid source should not read publisher original')):
                with self.assertRaises(ValueError):
                    self.run_search(source_query=source)
        for cap in (0,-1,385,False,True,'64',1.5):
            with self.subTest(cap=cap),mock.patch.object(
                    titled,'search_original_catalog',
                    side_effect=AssertionError('invalid cap should not begin source scan')):
                with self.assertRaises(ValueError):
                    self.run_search(max_original_mib=cap)

    def test_source_query_no_terms_returns_no_fictional_page(self):
        report=self.run_search(source_query='hyperquasar metachronopter omphalic')
        self.assertEqual(2,report['originals_selected_by_approved_title_metadata_only'])
        self.assertEqual(0,report['independently_verified_physical_PDF_page_occurrences'])
        self.assertEqual(0,report['actual_original_source_comparison'][
            'returned_extracted_original_passage_candidates'])

    def test_cli_output_new_private_file_only_with_fake_pdf_unverified(self):
        script=Path(__file__).resolve().parents[2]/'scripts/raspi_titled_original_pdf_comparison.py'
        cmd=[sys.executable,str(script),
             '--source-directory','graphics/','--title-query','Ray Wave',
             '--source-query','Vulkan ray wave graphics rendering','--documents','2',
             '--original-root',str(self.f.orig),'--derived-root',str(self.f.derived),
             '--catalog',str(self.f.manifest),'--acquired-ledger',str(self.f.ledger),
             '--source-map',str(self.f.sm),'--native-db',str(self.f.native)]
        output=self.f.audit/'selected-by-title.json'
        result=subprocess.run([*cmd,'--output',str(output)],capture_output=True,text=True,
                              cwd=script.parents[1],timeout=25,
                              env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        self.assertEqual(0,result.returncode,result.stderr[-550:])
        self.assertEqual(0o600,output.stat().st_mode&0o777)
        payload=json.loads(output.read_text(encoding='utf8'))
        self.assertEqual(0,payload['independently_verified_physical_PDF_page_occurrences'])
        repeat=subprocess.run([*cmd,'--output',str(output)],capture_output=True,text=True,
                              cwd=script.parents[1],timeout=25)
        self.assertNotEqual(0,repeat.returncode)
        in_orig=self.f.orig/'forbidden-output.json'
        denied=subprocess.run([*cmd,'--output',str(in_orig)],capture_output=True,text=True,
                              cwd=script.parents[1],timeout=25)
        self.assertNotEqual(0,denied.returncode)
        self.assertFalse(in_orig.exists())


if __name__=='__main__': unittest.main()
