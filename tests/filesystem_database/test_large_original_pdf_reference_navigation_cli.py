"""Original-PDF CLI opt-in reference/TOC navigation preserves exact source proofs.

Synthetic examples only. No publisher excerpts, private original books, or
user data are committed. Real approved original page tests remain in private
project acceptance and are verified against the actual publisher PDF.
"""
from __future__ import annotations
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT=Path(__file__).resolve().parents[2]/'scripts/raspi_large_original_pdf_source_search.py'
spec=importlib.util.spec_from_file_location('large_original_source_reference_cli_under_test',SCRIPT)
app=importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(app)

BIB=(
    '[36] J. Walker, D. Stone, Robot verification, 2025.\n'
    '[23] P. Green and L. Blue, Test-time action steering, 2024.\n'
    '[24] H. Young and M. Old, Autonomous policy learning, 2026.\n'
    '[37] C. Birch, Z. Elm, Visual preference, arXiv preprint, 2026.\n'
)
BODY1='We propose inference-time steering using verification to compare action candidates.'
BODY2='The visual verifier supplies a task-aligned preference signal to improve decisions.'
TOC='Contents\nChapter A ............................... 4\nChapter B ......................... 9\nChapter C ......................... 13\n'


def entry(excerpt: str, page: int, status: str='verified') -> dict:
    return {
        'source_section_from_extracted_derivative_not_a_physical_page_claim':f'PDF page {page}',
        'original_derived_excerpt':excerpt,
        'original_derived_excerpt_sha256':'a'*64,
        'physical_PDF_page_validation':{'status':status,'page':page},
        'independent_physical_PDF_page_verified':status=='verified',
    }


def original(*entries:dict) -> dict:
    return {
        'original_path':'robotics/rss-2026-official-peer-reviewed-papers/p079.pdf',
        'original_sha256':'b'*64,
        'derived_sha256':'c'*64,
        'native_filedb_original_id':321,
        'source_excerpt_candidates':list(entries),
        'complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query':True,
        'returned_extracted_source_passage_candidates':len(entries),
        'independently_physically_verified_publisher_PDF_pages':sum(
            e['independent_physical_PDF_page_verified'] for e in entries),
        'retrieved_passage_not_proof_of_factual_answer':True,
    }


class SafeLargePDFCLIReferenceNavigation(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file=Path(self.temp.name)/'private-source-proof.json'
        self.query='Can visual verification improve robot policy inference?'
        self.args=['reader','--original-path','robotics/rss-2026-official-peer-reviewed-papers/p079.pdf',
                   '--query',self.query,'--top','2','--output',str(self.file)]
        self.base=original(entry(BIB,11),entry(BODY1,2),entry(BODY2,1))

    def run_accepted(self,extra=(),result=None):
        if result is None:result=self.base
        with (patch.object(sys,'argv',self.args+list(extra)),
              patch.object(app,'search_large_original_source',return_value=deepcopy(result)) as reader,
              patch.object(app,'safe_private_result_path',return_value=self.file),
              patch('sys.stdout',new_callable=io.StringIO)):
            app.main()
        assert self.file.is_file()
        self.assertEqual(0,self.file.stat().st_mode&0o077)
        return json.loads(self.file.read_bytes()),reader.call_args.kwargs

    def test_default_reader_uses_same_original_top_two_without_role_or_changed_schema(self):
        expected=original(entry(BIB,11),entry(BODY1,2))
        result,options=self.run_accepted(result=expected)
        self.assertEqual(options['top'],2)
        self.assertEqual([11,2],
          [z['physical_PDF_page_validation']['page'] for z in result['source_excerpt_candidates']])
        self.assertNotIn('possible_bibliography_navigation_excerpts_separate_from_source_passages',result)
        self.assertNotIn('optin_original_pdf_navigation_secondary_budget_used',result)
        self.assertEqual(expected['original_sha256'],result['original_sha256'])
        self.assertTrue(result['retrieved_passage_not_proof_of_factual_answer'])

    def test_optional_bibliography_keeps_verified_page_eleven_separate_from_two_body_pages(self):
        result,options=self.run_accepted(extra=['--separate-probable-references'])
        self.assertEqual(options['top'],3)
        self.assertEqual(result['optin_original_pdf_navigation_secondary_budget_used'],3)
        self.assertEqual(result['optin_original_pdf_navigation_requested_primary_passages'],2)
        self.assertEqual([2,1],[z['physical_PDF_page_validation']['page']
                                 for z in result['source_excerpt_candidates']])
        reference=result['possible_bibliography_navigation_excerpts_separate_from_source_passages']
        self.assertEqual([11],[z['physical_PDF_page_validation']['page'] for z in reference])
        self.assertEqual('probable_bibliography',reference[0]['pdf_source_excerpt_role']['classification'])
        self.assertEqual(1,result['probable_bibliography_navigation_page_occurrences_in_separate_group'])
        self.assertEqual(2,result['independently_physically_verified_publisher_PDF_pages'])
        self.assertEqual(3,result['pre_role_candidate_count'])
        self.assertEqual(self.base['original_sha256'],result['original_sha256'])
        self.assertTrue(result['retrieved_passage_not_proof_of_factual_answer'])
        self.assertEqual(self.base['source_excerpt_candidates'][0]['original_derived_excerpt'],
                         reference[0]['original_derived_excerpt'])

    def test_bibliography_navigator_refuses_relabeling_unverified_page_as_publisher_proven(self):
        altered=original(entry(BIB,11,'unverified'),entry(BODY1,2),entry(BODY2,1))
        result,_=self.run_accepted(extra=['--separate-probable-references'],result=altered)
        self.assertEqual(0,result['probable_bibliography_navigation_page_occurrences_in_separate_group'])
        self.assertFalse(result['possible_bibliography_navigation_excerpts_separate_from_source_passages'][0]['independent_physical_PDF_page_verified'])
        self.assertEqual([2,1],[z['physical_PDF_page_validation']['page'] for z in result['source_excerpt_candidates']])

    def test_optional_toc_independent_of_bibliography(self):
        case=original(entry(TOC,8),entry(BODY1,2),entry(BODY2,1))
        result,kwargs=self.run_accepted(extra=['--separate-probable-toc'],result=case)
        self.assertEqual(kwargs['top'],3)
        self.assertEqual([8],[v['physical_PDF_page_validation']['page']
                              for v in result['possible_toc_navigation_excerpts_separate_from_source_passages']])
        self.assertEqual([2,1],[v['physical_PDF_page_validation']['page']
                                for v in result['source_excerpt_candidates']])
        self.assertFalse(result['separate_probable_references_requested'])

    def test_reference_and_toc_flags_can_coexist_with_exact_verified_page_grouping(self):
        case=original(entry(TOC,8),entry(BIB,11),entry(BODY2,1))
        self.args[self.args.index('2')]='1'
        result,options=self.run_accepted(
            extra=['--separate-probable-references','--separate-probable-toc'],result=case)
        self.assertEqual(options['top'],3)
        self.assertEqual([1],[v['physical_PDF_page_validation']['page']
                              for v in result['source_excerpt_candidates']])
        self.assertEqual([8],[v['physical_PDF_page_validation']['page']
                              for v in result['possible_toc_navigation_excerpts_separate_from_source_passages']])
        self.assertEqual([11],[v['physical_PDF_page_validation']['page']
                              for v in result['possible_bibliography_navigation_excerpts_separate_from_source_passages']])

    def test_role_budget_over_three_rejected_before_source_read(self):
        self.args[self.args.index('2')]='4'
        with (patch.object(sys,'argv',self.args+['--separate-probable-references']),
              patch.object(app,'search_large_original_source') as reader,
              patch.object(app,'safe_private_result_path') as validate):
            with self.assertRaisesRegex(ValueError,'1-3 primary'):
                app.main()
        reader.assert_not_called();validate.assert_not_called()
        self.assertFalse(self.file.exists())

    def test_overlong_bibliography_excerpt_budget_rejected_before_source_read(self):
        with (patch.object(sys,'argv',self.args+['--separate-probable-references',
                                                '--snippet-characters','2001']),
              patch.object(app,'search_large_original_source') as reader):
            with self.assertRaisesRegex(ValueError,'2000'):
                app.main()
        reader.assert_not_called()
        self.assertFalse(self.file.exists())

    def test_unverified_original_hash_recheck_rejected_without_creating_file(self):
        case=deepcopy(self.base)
        case['complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query']=False
        with (patch.object(sys,'argv',self.args+['--separate-probable-references']),
              patch.object(app,'search_large_original_source',return_value=case),
              patch.object(app,'safe_private_result_path',return_value=self.file)):
            with self.assertRaisesRegex(ValueError,'unverified publisher'):
                app.main()
        self.assertFalse(self.file.exists())

    def test_corrupt_original_physical_page_tally_rejected_before_output(self):
        case=deepcopy(self.base)
        case['independently_physically_verified_publisher_PDF_pages']=1
        with (patch.object(sys,'argv',self.args+['--separate-probable-references']),
              patch.object(app,'search_large_original_source',return_value=case),
              patch.object(app,'safe_private_result_path',return_value=self.file)):
            with self.assertRaisesRegex(ValueError,'(count|tally)'):
                app.main()
        self.assertFalse(self.file.exists())

    def test_existing_private_evidence_not_overwritten_or_replayed(self):
        result,_=self.run_accepted(extra=['--separate-probable-references'])
        before=self.file.read_bytes()
        with (patch.object(sys,'argv',self.args+['--separate-probable-references']),
              patch.object(app,'search_large_original_source',return_value=deepcopy(self.base)),
              patch.object(app,'safe_private_result_path',return_value=self.file),
              patch('sys.stdout',new_callable=io.StringIO)):
            with self.assertRaises(FileExistsError):
                app.main()
        self.assertEqual(before,self.file.read_bytes())


if __name__=='__main__':
    unittest.main()
