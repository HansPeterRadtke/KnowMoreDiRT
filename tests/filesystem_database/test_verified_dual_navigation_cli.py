"""Dual-original CLI cannot write a file before independent proofs finish."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT=Path(__file__).resolve().parents[2]/'scripts/raspi_verified_dual_original_navigation.py'
assert SCRIPT.is_file()
spec=importlib.util.spec_from_file_location('verified_original_dual_cli_under_test',SCRIPT)
app=importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(app)


class SafePrivateCLI(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.file=self.root/'new-output.json'
        self.argv=['dual_cli','--query','What source says this?',
            '--top','3','--output',str(self.file)]

    @staticmethod
    def result():
        return {
            'schema':'kmd.optional_verified_source_and_catalog_parallel_navigation.v1',
            'query':'What source says this?',
            'native_source_passage_channel':[],
            'approved_original_metadata_channel':[],
            'catalog_only_original_count':0,
            'all_displayed_originals_final_rehashed_after_both_channels':True,
            'all_selected_native_chunk_spans_rehashed_again_after_both_channels':True,
            'selected_native_chunk_spans_revalidated_after_both_channels':0,
            'no_factual_answer_or_physical_page_citation_established':True,
            'unique_originals_native_first_then_catalog_fallback_not_fused_relevance':[],
        }

    def run_fake(self,result=None):
        if result is None:
            result=self.result()
        with (patch.object(sys,'argv',self.argv),
              patch.object(app,'navigation_query',return_value=result),
              patch.object(app,'safe_private_result_path',return_value=self.file),
              patch('sys.stdout',new_callable=io.StringIO)):
            app.main()

    def test_private_proof_saved_once_and_no_source_prose_or_fake_pages(self):
        self.run_fake()
        self.assertTrue(self.file.is_file())
        self.assertEqual(0,self.file.stat().st_mode&0o077)
        payload=json.loads(self.file.read_bytes())
        self.assertTrue(payload['all_displayed_originals_final_rehashed_after_both_channels'])
        self.assertTrue(payload['no_factual_answer_or_physical_page_citation_established'])
        self.assertNotIn('source_passage',payload)
        original=self.file.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_fake()
        self.assertEqual(original,self.file.read_bytes())

    def test_unverified_final_source_hash_fails_before_creating_file(self):
        result=self.result()
        result['all_displayed_originals_final_rehashed_after_both_channels']=False
        with self.assertRaisesRegex(ValueError,'final original'):
            self.run_fake(result)
        self.assertFalse(self.file.exists())

    def test_missing_final_current_native_chunk_rehash_flag_is_not_a_valid_result(self):
        result=self.result()
        result['all_selected_native_chunk_spans_rehashed_again_after_both_channels']=False
        with self.assertRaisesRegex(ValueError,'final original'):
            self.run_fake(result)
        self.assertFalse(self.file.exists())

    def test_database_locked_aborts_without_partial_citation(self):
        with (patch.object(sys,'argv',self.argv),
              patch.object(app,'navigation_query',
                           side_effect=sqlite3.OperationalError('database is locked')),
              patch.object(app,'safe_private_result_path',return_value=self.file)):
            with self.assertRaises(sqlite3.OperationalError):
                app.main()
        self.assertFalse(self.file.exists())

    def test_unsafe_output_path_rejected_before_any_query(self):
        with (patch.object(sys,'argv',self.argv),
              patch.object(app,'safe_private_result_path',side_effect=ValueError('outside protected private evidence area')),
              patch.object(app,'navigation_query') as run):
            with self.assertRaisesRegex(ValueError,'outside protected'):
                app.main()
            run.assert_not_called()
        self.assertFalse(self.file.exists())

    def test_explicit_current_scope_used_by_both_independent_channels(self):
        from file_system_catalog import verified_dual_navigation
        fake=types.ModuleType('knowledge_library_semantic_query')
        scope='ai-agents/tool-using-agents-2026/'
        fake.search=lambda *args,**kwargs:{'query':args[0],'native_scope':kwargs.get('path_prefix')}
        with (patch.dict(sys.modules,{'knowledge_library_semantic_query':fake}),
              patch.object(app,'search_original_catalog',
                           side_effect=lambda **kw:{'query':kw['query'],'catalog_scope':kw['path_prefix']}),
              patch.object(app,'combine_verified_navigation',
                           side_effect=lambda **kw: {'scopes':[kw['native']['native_scope'],
                                                                 kw['catalog']['catalog_scope']]}),
              patch.object(app,'final_rehash_selected_originals',
                           side_effect=lambda combined,**kw:{
                               **combined,'all_displayed_originals_final_rehashed_after_both_channels':True})):
            result=app.navigation_query(query='Check current agent original',
                   top=4,path_prefix=scope,max_original_mib=96)
        self.assertEqual([scope,scope],result['scopes'])
        self.assertEqual(96,result['maximum_streamed_publisher_original_mib_per_document'])
        self.assertTrue(result['native_and_approved_metadata_kept_as_independent_ranks'])

    def test_invalid_budget_refuses_model_dispatch(self):
        with self.assertRaisesRegex(ValueError,'unbounded'):
            app.navigation_query(query='Exact bounded original',top=True,
                   path_prefix=None,max_original_mib=64)
        with self.assertRaisesRegex(ValueError,'unbounded'):
            app.navigation_query(query='Exact bounded original',top=4,
                   path_prefix=None,max_original_mib=257)


if __name__ == '__main__':
    unittest.main()
