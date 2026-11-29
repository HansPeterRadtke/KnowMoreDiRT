"""No unverified source fallback, revision mismatch, or false page citation."""
from __future__ import annotations

from contextlib import closing
import copy
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from file_system_catalog.approved_original_catalog_discovery import AcquiredOriginal
from file_system_catalog import verified_dual_navigation as target

Q = 'Which agent work looks polished but remains unresolved?'
A = 'ai-agents/tool-using-agents-2026/pressure.pdf'
B = 'ai-agents/tool-using-agents-2026/other.pdf'
S1 = 'a'*64
S2 = 'b'*64
D1 = 'c'*64


def native_row(path=A, source=S1, file_id=20, passage='Source text evidence',
               chunk_id='chunk-101'):
    return dict(original_path=path, original_source_sha256=source,
                kmd_original_file_entry_id=file_id,
                source_passage=passage,
                source_passage_sha256=hashlib.sha256(passage.encode()).hexdigest(),
                kmd_native_chunk_id=chunk_id,
                exact_passage_hash_verified=True)


def native(rows=None):
    if rows is None:
        rows=[native_row()]
    return {
        'query':Q,
        'database':'Original KnowMoreDiRT FileDB (single canonical semantic database)',
        'results':rows,'count':len(rows),
        'final_current_original_source_revision_check':{
            'cross_store_immutable_generation_pinned':False,
            'full_publisher_original_and_current_derivative_SHA_rechecked':True,
            'source_map_and_native_chunk_rechecked_after_physical_SHA':True,
        }
    }


def metadata_row(path=B, source=S2, file_id=32, rank=1, extracted=True):
    return {
        'metadata_rank':rank,
        'original_path':path,
        'original_sha256':source,
        'native_original_file_id':file_id,
        'approved_catalog_title_navigation_only':'Original Author Book',
        'source_map_extraction_status':'complete' if extracted else 'error',
        'current_derivative_sha256':D1 if extracted else None,
        'original_publisher_bytes_rehashed_and_completed_acquisition_receipt_matched':True,
        'source_map_original_revision_and_native_file_id_verified':True,
        'physical_PDF_page_verified':False,
        'factual_answer_verified':False,
    }


def catalog(rows=None):
    if rows is None:
        rows=[metadata_row()]
    return {
        'query':Q,
        'query_sha256':hashlib.sha256(Q.encode()).hexdigest(),
        'schema':'kmd.optional_approved_original_catalog_metadata_navigation.v1',
        'source_originals':rows,
        'approved_catalog_sha256_unchanged_during_search':'c'*64,
        'approved_acquisition_ledger_sha256_unchanged_during_search':'d'*64,
        'all_selected_originals_rehashed_and_native_ID_rechecked_after_search':True,
        'cross_store_immutable_atomic_generation_pinned':False,
    }


def combine(n=None, c=None, query=Q, top=5):
    return target.combine_verified_navigation(
        native=n if n is not None else native(),
        catalog=c if c is not None else catalog(),
        query=query, top=top)


class ChannelTruthTests(unittest.TestCase):
    def test_semantic_miss_recovered_only_as_metadata_navigation(self):
        value=combine()
        self.assertEqual([A,B],[x['original_path'] for x in
            value['unique_originals_native_first_then_catalog_fallback_not_fused_relevance']])
        self.assertEqual(1,value['catalog_only_original_count'])
        self.assertIsNone(value['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'][1]['native_passage_rank'])
        self.assertEqual(1,value['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'][1]['metadata_document_rank'])
        self.assertTrue(value['source_map_and_native_FileDB_cross_store_atomic_generation_pinned'] is False)
        self.assertTrue(value['no_factual_answer_or_physical_page_citation_established'])
        self.assertFalse(value['all_displayed_originals_final_rehashed_after_both_channels'])
        self.assertNotIn("'source_passage':",str(value))
        self.assertNotIn('Source text evidence',str(value))

    def test_same_document_both_sources_one_union_no_fake_fusion(self):
        value=combine(c=catalog([metadata_row(path=A,source=S1,file_id=20)]))
        self.assertEqual(0,value['catalog_only_original_count'])
        self.assertEqual([A],[x['original_path'] for x in
            value['unique_originals_native_first_then_catalog_fallback_not_fused_relevance']])
        self.assertEqual('native_source_passage_and_approved_metadata',
                         value['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'][0]['retrieval_channels'])

    def test_duplicate_native_passages_count_only_one_original(self):
        n=native([native_row(),native_row(passage='Further passage',chunk_id='chunk-102')])
        value=combine(n=n)
        self.assertEqual(1,len(value['native_source_passage_channel']))
        self.assertEqual(2,value['native_source_passage_channel'][0]['matching_verified_native_passage_count'])

    def test_native_passage_rank_preserves_actual_rank(self):
        n=native([native_row(path=B,source=S2,file_id=32),
                  native_row(path=A,source=S1,file_id=20)])
        value=combine(n=n,c=catalog([]))
        self.assertEqual([1,2],[x['native_passage_rank'] for x in value['native_source_passage_channel']])

    def test_empty_native_with_visual_original_metadata_only(self):
        value=combine(n=native([]),c=catalog([metadata_row(extracted=False)]))
        self.assertEqual(1,value['catalog_only_original_count'])
        self.assertFalse(value['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'][0]['source_text_available'])
        self.assertEqual(0,len(value['native_source_passage_channel']))

    def test_empty_both_channels_is_honest_not_corpus_absence(self):
        value=combine(n=native([]),c=catalog([]))
        self.assertEqual([],value['unique_originals_native_first_then_catalog_fallback_not_fused_relevance'])
        self.assertTrue(value['no_factual_answer_or_physical_page_citation_established'])

    def test_same_original_mismatched_file_id_fails(self):
        with self.assertRaisesRegex(ValueError,'disagree'):
            combine(c=catalog([metadata_row(path=A,source=S1,file_id=42)]))

    def test_same_original_mismatched_sha_fails(self):
        with self.assertRaisesRegex(ValueError,'disagree'):
            combine(c=catalog([metadata_row(path=A,source=S2,file_id=20)]))

    def test_native_source_lacks_extraction_but_has_passage_fails(self):
        with self.assertRaisesRegex(ValueError,'disagree'):
            combine(c=catalog([metadata_row(path=A,source=S1,file_id=20,extracted=False)]))

    def test_native_two_passages_conflicting_origins_fail(self):
        n=native([native_row(),native_row(source=S2,chunk_id='chunk-102')])
        with self.assertRaisesRegex(ValueError,'disagree'):
            combine(n=n)

    def test_native_two_passages_conflicting_ids_fail(self):
        n=native([native_row(),native_row(file_id=31,chunk_id='chunk-102')])
        with self.assertRaisesRegex(ValueError,'disagree'):
            combine(n=n)

    def test_native_passage_hash_changed_fails(self):
        n=native()
        n['results'][0]['source_passage_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'passage'):
            combine(n=n)

    def test_native_passage_hash_flag_false_fails(self):
        n=native()
        n['results'][0]['exact_passage_hash_verified']=False
        with self.assertRaisesRegex(ValueError,'passage'):
            combine(n=n)

    def test_native_source_proof_not_rechecked_fails(self):
        n=native()
        n['final_current_original_source_revision_check']['source_map_and_native_chunk_rechecked_after_physical_SHA']=False
        with self.assertRaisesRegex(ValueError,'proof'):
            combine(n=n)

    def test_native_claims_atomic_cross_store_fails(self):
        n=native()
        n['final_current_original_source_revision_check']['cross_store_immutable_generation_pinned']=True
        with self.assertRaisesRegex(ValueError,'proof'):
            combine(n=n)

    def test_query_text_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'schemas'):
            combine(query='Different source question')

    def test_catalog_query_sha_mismatch_rejected(self):
        c=catalog()
        c['query_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'catalog source'):
            combine(c=c)

    def test_catalog_approved_original_flag_false_rejected(self):
        c=catalog()
        c['all_selected_originals_rehashed_and_native_ID_rechecked_after_search']=False
        with self.assertRaisesRegex(ValueError,'catalog source'):
            combine(c=c)

    def test_catalog_atomic_cross_store_flag_true_rejected(self):
        c=catalog()
        c['cross_store_immutable_atomic_generation_pinned']=True
        with self.assertRaisesRegex(ValueError,'catalog source'):
            combine(c=c)

    def test_metadata_missing_real_publisher_original_hash_rejected(self):
        c=catalog()
        c['source_originals'][0]['original_publisher_bytes_rehashed_and_completed_acquisition_receipt_matched']=False
        with self.assertRaisesRegex(ValueError,'metadata'):
            combine(c=c)

    def test_metadata_physical_page_claim_without_original_proof_rejected(self):
        c=catalog()
        c['source_originals'][0]['physical_PDF_page_verified']=True
        with self.assertRaisesRegex(ValueError,'metadata'):
            combine(c=c)

    def test_metadata_factual_answer_claim_rejected(self):
        c=catalog()
        c['source_originals'][0]['factual_answer_verified']=True
        with self.assertRaisesRegex(ValueError,'metadata'):
            combine(c=c)

    def test_duplicate_metadata_source_identity_rejected(self):
        c=catalog([metadata_row(),metadata_row(rank=2)])
        with self.assertRaisesRegex(ValueError,'metadata'):
            combine(c=c)

    def test_metadata_rank_gap_rejected(self):
        c=catalog([metadata_row(rank=2)])
        with self.assertRaisesRegex(ValueError,'metadata'):
            combine(c=c)

    def test_original_path_traversal_rejected(self):
        n=native([native_row(path='../other-person')])
        with self.assertRaisesRegex(ValueError,'unsafe original'):
            combine(n=n)

    def test_catalog_invalid_extraction_hash_rejected(self):
        c=catalog()
        c['source_originals'][0]['current_derivative_sha256']='bad'
        with self.assertRaisesRegex(ValueError,'SHA'):
            combine(c=c)

    def test_catalog_failed_extraction_with_forged_text_hash_rejected(self):
        c=catalog([metadata_row(extracted=False)])
        c['source_originals'][0]['current_derivative_sha256']=D1
        with self.assertRaisesRegex(ValueError,'derivative'):
            combine(c=c)

    def test_boolean_original_id_and_boolean_limit_rejected(self):
        n=native()
        n['results'][0]['kmd_original_file_entry_id']=True
        with self.assertRaisesRegex(ValueError,'identity'):
            combine(n=n)
        with self.assertRaisesRegex(ValueError,'schemas'):
            combine(top=True)

    def test_oversized_untrusted_passage_rejected(self):
        n=native([native_row(passage='a'*(128*1024+1))])
        with self.assertRaisesRegex(ValueError,'passage'):
            combine(n=n)


class FinalOriginalRehashTests(unittest.TestCase):
    def setUp(self):
        self.chunk_span_mock=patch.object(target,'verify_current_native_chunk_spans',return_value=1)
        self.chunk_span_mock.start()
        self.addCleanup(self.chunk_span_mock.stop)
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.catalog=self.root/'catalog.json'
        self.ledger=self.root/'ledger.json'
        self.catalog.write_text('{"sources":[]}')
        self.ledger.write_text('{"items":[]}')
        self.combined=combine()
        self.approved={
            A:AcquiredOriginal(A,'Agent Original',{'rights_note':'approved research'},S1,512),
            B:AcquiredOriginal(B,'Other Original',{'rights_note':'approved research'},S2,128)
        }
        self.original_root=self.root/'originals'
        self.original_root.mkdir()
        self.derived=self.root/'derived'
        self.derived.mkdir()

    def fake_verified(self,item,**kwargs):
        return {
            'original_sha256':item.sha256,
            'native_original_file_id':20 if item.path==A else 32,
            'original_size_bytes':item.size,
            'source_map_extraction_status':'complete',
            'current_derivative_sha256':D1,
        }

    def check(self,combined=None,max_original_mib=96):
        with (patch.object(target,'_load_acquired',return_value=(list(self.approved.values()),{})),
              patch.object(target,'_read_only',side_effect=lambda _:sqlite3.connect(':memory:')),
              patch.object(target,'verify_original_identity',side_effect=self.fake_verified)):
            return target.final_rehash_selected_originals(
                self.combined if combined is None else combined,
                source_catalog=self.catalog,acquired_ledger=self.ledger,
                original_root=self.original_root,derived_root=self.derived,
                source_map=self.root/'source.sqlite',native_db=self.root/'native.sqlite',
                max_original_mib=max_original_mib)

    def test_rehash_all_selected_originals_including_catalog_only(self):
        result=self.check()
        self.assertTrue(result['all_displayed_originals_final_rehashed_after_both_channels'])
        self.assertEqual([A,B],[x['original_path'] for x in result['final_current_approved_original_source_proofs']])
        self.assertFalse(result['source_map_and_native_FileDB_cross_store_atomic_generation_pinned'])
        self.assertFalse(result['new_persistent_index_or_model_downloaded'])

    def test_rehash_stale_publisher_revision_rejected(self):
        def change(item,**kw):
            proof=self.fake_verified(item,**kw)
            if item.path==B:proof['original_sha256']='f'*64
            return proof
        with (patch.object(target,'_load_acquired',return_value=(list(self.approved.values()),{})),
              patch.object(target,'_read_only',side_effect=lambda _:sqlite3.connect(':memory:')),
              patch.object(target,'verify_original_identity',side_effect=change)):
            with self.assertRaisesRegex(ValueError,'changed'):
                target.final_rehash_selected_originals(self.combined,
                    source_catalog=self.catalog,acquired_ledger=self.ledger,
                    original_root=self.original_root,derived_root=self.derived,
                    source_map=self.root/'s',native_db=self.root/'n')

    def test_rehash_changed_native_id_rejected(self):
        def changed(item,**kw):
            proof=self.fake_verified(item,**kw)
            proof['native_original_file_id']=99
            return proof
        with patch.object(target,'verify_original_identity',side_effect=changed):
            with (patch.object(target,'_load_acquired',return_value=(list(self.approved.values()),{})),
                  patch.object(target,'_read_only',side_effect=lambda _:sqlite3.connect(':memory:'))):
                with self.assertRaisesRegex(ValueError,'changed'):
                    target.final_rehash_selected_originals(self.combined,
                        source_catalog=self.catalog,acquired_ledger=self.ledger,
                        original_root=self.original_root,derived_root=self.derived,
                        source_map=self.root/'s',native_db=self.root/'n')

    def test_rehash_catalog_derivative_revision_changed_fails_closed(self):
        def changed(item,**kwargs):
            proof=self.fake_verified(item,**kwargs)
            if item.path==B:
                proof['current_derivative_sha256']='e'*64
            return proof
        with (patch.object(target,'_load_acquired',return_value=(list(self.approved.values()),{})),
              patch.object(target,'_read_only',side_effect=lambda _:sqlite3.connect(':memory:')),
              patch.object(target,'verify_original_identity',side_effect=changed)):
            with self.assertRaisesRegex(ValueError,'changed'):
                target.final_rehash_selected_originals(self.combined,
                    source_catalog=self.catalog,acquired_ledger=self.ledger,
                    original_root=self.original_root,derived_root=self.derived,
                    source_map=self.root/'s',native_db=self.root/'n')

    def test_rehash_catalog_extraction_state_upgrade_fails_closed(self):
        c=combine(n=native([]),c=catalog([metadata_row(extracted=False)]))
        def changed(item,**kwargs):
            proof=self.fake_verified(item,**kwargs)
            proof['source_map_extraction_status']='complete'
            return proof
        with (patch.object(target,'_load_acquired',return_value=(list(self.approved.values()),{})),
              patch.object(target,'_read_only',side_effect=lambda _:sqlite3.connect(':memory:')),
              patch.object(target,'verify_original_identity',side_effect=changed)):
            with self.assertRaisesRegex(ValueError,'changed'):
                target.final_rehash_selected_originals(c,
                    source_catalog=self.catalog,acquired_ledger=self.ledger,
                    original_root=self.original_root,derived_root=self.derived,
                    source_map=self.root/'s',native_db=self.root/'n')

    def test_rehash_rights_missing_rejected(self):
        self.approved[B]=AcquiredOriginal(B,'Denied',{'rights_note':''},S2,128)
        with self.assertRaisesRegex(ValueError,'unapproved'):
            self.check()

    def test_rehash_oversized_source_fails_closed(self):
        self.approved[B]=AcquiredOriginal(B,'Large',{'rights_note':'approved'},S2,97*1024*1024)
        with self.assertRaisesRegex(ValueError,'over-budget'):
            self.check(max_original_mib=96)

    def test_rehash_missing_catalog_original_fails_closed(self):
        del self.approved[B]
        with self.assertRaisesRegex(ValueError,'unapproved'):
            self.check()

    def test_rehash_extraction_status_changed_fails_closed(self):
        def downgraded(item,**kw):
            result=self.fake_verified(item,**kw)
            if item.path==B:result['source_map_extraction_status']='error'
            return result
        with (patch.object(target,'_load_acquired',return_value=(list(self.approved.values()),{})),
              patch.object(target,'_read_only',side_effect=lambda _:sqlite3.connect(':memory:')),
              patch.object(target,'verify_original_identity',side_effect=downgraded)):
            with self.assertRaisesRegex(ValueError,'changed'):
                target.final_rehash_selected_originals(self.combined,
                    source_catalog=self.catalog,acquired_ledger=self.ledger,
                    original_root=self.original_root,derived_root=self.derived,
                    source_map=self.root/'s',native_db=self.root/'n')

    def test_rehash_approved_catalog_changes_during_query_rejected(self):
        hashes=[hashlib.sha256(self.catalog.read_bytes()).hexdigest(),
                hashlib.sha256(self.ledger.read_bytes()).hexdigest()]
        calls=[0]
        def sha(path):
            calls[0]+=1
            if calls[0]==3:return 'f'*64
            return hashes[0] if path==self.catalog else hashes[1]
        with patch.object(target,'sha_file',side_effect=sha):
            with self.assertRaisesRegex(ValueError,'acquisition changed'):
                self.check()

    def test_rehash_rejects_untrusted_unsafe_source_budget_and_wrong_schema(self):
        with self.assertRaisesRegex(ValueError,'budget'):
            self.check(max_original_mib=257)
        c=copy.deepcopy(self.combined)
        c['schema']='fabricated'
        with self.assertRaisesRegex(ValueError,'budget'):
            self.check(combined=c)



class CurrentNativeSourceByteSpanTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.derivative_root=self.root/'derived'
        self.derivative_root.mkdir()
        self.path='ai-agents/tool-using-agents-2026/pressure.pdf'
        self.original_sha='a'*64
        self.native_file_id=20
        self.text='[[SOURCE UNIT: PDF page 3]]\nHello genuine current publisher passage.\n'
        self.start=self.text.index('Hello')
        self.end=self.start+len('Hello genuine current publisher passage.')
        self.chunk_sha=hashlib.sha256(self.text[self.start:self.end].encode()).hexdigest()
        self.derived_sha=hashlib.sha256(self.text.encode()).hexdigest()
        self.derived=self.derivative_root/'doc.txt'
        self.derived.write_text(self.text,encoding='utf-8')
        self.sm=sqlite3.connect(':memory:')
        self.native=sqlite3.connect(':memory:')
        self.units=sqlite3.connect(':memory:')
        self.unit_root=self.root/'units'
        self.unit_root.mkdir()
        self.unit_file=self.unit_root/'staged.txt'
        self.unit_file.write_text(self.text,encoding='utf-8')
        self.unit_sha=hashlib.sha256(self.unit_file.read_bytes()).hexdigest()
        self.addCleanup(self.sm.close)
        self.addCleanup(self.native.close)
        self.addCleanup(self.units.close)
        self.sm.execute('CREATE TABLE originals(source_path TEXT,source_sha256 TEXT,derived_sha256 TEXT,derived_path TEXT,status TEXT)')
        self.sm.execute('INSERT INTO originals VALUES (?,?,?,?,?)',
                        (self.path,self.original_sha,self.derived_sha,'doc.txt','complete'))
        self.native.execute('CREATE TABLE content_chunks(chunk_id TEXT,filesystem_entry_id INTEGER,start_char INTEGER,end_char INTEGER,text_sha256 TEXT,content_sha256 TEXT,content_object_id TEXT,collection_id TEXT,chunk_index INTEGER)')
        self.native.execute('INSERT INTO content_chunks VALUES (?,?,?,?,?,?,?,?,?)',
            ('chunk-101',self.native_file_id,self.start,self.end,
             self.chunk_sha,self.original_sha,'sha256:'+self.unit_sha,
             'raspi-original-books-semantic-content-v1:overview',500100))
        self.units.execute('CREATE TABLE units(unit_path TEXT,original_path TEXT,original_sha256 TEXT,mode TEXT,unit_sha256 TEXT,bytes INTEGER)')
        self.units.execute('INSERT INTO units VALUES (?,?,?,?,?,?)',
            ('staged.txt',self.path,self.original_sha,'overview',
             self.unit_sha,self.unit_file.stat().st_size))
        self.sm.commit()
        self.native.commit()
        self.units.commit()
        self.sm.execute('PRAGMA query_only=ON')
        self.native.execute('PRAGMA query_only=ON')
        self.units.execute('PRAGMA query_only=ON')

    def check(self,chunks=None,expected_derived=None):
        return target.verify_current_native_chunk_spans(
            path=self.path,
            expected_original_sha256=self.original_sha,
            expected_derived_sha256=self.derived_sha if expected_derived is None else expected_derived,
            expected_native_file_id=self.native_file_id,
            chunks=[{'native_chunk_id':'chunk-101','source_passage_sha256':self.chunk_sha}]
                   if chunks is None else chunks,
            derived_root=self.derivative_root,
            source_map=self.sm,native=self.native,
            unit_db=self.units,unit_root=self.unit_root)

    def mutate(self,connection,sql,args=()):
        connection.execute('PRAGMA query_only=OFF')
        connection.execute(sql,args)
        connection.commit()
        connection.execute('PRAGMA query_only=ON')

    def test_current_original_derivative_and_native_chunk_span_hash_pass(self):
        self.assertEqual(1,self.check())

    def test_stale_source_map_derivative_generation_rejected(self):
        self.mutate(self.sm,'UPDATE originals SET derived_sha256=?',('f'*64,))
        with self.assertRaisesRegex(ValueError,'source revision changed'):
            self.check()

    def test_stale_current_extracted_derivative_bytes_rejected(self):
        self.derived.write_text(self.text+' Changed after last query',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'derivative changed'):
            self.check()

    def test_native_chunk_digest_changes_after_original_lookup_rejected(self):
        self.mutate(self.native,'UPDATE content_chunks SET text_sha256=?',('f'*64,))
        with self.assertRaisesRegex(ValueError,'native source passage'):
            self.check()

    def test_native_chunk_original_file_id_changes_after_query_rejected(self):
        self.mutate(self.native,'UPDATE content_chunks SET filesystem_entry_id=?',(21,))
        with self.assertRaisesRegex(ValueError,'native source passage'):
            self.check()

    def test_native_chunk_source_original_sha_changes_rejected(self):
        self.mutate(self.native,'UPDATE content_chunks SET content_sha256=?',('f'*64,))
        with self.assertRaisesRegex(ValueError,'native source passage'):
            self.check()

    def test_native_chunk_char_offsets_change_rejected(self):
        self.mutate(self.native,'UPDATE content_chunks SET end_char=?',(self.end-1,))
        with self.assertRaisesRegex(ValueError,'native source passage'):
            self.check()

    def test_native_chunk_missing_from_file_db_rejected(self):
        self.mutate(self.native,'DELETE FROM content_chunks')
        with self.assertRaisesRegex(ValueError,'no longer unique'):
            self.check()

    def test_duplicate_native_chunk_proof_not_counted_twice(self):
        chunk={'native_chunk_id':'chunk-101','source_passage_sha256':self.chunk_sha}
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.check(chunks=[chunk,chunk])

    def test_fake_native_chunk_id_rejected(self):
        with self.assertRaisesRegex(ValueError,'no longer unique'):
            self.check(chunks=[{'native_chunk_id':'forged','source_passage_sha256':self.chunk_sha}])

    def test_untrusted_writable_source_map_cannot_validate_final_proof(self):
        self.sm.execute('PRAGMA query_only=OFF')
        with self.assertRaisesRegex(ValueError,'writable'):
            self.check()

    def test_non_utf8_current_derivative_rejected(self):
        self.derived.write_bytes(b'\xff\xfe')
        newhash=hashlib.sha256(b'\xff\xfe').hexdigest()
        self.mutate(self.sm,'UPDATE originals SET derived_sha256=?',(newhash,))
        with self.assertRaisesRegex(ValueError,'not valid UTF-8'):
            self.check(expected_derived=newhash)

    def test_current_direct_source_indentation_shift_plus_one_exact_hash_accepted(self):
        self.mutate(self.native,'UPDATE content_chunks SET start_char=?,end_char=?',
                    (self.start-1,self.end-1))
        self.assertEqual(1,self.check())

    def test_old_legacy_source_unit_backing_hash_checked_not_full_derivative_offsets(self):
        self.mutate(self.native,'UPDATE content_chunks SET chunk_index=?',(0,))
        self.assertEqual(1,self.check())

    def test_legacy_source_unit_changed_bytes_fails_closed(self):
        self.mutate(self.native,'UPDATE content_chunks SET chunk_index=?',(0,))
        self.unit_file.write_text(self.text+'changed',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'size changed'):
            self.check()

    def test_legacy_source_unit_manifest_unapproved_original_sha_rejected(self):
        self.mutate(self.native,'UPDATE content_chunks SET chunk_index=?',(0,))
        self.mutate(self.units,'UPDATE units SET original_sha256=?',('f'*64,))
        with self.assertRaisesRegex(ValueError,'staged source unit'):
            self.check()

    def test_legacy_source_unit_wrong_original_path_fails_closed(self):
        self.mutate(self.native,'UPDATE content_chunks SET chunk_index=?',(0,))
        self.mutate(self.units,'UPDATE units SET original_path=?',('unrelated.pdf',))
        with self.assertRaisesRegex(ValueError,'staged source unit'):
            self.check()

    def test_staged_source_unit_missing_from_current_manifest_fails_closed(self):
        self.mutate(self.units,'DELETE FROM units')
        with self.assertRaisesRegex(ValueError,'no longer unique'):
            self.check()

    def test_unverified_large_native_offset_shift_beyond_source_reader_boundary_fails(self):
        self.mutate(self.native,'UPDATE content_chunks SET start_char=?,end_char=?',
                    (self.start-12,self.end-12))
        with self.assertRaisesRegex(ValueError,'exact current source bytes'):
            self.check()

    def test_native_unit_content_object_ref_changes_rejected(self):
        self.mutate(self.native,'UPDATE content_chunks SET content_object_id=?',
                    ('sha256:'+'e'*64,))
        with self.assertRaisesRegex(ValueError,'no longer unique'):
            self.check()

    def test_native_unit_mode_mismatch_against_collection_fails(self):
        self.mutate(self.units,'UPDATE units SET mode=?',('full',))
        with self.assertRaisesRegex(ValueError,'staged source unit'):
            self.check()

    def test_no_original_page_or_source_text_claim_from_native_span_proof(self):
        self.assertEqual(1,self.check())
        # Byte equality does not establish the physical PDF page or the
        # correctness of a generated sentence; separate original proof needed.


if __name__ == '__main__':
    unittest.main()
