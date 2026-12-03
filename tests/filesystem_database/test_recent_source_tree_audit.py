"""Real SQLite fixtures: full publisher + recursive native source graph checks."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from file_system_catalog.recent_source_tree_audit import audit_current_source_tree


def sha(v:bytes)->str:
    return hashlib.sha256(v).hexdigest()


class RecursiveTreeOriginalProofTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root=Path(temporary.name)
        self.original_root=root/'orig';self.original_root.mkdir()
        self.derivative_root=root/'text';self.derivative_root.mkdir()
        self.path='papers/original.html'
        orig=self.original_root/self.path;orig.parent.mkdir()
        orig.write_text('<html><p>Official publisher text, with independent original SHA.</p></html>')
        self.o_sha=sha(orig.read_bytes())
        self.dpath='papers/original.txt'
        der=self.derivative_root/self.dpath;der.parent.mkdir()
        self.text='[[SOURCE UNIT: HTML original publisher document]]\n'+('A measured original-source statement about shading and material parameters. ' * 6)
        der.write_text(self.text)
        self.d_sha=sha(der.read_bytes())
        self.receipts={self.path:self.o_sha}
        self.sm=sqlite3.connect(':memory:')
        self.db=sqlite3.connect(root/'native.sqlite3')
        self.addCleanup(self.sm.close);self.addCleanup(self.db.close)
        self.sm.execute('CREATE TABLE originals(source_path TEXT,source_sha256 TEXT,derived_sha256 TEXT,derived_path TEXT,status TEXT,original_bytes INTEGER)')
        self.sm.execute('INSERT INTO originals VALUES (?,?,?,?,?,?)',(self.path,self.o_sha,self.d_sha,self.dpath,'complete',orig.stat().st_size))
        self.sm.execute('ALTER TABLE originals ADD COLUMN original_url TEXT')
        self.sm.execute('UPDATE originals SET original_url=?',('https://docs.example.org/manual/en/4.5/papers/original.html',))
        self.db.execute('CREATE TABLE filesystem_entries(id INTEGER,relative_path_display TEXT,entry_type TEXT)')
        self.db.execute('INSERT INTO filesystem_entries VALUES(?,?,?)',(7,self.path,'file'))
        self.db.execute('CREATE TABLE content_chunks(chunk_id TEXT,filesystem_entry_id INTEGER,collection_id TEXT,start_char INTEGER,end_char INTEGER,text_sha256 TEXT,content_sha256 TEXT,content_object_id TEXT)')
        self.db.execute('CREATE TABLE content_representations(chunk_id TEXT,prompt_version TEXT,analysis_status TEXT,representation_kind TEXT,representation_text TEXT,representation_text_sha256 TEXT,embedding_blob BLOB,embedding_sha256 TEXT,generation_json TEXT,embedding_model TEXT,embedding_dimension INTEGER,embedding_dtype TEXT,embedding_norm REAL,representation_id TEXT)')
        cut=len(self.text)//2
        self.add_node('leaf1',0,cut,'summary',0,[])
        self.add_node('leaf2',cut,len(self.text),'summary',0,[])
        self.add_node('root',0,len(self.text),'summary_long',1,['leaf1','leaf2'])

    def add_node(self,name,start,end,kind,level,children,*,origin=None,derived=None):
        text='Source-linked summary '+name
        embed=bytes([len(name)])*40
        g={'original_sha256':origin or self.o_sha,'derived_sha256':derived or self.d_sha,
           'source_tree_sha256':derived or self.d_sha,'source_start_char':start,'source_end_char':end,
           'source_passage_sha256':sha(self.text[start:end].encode()),'summary_sha256':sha(text.encode()),
           'node_id':name,'summary_level':level,'children':children}
        self.db.execute('INSERT INTO content_chunks VALUES (?,?,?,?,?,?,?,?)',(
            name,7,'native:summary',start,end,sha(self.text[start:end].encode()),origin or self.o_sha,'sha256:'+(derived or self.d_sha)))
        self.db.execute('INSERT INTO content_representations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(
            name,'kmd-hierarchical-source-summary-v1','complete',kind,text,sha(text.encode()),embed,sha(embed),json.dumps(g),
            'independent-test-embedding',20,'float16',1.0,'representation-'+name))

    def check(self,**options):
        return audit_current_source_tree(original_path=options.pop('original_path',self.path),
                                         source_map=self.sm,native_db=self.db,
                                         original_root=self.original_root,derivative_root=self.derivative_root,
                                         completed_receipts=options.pop('completed_receipts',self.receipts),
                                         **options)

    def update_generation(self,node,mutate):
        raw=self.db.execute('SELECT generation_json FROM content_representations WHERE chunk_id=?',(node,)).fetchone()[0]
        g=json.loads(raw);mutate(g)
        self.db.execute('UPDATE content_representations SET generation_json=? WHERE chunk_id=?',(json.dumps(g),node))

    def test_real_publisher_byte_shas_native_source_children_coverage_and_embeddings(self):
        result=self.check()
        self.assertEqual(self.o_sha,result['publisher_original_sha256_reverified'])
        self.assertEqual(self.d_sha,result['derived_original_sha256_reverified'])
        self.assertEqual(len(self.text),result['derived_chars_checked'])
        self.assertEqual(3,result['current_native_summary_nodes_fully_verified'])
        self.assertEqual(1,result['maximum_recursive_level'])
        self.assertTrue(result['all_original_text_covered_by_recursive_summary_graph'])
        self.assertTrue(result['all_summary_nodes_source_spans_and_embeddings_reverified'])
        self.assertTrue(result['no_index_or_source_mutation'])
        self.assertIn('not model-summary factual accuracy',result['truth_scope'])

    def test_original_or_derived_full_bytes_changed_fail_closed(self):
        orig=self.original_root/self.path
        orig.write_bytes(orig.read_bytes()+b'new unverified paragraph')
        with self.assertRaisesRegex(ValueError,'bytes differ'):
            self.check()
        # Restore correctly rather than accepting any unrelated revision.
        orig.write_text('<html><p>Official publisher text, with independent original SHA.</p></html>')
        derivative=self.derivative_root/self.dpath
        derivative.write_text(self.text+'unverified trailing text')
        with self.assertRaisesRegex(ValueError,'extracted text differs'):
            self.check()
        derivative.write_text(self.text)
        self.assertEqual(3,self.check()['current_native_summary_nodes_fully_verified'])

    def test_changed_source_receipt_and_missing_map_source_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'approved receipt'):
            self.check(completed_receipts={})
        self.sm.execute("UPDATE originals SET status='error'")
        with self.assertRaisesRegex(ValueError,'unique current completed'):
            self.check()

    def test_missing_child_or_disconnected_root_is_not_complete(self):
        self.db.execute("DELETE FROM content_representations WHERE chunk_id='leaf2'")
        with self.assertRaisesRegex(ValueError,'missing child'):
            self.check()
        self.db.execute("DELETE FROM content_chunks WHERE chunk_id='leaf2'")
        self.update_generation('root',lambda g:g.update(children=['leaf1']))
        with self.assertRaisesRegex(ValueError,'do not cover complete parent'):
            self.check()

    def test_wrong_subtree_order_or_gap_invalidates_root(self):
        self.update_generation('root',lambda g:g.update(children=['leaf2','leaf1']))
        with self.assertRaisesRegex(ValueError,'not in source order'):
            self.check()
        self.update_generation('root',lambda g:g.update(children=['leaf1','leaf1']))
        with self.assertRaisesRegex(ValueError,'invalid, duplicated'):
            self.check()

    def test_altered_offsets_and_source_span_sha_are_rejected(self):
        self.update_generation('leaf1',lambda g:g.update(source_end_char=g['source_end_char']-1))
        with self.assertRaisesRegex(ValueError,'source span'):
            self.check()
        self.update_generation('leaf1',lambda g:g.update(source_end_char=len(self.text)//2))
        self.db.execute("UPDATE content_chunks SET text_sha256=? WHERE chunk_id='leaf1'",('0'*64,))
        with self.assertRaisesRegex(ValueError,'source span'):
            self.check()

    def test_embedding_and_generated_summary_mutation_fail_closed(self):
        self.db.execute("UPDATE content_representations SET embedding_blob=? WHERE chunk_id='leaf1'",(b'evilbytes',))
        with self.assertRaisesRegex(ValueError,'embedding digest/dimension/dtype/norm'):
            self.check()
        self.db.execute("UPDATE content_representations SET embedding_blob=? WHERE chunk_id='leaf1'",(bytes([5])*40,))
        self.db.execute("UPDATE content_representations SET representation_text=? WHERE chunk_id='root'",('altered',))
        with self.assertRaisesRegex(ValueError,'native summary content'):
            self.check()

    def test_embedding_dimension_dtype_norm_and_model_must_match_blob(self):
        for field,value in (('embedding_dimension',33),('embedding_dtype','float32'),
                            ('embedding_norm',-1.0),('embedding_norm',float('inf')),
                            ('embedding_model','')):
            with self.subTest(field=field,value=value):
                old=self.db.execute(f'SELECT {field} FROM content_representations WHERE chunk_id=?',('leaf1',)).fetchone()[0]
                self.db.execute(f'UPDATE content_representations SET {field}=? WHERE chunk_id=?',(value,'leaf1'))
                with self.assertRaisesRegex(ValueError,'embedding digest/dimension/dtype/norm'):
                    self.check()
                self.db.execute(f'UPDATE content_representations SET {field}=? WHERE chunk_id=?',(old,'leaf1'))
        self.assertEqual(3,self.check()['current_native_summary_nodes_fully_verified'])

    def test_full_root_missing_or_truncated_fails(self):
        self.db.execute("DELETE FROM content_representations WHERE chunk_id='root'")
        with self.assertRaisesRegex(ValueError,'complete-span root'):
            self.check()

    def test_only_completed_source_current_revision_counted_and_stale_skipped(self):
        self.add_node('older',0,len(self.text),'summary_long',1,[],origin='f'*64)
        result=self.check()
        self.assertEqual(3,result['current_native_summary_nodes_fully_verified'])
        self.assertEqual(1,result['historical_revision_nodes_not_counted_as_current'])

    def test_explicit_extended_original_SHA_guard_preserves_default_derived_memory_bound(self):
        from file_system_catalog.recent_source_tree_audit import (
            MAX_SOURCE_BYTES,MAX_EXTENDED_SOURCE_BYTES,MAX_DERIVED_BYTES,
        )
        self.assertEqual(64*1024*1024,MAX_SOURCE_BYTES)
        self.assertEqual(256*1024*1024,MAX_EXTENDED_SOURCE_BYTES)
        self.assertEqual(64*1024*1024,MAX_DERIVED_BYTES)
        # A caller may deliberately hash a larger publisher PDF using a
        # streaming descriptor, but the *derived* source read_bytes remains
        # bounded at the previous strict 64-MiB limit.
        proven=self.check(max_original_bytes=128*1024*1024)
        self.assertEqual(self.o_sha,proven['publisher_original_sha256_reverified'])
        self.assertTrue(proven['all_original_text_covered_by_recursive_summary_graph'])
        for invalid in (True,0,MAX_EXTENDED_SOURCE_BYTES+1,MAX_EXTENDED_SOURCE_BYTES*10):
            with self.subTest(max_original_bytes=invalid),self.assertRaisesRegex(ValueError,'limits required'):
                self.check(max_original_bytes=invalid)
        for invalid in (True,0,MAX_DERIVED_BYTES+1):
            with self.subTest(max_derived_bytes=invalid),self.assertRaisesRegex(ValueError,'limits required'):
                self.check(max_derived_bytes=invalid)

    def test_unsafe_original_path_symlink_and_bounded_size(self):
        with self.assertRaises(ValueError):
            self.check(original_path='../original.html')
        with self.assertRaises(ValueError):
            self.check(max_original_bytes=10)
        with self.assertRaises(ValueError):
            self.check(max_derived_bytes=5)
        original=self.original_root/self.path
        target=self.original_root/'target.html';target.write_bytes(original.read_bytes())
        original.unlink();original.symlink_to(target)
        with self.assertRaisesRegex(ValueError,'symlink'):
            self.check()


    def test_read_only_current_root_claim_review_uses_verified_graph(self):
        from scripts.raspi_summary_claim_evidence import reviewed_native_root
        review = reviewed_native_root(
            original_path=self.path, source_map=self.sm, native_db=self.db,
            original_root=self.original_root, derived_root=self.derivative_root,
            completed_receipts=self.receipts,
        )
        self.assertEqual(self.o_sha,review["original_sha256"])
        self.assertEqual(self.d_sha,review["derived_sha256"])
        self.assertEqual("root",review["current_native_root_id"])
        self.assertEqual(3,review["verified_complete_native_source_tree"][
            "current_native_summary_nodes_fully_verified"])
        self.assertTrue(review["original_and_native_tree_checked_again_after_review"])
        self.assertEqual(0,review["candidate_review"]["review_candidates"])
        self.assertFalse(review["source_visual_figure_or_table_reviewed"])
        self.assertTrue(review["cannot_automatically_establish_factual_truth"])

    def test_current_root_claim_review_rejects_changed_original_revision(self):
        from scripts.raspi_summary_claim_evidence import reviewed_native_root
        (self.original_root/self.path).write_text("UNAPPROVED CURRENT ORIGINAL")
        with self.assertRaisesRegex(ValueError,"bytes differ"):
            reviewed_native_root(
                original_path=self.path, source_map=self.sm, native_db=self.db,
                original_root=self.original_root,
                derived_root=self.derivative_root,
                completed_receipts=self.receipts,
            )


    def test_read_only_all_native_summary_nodes_preserve_exact_source_spans(self):
        from scripts.raspi_summary_claim_evidence import reviewed_native_root
        import hashlib
        report = reviewed_native_root(
            original_path=self.path, source_map=self.sm, native_db=self.db,
            original_root=self.original_root, derived_root=self.derivative_root,
            completed_receipts=self.receipts, all_nodes=True,
        )
        nodes = report["all_native_node_claim_reviews"]
        self.assertEqual(3, len(nodes))
        self.assertEqual(0, report["all_native_node_review_candidate_count"])
        self.assertEqual([0,0,1], [n["level"] for n in nodes])
        self.assertEqual(["summary","summary","summary_long"],[n["kind"] for n in nodes])
        for node in nodes:
            start,end=node["original_source_start_char"],node["original_source_end_char"]
            self.assertEqual(hashlib.sha256(self.text[start:end].encode()).hexdigest(),
                             node["original_source_span_sha256"])
            self.assertEqual((start,end),(node["claim_evidence"]["reviewed_source_start_char"],
                                          node["claim_evidence"]["reviewed_source_end_char"]))
        with self.assertRaisesRegex(ValueError,"exceeds bounded review"):
            reviewed_native_root(
                original_path=self.path, source_map=self.sm, native_db=self.db,
                original_root=self.original_root, derived_root=self.derivative_root,
                completed_receipts=self.receipts, all_nodes=True, maximum_reviewed_nodes=2,
            )


    def test_claim_review_rechecks_original_if_source_changes_during_scan(self):
        from unittest.mock import patch
        from file_system_catalog.summary_claim_evidence import scan_summary_claims
        from scripts.raspi_summary_claim_evidence import reviewed_native_root
        def mutate_after_first_verified_read(**kwargs):
            (self.derivative_root/self.dpath).write_text(self.text+"new unapproved trailing content")
            return scan_summary_claims(**kwargs)
        with patch("scripts.raspi_summary_claim_evidence.scan_summary_claims",
                   side_effect=mutate_after_first_verified_read):
            with self.assertRaisesRegex(ValueError,"extracted text differs"):
                reviewed_native_root(
                    original_path=self.path,source_map=self.sm,native_db=self.db,
                    original_root=self.original_root,derived_root=self.derivative_root,
                    completed_receipts=self.receipts,
                )

    def test_claim_review_rechecks_native_summary_if_root_changes_during_scan(self):
        from unittest.mock import patch
        from file_system_catalog.summary_claim_evidence import scan_summary_claims
        from scripts.raspi_summary_claim_evidence import reviewed_native_root
        def mutate_native_root(**kwargs):
            self.db.execute("UPDATE content_representations SET representation_text=? "
                            "WHERE chunk_id='root'",("UNVERIFIED MODEL OUTPUT",))
            return scan_summary_claims(**kwargs)
        with patch("scripts.raspi_summary_claim_evidence.scan_summary_claims",
                   side_effect=mutate_native_root):
            with self.assertRaisesRegex(ValueError,"native summary content differs"):
                reviewed_native_root(
                    original_path=self.path,source_map=self.sm,native_db=self.db,
                    original_root=self.original_root,derived_root=self.derivative_root,
                    completed_receipts=self.receipts,
                )



    def test_verified_original_lexical_summary_discovery_is_not_original_passage_proof(self):
        from scripts.raspi_source_verified_summary_discovery import (
            current_summary_roots, verified_original_discovery,
        )
        import json
        ledger=self.original_root/'_management/status.json'
        ledger.parent.mkdir()
        ledger.write_text(json.dumps({'items':[
            {'path':self.path,'status':'complete','sha256':self.o_sha}
        ]}))
        roots,metadata=current_summary_roots(self.sm,self.db)
        self.assertEqual(1,len(roots))
        self.assertEqual(self.path,roots[0][0])
        self.assertEqual(1,metadata['metadata_revision_matched_roots'])
        result=verified_original_discovery(
            query='Source linked summary root',
            source_map=self.sm,native_db=self.db,
            original_root=self.original_root,derived_root=self.derivative_root,
            ledger=ledger,limit=1,
        )
        self.assertEqual(1,result['originals_physically_verified_and_returned'])
        chosen=result['candidates'][0]
        self.assertEqual(self.path,chosen['original_path'])
        self.assertEqual(self.o_sha,chosen['original_sha256_reverified'])
        self.assertEqual(self.d_sha,chosen['derived_sha256_reverified'])
        self.assertEqual(3,chosen['all_current_native_summary_nodes_verified'])
        self.assertTrue(chosen['summary_words_only_locate_original_not_factual_proof'])
        self.assertFalse(chosen['source_citable_passage_verified_by_this_discovery'])
        self.assertFalse(result['cross_store_immutable_generation_pinned'])
        self.assertEqual(0,result['side_effects']['native_database_writes'])

    def test_summary_lexical_candidates_with_changed_original_are_dropped(self):
        from scripts.raspi_source_verified_summary_discovery import (
            verified_original_discovery,
        )
        import json
        ledger=self.original_root/'_management/status.json'
        ledger.parent.mkdir()
        ledger.write_text(json.dumps({'items':[
            {'path':self.path,'status':'complete','sha256':self.o_sha}
        ]}))
        (self.original_root/self.path).write_text('altered unapproved original')
        result=verified_original_discovery(
            query='Source linked summary root',
            source_map=self.sm,native_db=self.db,
            original_root=self.original_root,derived_root=self.derivative_root,
            ledger=ledger,limit=1,
        )
        self.assertEqual([],result['candidates'])
        self.assertEqual(1,len(result['unverified_candidates_dropped']))
        self.assertTrue(result['unverified_candidates_dropped'][0][
            'candidate_dropped_without_original_proof'])

    def test_ambiguous_or_modified_native_summary_not_used_in_ephemeral_index(self):
        from scripts.raspi_source_verified_summary_discovery import current_summary_roots
        self.db.execute("UPDATE content_representations SET representation_text=? "
                        "WHERE chunk_id='root'",("unverified overwritten summary",))
        with self.assertRaisesRegex(ValueError,'no current summary roots eligible'):
            current_summary_roots(self.sm,self.db)


    def test_current_summary_lexical_index_excludes_stale_source_metadata(self):
        from scripts.raspi_source_verified_summary_discovery import current_summary_roots
        self.sm.execute("UPDATE originals SET derived_sha256=?",
                        ('f'*64,))
        with self.assertRaisesRegex(ValueError,'no current summary roots eligible'):
            current_summary_roots(self.sm,self.db)


    def test_summary_lexical_source_verification_rejects_modified_embedding_blob(self):
        from scripts.raspi_source_verified_summary_discovery import verified_original_discovery
        import json
        ledger=self.original_root/'_management/status.json'
        ledger.parent.mkdir()
        ledger.write_text(json.dumps({'items':[
            {'path':self.path,'status':'complete','sha256':self.o_sha}
        ]}))
        self.db.execute("UPDATE content_representations SET embedding_blob=? "
                        "WHERE chunk_id='root'",(b'injected-unverified-native-embedding',))
        report=verified_original_discovery(
            query='Source linked summary root',source_map=self.sm,native_db=self.db,
            original_root=self.original_root,derived_root=self.derivative_root,
            ledger=ledger,limit=1,
        )
        self.assertEqual(0,report['originals_physically_verified_and_returned'])
        self.assertEqual([],report['candidates'])
        self.assertEqual(1,len(report['unverified_candidates_dropped']))


    def test_publisher_version_scope_is_verified_before_ranking_and_after_source_sha(self):
        from scripts.raspi_source_verified_summary_discovery import verified_original_discovery
        import json
        scope='https://docs.example.org/manual/en/4.5/'
        ledger=self.original_root/'_management/status.json';ledger.parent.mkdir()
        ledger.write_text(json.dumps({'items':[
            {'path':self.path,'status':'complete','sha256':self.o_sha}
        ]}))
        good=verified_original_discovery(
            query='Source linked summary root',source_map=self.sm,native_db=self.db,
            original_root=self.original_root,derived_root=self.derivative_root,
            ledger=ledger,publisher_url_prefix=scope,limit=1,
        )
        self.assertEqual(1,good['originals_physically_verified_and_returned'])
        self.assertEqual(scope,good['requested_publisher_url_prefix'])
        self.assertTrue(good['candidates'][0]['source_map_publisher_url_rechecked'].startswith(scope))
        self.assertTrue(good['candidates'][0]['requested_publisher_url_prefix_matched'])
        for wrong_scope in ('https://docs.example.org/manual/en/5.2/',
                            'https://docs.example.org/manual/en/4.50/',
                            'https://docs.example.org/manual/en/99.99/'):
            with self.subTest(wrong_scope=wrong_scope):
                report=verified_original_discovery(
                    query='Source linked summary root',source_map=self.sm,native_db=self.db,
                    original_root=self.original_root,derived_root=self.derivative_root,
                    ledger=ledger,publisher_url_prefix=wrong_scope,limit=1,
                )
                self.assertEqual([],report['candidates'])
                self.assertEqual(0,report['originals_physically_verified_and_returned'])
                self.assertTrue(report['search_metadata_coverage']['empty_requested_url_scope'])
                self.assertEqual(1,report['search_metadata_coverage'][
                    'excluded']['outside_requested_publisher_scope'])
                self.assertEqual(0,report['search_metadata_coverage'][
                    'excluded']['historical_or_malformed'])
                self.assertFalse(report['cross_store_immutable_generation_pinned'])

    def test_publisher_url_changed_after_source_validation_drops_lexical_candidate(self):
        from unittest.mock import patch
        from scripts.raspi_source_verified_summary_discovery import verified_original_discovery
        from file_system_catalog.recent_source_tree_audit import audit_current_source_tree
        import json
        scope='https://docs.example.org/manual/en/4.5/'
        ledger=self.original_root/'_management/status.json';ledger.parent.mkdir()
        ledger.write_text(json.dumps({'items':[
            {'path':self.path,'status':'complete','sha256':self.o_sha}
        ]}))
        def after_source_verified(**kwargs):
            proof=audit_current_source_tree(**kwargs)
            self.sm.execute('UPDATE originals SET original_url=?',
                            ('https://docs.example.org/manual/en/5.2/papers/original.html',))
            return proof
        with patch('scripts.raspi_source_verified_summary_discovery.audit_current_source_tree',
                   side_effect=after_source_verified):
            report=verified_original_discovery(
                query='Source linked summary root',source_map=self.sm,native_db=self.db,
                original_root=self.original_root,derived_root=self.derivative_root,
                ledger=ledger,publisher_url_prefix=scope,limit=1,
            )
        self.assertEqual(0,report['originals_physically_verified_and_returned'])
        self.assertEqual(1,len(report['unverified_candidates_dropped']))
        self.assertEqual('ValueError',report['unverified_candidates_dropped'][0]['reason_type'])


    def test_invalid_or_encoded_source_url_does_not_enter_version_scope(self):
        from scripts.raspi_source_verified_summary_discovery import current_summary_roots
        prefix='https://docs.example.org/manual/en/4.5/'
        for malformed in (
            'https://docs.example.org/manual/en/4.5/%2F/hidden',
            'https://docs.example.org/manual/en/4.5/../5.2/page.html',
            'https://docs.example.org:443/manual/en/4.5/page.html',
            'https://docs.example.org/manual/en/4.50/page.html',
            None,
        ):
            with self.subTest(malformed=malformed):
                self.sm.execute('UPDATE originals SET original_url=?',(malformed,))
                roots,metadata=current_summary_roots(
                    self.sm,self.db,publisher_url_prefix=prefix,
                )
                self.assertEqual([],roots)
                self.assertTrue(metadata['empty_requested_url_scope'])
                self.assertEqual(1,metadata['excluded']['outside_requested_publisher_scope'])

    def _lexical_fixture(self):
        ledger=self.original_root/'_management/status.json'
        ledger.parent.mkdir()
        ledger.write_text(json.dumps({'items':[
            {'path':self.path,'status':'complete','sha256':self.o_sha}]}))
        return dict(source_map=self.sm,native_db=self.db,
                    original_root=self.original_root,derived_root=self.derivative_root,
                    ledger=ledger,limit=1)

    def _reviewed_root_fixture(self):
        # Actual adjacent registry and source review file, not a mocked
        # exclusion decision. The fixture's original is synthetic.
        self.update_generation('root',lambda g:g.update(node_id='summary:root'))
        digest=self.db.execute("SELECT representation_text_sha256 FROM content_representations "
                               "WHERE chunk_id='root'").fetchone()[0]
        base=self.original_root.parent
        proof=base/'search-audit'/'review.json'
        proof.parent.mkdir()
        proof.write_text(json.dumps({
            'publisher_original_sha256':self.o_sha,
            'derived_sha256':self.d_sha,
            'incorrect_existing_native_summary_sha256':digest,
            'incorrect_existing_native_summary_node_id':'summary:root',
            'source_specific_corrected_statement':'Synthetic fixture: consult the original statement.',
            'original_physical_pdf_page':1,
            'original_physical_file_bytes_rehashed':True,
            'source_row_receipts':[{'exact_source_text':'Synthetic review line',
                'line_sha256':sha(b'Synthetic review line')}],
        }))
        registry=base/'summary-claim-exclusions.json'
        registry.write_text(json.dumps({
            'schema':'kmd.reviewed_generated_summary_exclusions.v1',
            'entries':[{'original_path':self.path,'original_sha256':self.o_sha,
                'derived_sha256':self.d_sha,'summary_sha256':digest,
                'summary_node_id':'summary:root',
                'native_representation_id':'representation-root',
                'original_review_path':str(proof),
                'original_review_sha256':sha(proof.read_bytes())}]}))
        return registry

    def _replace_root_text(self,text):
        digest=sha(text.encode())
        self.db.execute("UPDATE content_representations SET representation_text=?,"
                        "representation_text_sha256=? WHERE chunk_id='root'",(text,digest))
        self.update_generation('root',lambda g:g.update(summary_sha256=digest))

    def test_exact_reviewed_root_words_withheld_but_original_filename_still_searchable(self):
        from scripts.raspi_source_verified_summary_discovery import (
            current_summary_roots,verified_original_discovery)
        kwargs=self._lexical_fixture()
        self._reviewed_root_fixture()
        before=self.db.total_changes
        roots,coverage=current_summary_roots(self.sm,self.db)
        self.assertEqual(1,len(roots))
        self.assertEqual('',roots[0][1])
        self.assertEqual(1,coverage['reviewed_root_texts_withheld_before_lexical_ranking'])
        self.assertEqual([],verified_original_discovery(query='summary',**kwargs)['candidates'])
        report=verified_original_discovery(query='original.html',**kwargs)
        self.assertEqual(1,len(report['candidates']))
        hit=report['candidates'][0]
        self.assertTrue(hit['reviewed_root_text_withheld_title_only'])
        self.assertEqual('original_filename_only_reviewed_root_withheld',hit['ranking_text_scope'])
        self.assertTrue(hit['ranked_native_root_identity_rechecked'])
        self.assertEqual(1,len(hit['reviewed_original_source_corrections']))
        self.assertTrue(hit['reviewed_original_source_corrections'][0]['reviewed_bad_representation_rechecked_after_ranking'])
        self.assertEqual(self.o_sha,hit['original_sha256_reverified'])
        self.assertFalse(hit['source_citable_passage_verified_by_this_discovery'])
        self.assertEqual(before,self.db.total_changes)

    def test_reviewed_old_text_does_not_hide_changed_valid_root(self):
        from scripts.raspi_source_verified_summary_discovery import verified_original_discovery
        kwargs=self._lexical_fixture()
        self._reviewed_root_fixture()
        self._replace_root_text('Updated current corrected summary about spectral calibration')
        report=verified_original_discovery(query='spectral calibration',**kwargs)
        self.assertEqual(0,report['search_metadata_coverage']['reviewed_root_texts_withheld_before_lexical_ranking'])
        self.assertEqual(1,len(report['candidates']))
        self.assertFalse(report['candidates'][0]['reviewed_root_text_withheld_title_only'])
        self.assertEqual([],report['candidates'][0]['reviewed_original_source_corrections'])

    def test_invalid_installed_review_registry_fails_closed_before_ranking(self):
        from scripts.raspi_source_verified_summary_discovery import verified_original_discovery
        kwargs=self._lexical_fixture()
        registry=self._reviewed_root_fixture()
        registry.write_text('broken registry')
        with self.assertRaisesRegex(ValueError,'invalid reviewed summary'):
            verified_original_discovery(query='original',**kwargs)

    def test_registry_changed_during_ranking_fails_closed_even_without_hits(self):
        from unittest.mock import patch
        from scripts.raspi_source_verified_summary_discovery import (
            verified_original_discovery,lexical_ranked_summary_candidates)
        kwargs=self._lexical_fixture()
        registry=self._reviewed_root_fixture()
        def changed(*args,**kw):
            result=lexical_ranked_summary_candidates(*args,**kw)
            registry.write_text(json.dumps({'schema':'kmd.reviewed_generated_summary_exclusions.v1',
                                            'entries':[]}))
            return result
        with patch('scripts.raspi_source_verified_summary_discovery.lexical_ranked_summary_candidates',
                   side_effect=changed):
            with self.assertRaisesRegex(ValueError,'registry changed'):
                verified_original_discovery(query='summary',**kwargs)

    def test_ranked_root_changed_after_graph_verification_is_not_returned(self):
        from unittest.mock import patch
        from scripts.raspi_source_verified_summary_discovery import verified_original_discovery
        kwargs=self._lexical_fixture()
        def changed(**kw):
            proof=audit_current_source_tree(**kw)
            self._replace_root_text('New valid root with a different semantic claim')
            return proof
        with patch('scripts.raspi_source_verified_summary_discovery.audit_current_source_tree',
                   side_effect=changed):
            report=verified_original_discovery(query='summary',**kwargs)
        self.assertEqual([],report['candidates'])
        self.assertEqual(1,len(report['unverified_candidates_dropped']))


if __name__=='__main__':
    unittest.main()
