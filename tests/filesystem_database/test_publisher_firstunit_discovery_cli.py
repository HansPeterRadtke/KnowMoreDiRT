"""CLI contract: exactly scoped queries, completed receipts, no guessed fallback."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest


def module():
    path=Path(__file__).resolve().parents[2]/'scripts/raspi_publisher_firstunit_discovery.py'
    spec=importlib.util.spec_from_file_location('bounded_firstunit_cli_under_test',path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class PublisherFirstUnitCLIContractTests(unittest.TestCase):
    def setUp(self):
        self.c=module()
        folder=TemporaryDirectory();self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.receipts=self.root/'completed-sources.json'
        self.queries=self.root/'batch.json'
        self.receipts.write_text(json.dumps({'items':[
            {'path':'papers/one.pdf','status':'complete','sha256':'a'*64},
            {'path':'papers/unindexed.pdf','status':'error','sha256':'b'*64}]},sort_keys=True))

    def test_single_query_and_batch_are_distinct_authorized_surfaces(self):
        self.assertEqual([{'id':'single','query':'find 3d materials'}],
                         self.c.input_queries(query='find 3d materials',query_file=None))
        cases=[{'id':'first','query':'answer from the same original PDF'},
               {'id':'second','query':'tool-use reward from a research document'}]
        self.queries.write_text(json.dumps({'queries':cases}))
        self.assertEqual(cases,self.c.input_queries(query=None,query_file=self.queries))
        mixed=[*cases,{'id':'third','query':'which agent paper reports model results',
                      'require_source_phrase':'AgentMemRec'}]
        self.queries.write_text(json.dumps({'queries':mixed}))
        self.assertEqual(mixed,self.c.input_queries(query=None,query_file=self.queries))
        for arguments in ((None,None),('test',self.queries)):
            with self.subTest(args=arguments),self.assertRaisesRegex(ValueError,'exactly one'):
                self.c.input_queries(query=arguments[0],query_file=arguments[1])

    def test_batches_must_have_unambiguous_bounded_and_explicit_original_queries(self):
        bads=[{'queries':[]}, {'queries':[{'id':'a','query':'foo'}]*2},
              {'queries':[{'id':'a/b','query':'hello'}]},
              {'queries':[{'id':'a','query':'yes','source':'secret'}]},
              {'queries':[{'id':'a','query':'a'*601}]},
              {'queries':[{'id':True,'query':'test'}]},
              {'queries':[{'id':'a','query':'   '}]},
              {'queries':[{'id':str(i),'query':'test'} for i in range(33)]},
              {'queries':[{'id':'a','query':'test','require_source_phrase':None}]},
              {'queries':[{'id':'a','query':'test','require_source_phrase':'A\nB'}]},
              {'queries':[{'id':'a','query':'test','require_source_phrase':'x'*161}]},
              {'queries':[{'id':'a','query':'test','require_source_phrase':'match','source':'other'}]},
              {'questions':[{'id':'a','query':'test'}]},
              []]
        for bad in bads:
            with self.subTest(bad=str(bad)[:100]):
                self.queries.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    self.c.input_queries(query=None,query_file=self.queries)
        self.queries.unlink()
        self.queries.symlink_to(self.receipts)
        with self.assertRaises(ValueError):
            self.c.input_queries(query=None,query_file=self.queries)

    def test_completed_ledger_requires_exact_hash_and_no_duplicate_or_untrusted_status(self):
        good=self.c.approved_original_receipts(self.receipts)
        self.assertEqual({'papers/one.pdf':'a'*64},good)
        for items in (
            [{'path':'papers/one.pdf','status':'complete','sha256':'z'*64}],
            [{'path':'papers/one.pdf','status':'complete','sha256':'a'*64}]*2,
            [{'path':'papers/one.pdf','status':'complete','sha256':None}],
            ['malformed'],
        ):
            with self.subTest(items=items):
                self.receipts.write_text(json.dumps({'items':items}))
                with self.assertRaises(ValueError):
                    self.c.approved_original_receipts(self.receipts)
        self.receipts.unlink()
        self.receipts.symlink_to(self.root/'absent-ledger.json')
        with self.assertRaises(ValueError):
            self.c.approved_original_receipts(self.receipts)


class PublisherFirstUnitRequiredSourcePhraseEndToEndTests(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.orig=self.root/'approved-originals';self.orig.mkdir()
        self.derived=self.root/'current-derivatives';self.derived.mkdir()
        self.source_map=self.root/'source-map.sqlite3'
        self.native=self.root/'native-fileDB.sqlite3'
        self.ledger=self.root/'completed.json'
        self.originals={}
        info=[
            ('documents/first.md','A study of wedding album proof source',
             '[[SOURCE UNIT: Markdown page 1]]\n'
             'Verified original research about wedding album proof source from trips. '
             'The evaluation protocol compares coherent photo collections rather '
             'than isolated random images.\n'
             '[[SOURCE UNIT: Markdown page 2]]\n'
             'Unrelated future work and possible additional ideas.'),
            ('documents/late.md','A catalog title naming wedding album proof source',
             'Catalog metadata heading: includes wedding album proof source, '
             'but this heading is not the publisher original.\n'
             '[[SOURCE UNIT: Markdown page 1]]\n'
             'This earlier section concerns GPU memory scheduling and batching. '
             'No statement about photo collections is established here.\n'
             '[[SOURCE UNIT: Markdown page 2]]\n'
             'A later publisher page discusses wedding album proof source '
             'and visual reasoning, not part of the first source unit.'),
            ('documents/header.md','A generic source manual',
             'Catalog title wrongly claiming wedding album proof source.\n'
             '[[SOURCE UNIT: Markdown page 1]]\n'
             'An ordinary source note about databases, operations, and logs '
             'which does not discuss a photo collection at all.'),
        ]
        receipts=[]
        with sqlite3.connect(self.source_map) as sm,sqlite3.connect(self.native) as n:
            sm.execute('CREATE TABLE originals(source_path TEXT,source_sha256 TEXT,derived_sha256 TEXT,derived_path TEXT,original_title TEXT,status TEXT,original_bytes INTEGER)')
            n.execute('CREATE TABLE filesystem_entries(id INTEGER,relative_path_display TEXT,entry_type TEXT,size_bytes INTEGER,content_sha256 TEXT,hash_status TEXT)')
            for index,(path,title,body) in enumerate(info,1):
                original=self.orig/path;original.parent.mkdir(exist_ok=True)
                original.write_text('Original publisher document identity: '+path)
                derivative=self.derived/(path+'.txt');derivative.parent.mkdir(exist_ok=True)
                derivative.write_text(body)
                osh=hashlib.sha256(original.read_bytes()).hexdigest()
                dsh=hashlib.sha256(derivative.read_bytes()).hexdigest()
                receipts.append({'path':path,'sha256':osh,'status':'complete'})
                sm.execute('INSERT INTO originals VALUES(?,?,?,?,?,?,?)',
                           (path,osh,dsh,path+'.txt',title,'complete',original.stat().st_size))
                n.execute('INSERT INTO filesystem_entries VALUES(?,?,?,?,?,?)',
                          (index,path,'file',original.stat().st_size,osh,'complete'))
                self.originals[path]={'title':title,'sha':osh,'derived_sha':dsh,
                                      'original':original,'derived':derivative}
        self.ledger.write_text(json.dumps({'items':receipts}))
        self.cli=(Path(__file__).resolve().parents[2]/
                  'scripts/raspi_publisher_firstunit_discovery.py')
        self.repo=Path(__file__).resolve().parents[2]
        self.base_args=[
            sys.executable,str(self.cli),
            '--query','wedding album proof source documents',
            '--top','3',
            '--source-map',str(self.source_map),
            '--native-db',str(self.native),
            '--original-root',str(self.orig),
            '--derivative-root',str(self.derived),
            '--completed-ledger',str(self.ledger),
        ]

    def run_cli(self,outfile:str,extra=()):
        out=self.root/outfile
        proc=subprocess.run(
            [*self.base_args,*extra,'--output',str(out)],
            cwd=self.repo,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1',
                               'PYTHONPATH':'src:.'},
            capture_output=True,text=True,timeout=25,
        )
        return proc,out

    def _batch_args(self,output):
        queries=self.root/'two-questions.json'
        queries.write_text(json.dumps({'queries':[
            {'id':'first','query':'wedding album proof source'},
            {'id':'second','query':'wedding album proof source documents'},
        ]}))
        args=list(self.base_args[1:])
        i=args.index('--query')
        args[i:i+2]=['--queries-file',str(queries)]
        args[args.index('--top')+1]='1'
        return [*args,'--output',str(output)]

    def test_complete_batch_final_proof_deduplicates_originals_across_ranks(self):
        c=module()
        output=self.root/'verified-batch.json'
        with patch.object(sys,'argv',self._batch_args(output)):
            c.main()
        result=json.loads(output.read_text())
        hits=[h for q in result['queries']
              for ch in q['independent_rank_channels'].values()
              for h in ch['source_originals']]
        paths={h['original_path'] for h in hits}
        self.assertGreater(len(hits),len(paths))
        proof=result['final_current_returned_source_revision_check']
        self.assertEqual(len(hits),proof['returned_occurrences'])
        self.assertEqual(len(paths),proof['unique_returned_originals_rehashed'])
        expected_bytes=sum(self.originals[p]['original'].stat().st_size+
                           self.originals[p]['derived'].stat().st_size for p in paths)
        self.assertEqual(expected_bytes,proof['total_source_bytes_rehashed'])
        self.assertFalse(proof['cross_store_immutable_generation_pinned'])
        self.assertEqual(paths,{r['original_path'] for r in proof['verification_records']})
        for row in proof['verification_records']:
            original=self.originals[row['original_path']]
            self.assertEqual(original['sha'],row['original_sha256'])
            self.assertEqual(original['derived_sha'],row['derived_sha256'])
            ids={h['native_original_filedb_entry_id'] for h in hits
                 if h['original_path']==row['original_path']}
            self.assertEqual({row['native_original_file_entry_id']},ids)

    def test_batch_refuses_revoked_acquisition_after_initial_hit(self):
        c=module()
        output=self.root/'revoked-after-hit.json'
        verify=c.verify_original_candidate_with_bounded_busy_retry
        changed=[]
        def revoke_after_proof(**kwargs):
            body=verify(**kwargs)
            if not changed:
                path=body['original_path']
                ledger=json.loads(self.ledger.read_text())
                next(r for r in ledger['items'] if r['path']==path)['status']='error'
                self.ledger.write_text(json.dumps(ledger))
                changed.append(path)
            return body
        with patch.object(sys,'argv',self._batch_args(output)), \
             patch.object(c,'verify_original_candidate_with_bounded_busy_retry',
                          side_effect=revoke_after_proof):
            with self.assertRaisesRegex(ValueError,'final.*receipt'):
                c.main()
        self.assertEqual(1,len(changed))
        self.assertFalse(output.exists())

    def test_batch_refuses_same_size_original_mutation_after_initial_hit(self):
        c=module()
        output=self.root/'changed-after-hit.json'
        verify=c.verify_original_candidate_with_bounded_busy_retry
        changed=[]
        def mutate_after_proof(**kwargs):
            body=verify(**kwargs)
            if not changed:
                original=self.originals[body['original_path']]['original']
                raw=original.read_bytes()
                original.write_bytes(bytes([raw[0]^1])+raw[1:])
                changed.append(original)
            return body
        with patch.object(sys,'argv',self._batch_args(output)), \
             patch.object(c,'verify_original_candidate_with_bounded_busy_retry',
                          side_effect=mutate_after_proof):
            with self.assertRaisesRegex(ValueError,'final.*SHA'):
                c.main()
        self.assertEqual(1,len(changed))
        self.assertFalse(output.exists())

    def test_batch_refuses_changed_native_identity_after_initial_hit(self):
        c=module()
        output=self.root/'native-changed-after-hit.json'
        verify=c.verify_original_candidate_with_bounded_busy_retry
        changed=[]
        def mutate_after_proof(**kwargs):
            body=verify(**kwargs)
            if not changed:
                with sqlite3.connect(self.native) as db:
                    db.execute('UPDATE filesystem_entries SET id=id+100 WHERE relative_path_display=?',
                               (body['original_path'],))
                changed.append(body['original_path'])
            return body
        with patch.object(sys,'argv',self._batch_args(output)), \
             patch.object(c,'verify_original_candidate_with_bounded_busy_retry',
                          side_effect=mutate_after_proof):
            with self.assertRaisesRegex(ValueError,'final.*native'):
                c.main()
        self.assertEqual(1,len(changed))
        self.assertFalse(output.exists())

    def test_batch_refuses_same_id_native_metadata_conflict_after_initial_hit(self):
        for label,sql,value in (
            ('size','size_bytes=?',0),
            ('hash','content_sha256=?','0'*64),
            ('status','hash_status=?','hash_error'),
        ):
            with self.subTest(label=label):
                c=module()
                output=self.root/('changed-native-'+label+'.json')
                verify=c.verify_original_candidate_with_bounded_busy_retry
                changed=[]
                def mutate_after_proof(**kwargs):
                    body=verify(**kwargs)
                    if not changed:
                        path=body['original_path']
                        with sqlite3.connect(self.native) as db:
                            db.execute('UPDATE filesystem_entries SET '+sql+
                                       ' WHERE relative_path_display=?',(value,path))
                        changed.append(path)
                    return body
                try:
                    with (patch.object(sys,'argv',self._batch_args(output)),
                          patch.object(c,'verify_original_candidate_with_bounded_busy_retry',
                                       side_effect=mutate_after_proof)):
                        with self.assertRaisesRegex(ValueError,'final.*native'):
                            c.main()
                    self.assertEqual(1,len(changed))
                    self.assertFalse(output.exists())
                finally:
                    for path in changed:
                        row=self.originals[path]
                        with sqlite3.connect(self.native) as db:
                            db.execute("UPDATE filesystem_entries SET size_bytes=?,content_sha256=?,hash_status='complete' WHERE relative_path_display=?",
                                       (row['original'].stat().st_size,row['sha'],path))

    def test_batch_refuses_changed_source_map_original_bytes_after_initial_hit(self):
        c=module()
        output=self.root/'map-size-changed-after-hit.json'
        verify=c.verify_original_candidate_with_bounded_busy_retry
        changed=[]
        def mutate_after_proof(**kwargs):
            body=verify(**kwargs)
            if not changed:
                with sqlite3.connect(self.source_map) as db:
                    db.execute('UPDATE originals SET original_bytes=original_bytes+1 WHERE source_path=?',
                               (body['original_path'],))
                changed.append(body['original_path'])
            return body
        with (patch.object(sys,'argv',self._batch_args(output)),
              patch.object(c,'verify_original_candidate_with_bounded_busy_retry',
                           side_effect=mutate_after_proof)):
            with self.assertRaisesRegex(ValueError,'final.*source-map'):
                c.main()
        self.assertEqual(1,len(changed))
        self.assertFalse(output.exists())

    def test_final_group_refuses_native_metadata_change_during_hash_even_if_valid(self):
        from file_system_catalog import publisher_firstunit_discovery as firstunit
        c=module()
        output=self.root/'native-policy-changed-during-final.json'
        real=firstunit._firstunit_final_digest
        changed=[]
        def mutate_after_hash(path,expected):
            value=real(path,expected)
            if not changed and path.is_relative_to(self.orig):
                rel=path.relative_to(self.orig).as_posix()
                with sqlite3.connect(self.native) as db:
                    db.execute("UPDATE filesystem_entries SET content_sha256=NULL,hash_status='skipped_large' WHERE relative_path_display=?",(rel,))
                changed.append(rel)
            return value
        with (patch.object(sys,'argv',self._batch_args(output)),
              patch.object(firstunit,'_firstunit_final_digest',side_effect=mutate_after_hash)):
            with self.assertRaisesRegex(ValueError,'final.*native'):
                c.main()
        self.assertEqual(1,len(changed))
        self.assertFalse(output.exists())

    def test_batch_refuses_changed_source_map_after_initial_hit(self):
        c=module()
        output=self.root/'map-changed-after-hit.json'
        verify=c.verify_original_candidate_with_bounded_busy_retry
        changed=[]
        def mutate_after_proof(**kwargs):
            body=verify(**kwargs)
            if not changed:
                with sqlite3.connect(self.source_map) as db:
                    db.execute('UPDATE originals SET original_title=? WHERE source_path=?',
                               ('Revised title',body['original_path']))
                changed.append(body['original_path'])
            return body
        with patch.object(sys,'argv',self._batch_args(output)), \
             patch.object(c,'verify_original_candidate_with_bounded_busy_retry',
                          side_effect=mutate_after_proof):
            with self.assertRaisesRegex(ValueError,'final.*source-map'):
                c.main()
        self.assertEqual(1,len(changed))
        self.assertFalse(output.exists())

    def test_batch_refuses_same_size_derivative_mutation_after_initial_hit(self):
        c=module()
        output=self.root/'derivative-changed-after-hit.json'
        verify=c.verify_original_candidate_with_bounded_busy_retry
        changed=[]
        def mutate_after_proof(**kwargs):
            body=verify(**kwargs)
            if not changed:
                derivative=self.originals[body['original_path']]['derived']
                raw=derivative.read_bytes()
                derivative.write_bytes(bytes([raw[0]^1])+raw[1:])
                changed.append(derivative)
            return body
        with (patch.object(sys,'argv',self._batch_args(output)),
              patch.object(c,'verify_original_candidate_with_bounded_busy_retry',
                           side_effect=mutate_after_proof)):
            with self.assertRaisesRegex(ValueError,'final.*SHA'):
                c.main()
        self.assertEqual(1,len(changed))
        self.assertFalse(output.exists())

    def test_final_group_proof_refuses_change_after_earlier_full_hash(self):
        from file_system_catalog import publisher_firstunit_discovery as firstunit
        c=module()
        output=self.root/'changed-during-final.json'
        real=firstunit._firstunit_final_digest
        hashed=[]
        def mutate_earlier_file_after_later_hash(path,expected):
            value=real(path,expected)
            hashed.append(path)
            if len(hashed)==2:
                raw=hashed[0].read_bytes()
                hashed[0].write_bytes(bytes([raw[0]^1])+raw[1:])
            return value
        with (patch.object(sys,'argv',self._batch_args(output)),
              patch.object(firstunit,'_firstunit_final_digest',
                           side_effect=mutate_earlier_file_after_later_hash)):
            with self.assertRaisesRegex(ValueError,'final.*changed during group proof'):
                c.main()
        self.assertGreaterEqual(len(hashed),2)
        self.assertFalse(output.exists())

    def test_final_group_byte_budget_refuses_before_new_hash_or_output(self):
        from file_system_catalog import publisher_firstunit_discovery as firstunit
        c=module()
        output=self.root/'byte-limit.json'
        final=c.final_firstunit_batch_revision_guard
        def bounded(**kwargs):
            return final(**kwargs,max_total_bytes=1)
        with (patch.object(sys,'argv',self._batch_args(output)),
              patch.object(c,'final_firstunit_batch_revision_guard',side_effect=bounded),
              patch.object(firstunit,'_firstunit_final_digest') as digest):
            with self.assertRaisesRegex(ValueError,'final.*byte budget exceeded'):
                c.main()
        digest.assert_not_called()
        self.assertFalse(output.exists())

    def test_final_group_digest_refuses_file_growth_before_read(self):
        from file_system_catalog import publisher_firstunit_discovery as firstunit
        path=self.originals['documents/first.md']['original']
        identity=firstunit._firstunit_file_identity(path)
        with path.open('ab') as stream:
            stream.write(b'growth')
        with self.assertRaisesRegex(ValueError,'changed before group hash'):
            firstunit._firstunit_final_digest(path,identity)

    def test_empty_batch_return_does_not_claim_source_absence(self):
        c=module()
        output=self.root/'no-match-batch.json'
        args=self._batch_args(output)
        queryfile=Path(args[args.index('--queries-file')+1])
        queryfile.write_text(json.dumps({'queries':[
            {'id':'first','query':'zzzxxyynonexistentterm'},
            {'id':'second','query':'zzzxxyynonexistentotherterm'},
        ]}))
        with patch.object(sys,'argv',args):
            c.main()
        result=json.loads(output.read_text())
        proof=result['final_current_returned_source_revision_check']
        self.assertEqual(0,proof['returned_occurrences'])
        self.assertEqual(0,proof['total_source_bytes_rehashed'])
        self.assertEqual([],proof['verification_records'])
        self.assertFalse(proof['factual_answer_verified'])
        self.assertFalse(proof['cross_store_immutable_generation_pinned'])

    def test_literal_scoped_cli_reads_only_originals_in_requested_directory(self):
        # A real source-map and native FileDB fixture with a SQL wildcard trap.
        for n,(path,text) in enumerate([
            ('documents/scoped_%/chosen.md','Normal direction from RGB map changes surface shading.'),
            ('documents/scoped_A/decoy.md','Normal maps describe apparent bumpy surfaces.')],start=4):
            f=self.orig/path;f.parent.mkdir(parents=True,exist_ok=True)
            f.write_text('Publisher original approved reference '+path)
            d=self.derived/(path+'.txt');d.parent.mkdir(parents=True,exist_ok=True)
            d.write_text('[[SOURCE UNIT: Markdown original]]\n'+text)
            osh=hashlib.sha256(f.read_bytes()).hexdigest()
            dsh=hashlib.sha256(d.read_bytes()).hexdigest()
            with sqlite3.connect(self.source_map) as sm,sqlite3.connect(self.native) as native:
                sm.execute('INSERT INTO originals VALUES (?,?,?,?,?,?,?)',
                           (path,osh,dsh,path+'.txt','Normal maps and RGB shading','complete',f.stat().st_size))
                native.execute('INSERT INTO filesystem_entries VALUES (?,?,?,?,?,?)',(n,path,'file',f.stat().st_size,osh,'complete'))
            self.originals[path]={'title':'Normal maps and RGB shading','sha':osh,
                        'derived_sha':dsh,'original':f,'derived':d}
        receipt=json.loads(self.ledger.read_text())
        for path in ('documents/scoped_%/chosen.md','documents/scoped_A/decoy.md'):
            receipt['items'].append({'path':path,'sha256':self.originals[path]['sha'],'status':'complete'})
        self.ledger.write_text(json.dumps(receipt))
        found,output=self.run_cli('scoped-result.json',extra=(
            '--query','RGB map surface normal','--path-prefix','documents/scoped_%/'))
        # Last argparse occurrence of --query wins; no mutation or new model.
        self.assertEqual(0,found.returncode,found.stderr[-1400:])
        evidence=json.loads(output.read_text())
        self.assertEqual('documents/scoped_%/',evidence['literal_source_directory_prefix'])
        self.assertTrue(evidence['all_returned_current_originals_within_literal_directory'])
        self.assertEqual(1,evidence['source_scan']['eligible_complete_source_map_records'])
        self.assertEqual(1,evidence['source_scan']['publisher_firstunit_rows_indexed'])
        for channel in ('literal','porter'):
            ranked=evidence['queries'][0]['independent_rank_channels'][channel]['source_originals']
            self.assertEqual(1,len(ranked))
            self.assertEqual('documents/scoped_%/chosen.md',ranked[0]['original_path'])
            self.assertTrue(ranked[0]['current_approved_publisher_and_extracted_bytes_rehashed'])
            self.assertFalse(ranked[0]['factual_answer_verified'])
        for bad in ('documents/../','documents/scoped_A/../','documents/missing/'):
            failed,out=self.run_cli('invalid-'+str(abs(hash(bad)))+'.json',
                      extra=('--path-prefix',bad))
            self.assertNotEqual(0,failed.returncode)
            self.assertFalse(out.exists())

    def test_scoped_lexical_never_returns_a_modified_original_as_current(self):
        # The scanned first source unit may be unchanged, but a publisher
        # original changed after its approved acquisition receipt; refuse it.
        chosen='documents/first.md'
        original=self.originals[chosen]['original']
        original.write_bytes(original.read_bytes()+b' changed publisher source')
        proc,out=self.run_cli('changed-original-scoped.json',
                    extra=('--path-prefix','documents/',))
        self.assertEqual(0,proc.returncode,proc.stderr[-1200:])
        results=json.loads(out.read_text())
        self.assertEqual('documents/',results['literal_source_directory_prefix'])
        for channel in ('literal','porter'):
            row=results['queries'][0]['independent_rank_channels'][channel]
            paths=[x['original_path'] for x in row['source_originals']]
            self.assertNotIn(chosen,paths)
            self.assertTrue(any(z['original_path']==chosen
                        for z in row['stale_or_unverified_candidates_omitted']))
        self.assertTrue(results['all_returned_current_originals_within_literal_directory'])

    def test_optin_metadata_original_navigation_preserves_two_existing_source_rank_lists(self):
        old_cmd,oldfile=self.run_cli('metadata-default-dual.json')
        self.assertEqual(0,old_cmd.returncode,old_cmd.stderr[-1100:])
        new_cmd,newfile=self.run_cli('metadata-optin-third.json',
                                     extra=('--include-metadata-path',))
        self.assertEqual(0,new_cmd.returncode,new_cmd.stderr[-1100:])
        previous=json.loads(oldfile.read_text())
        three=json.loads(newfile.read_text())
        self.assertEqual('kmd.readonly_publisher_first_source_unit_dual_lexical_discovery.v1',
                         previous['schema'])
        self.assertEqual('kmd.optional_firstunit_document_metadata_path_navigation.v1',
                         three['schema'])
        self.assertEqual(
            {'literal','porter'},
            set(previous['queries'][0]['independent_rank_channels']))
        self.assertEqual(
            {'literal','porter','metadata_path'},
            set(three['queries'][0]['independent_rank_channels']))
        self.assertNotIn('optional_metadata_title_path_navigation_enabled',previous)
        self.assertTrue(three['optional_metadata_title_path_navigation_enabled'])
        self.assertTrue(three['metadata_path_rank_is_not_original_content_evidence'])
        self.assertTrue(three['metadata_path_rank_never_fused_with_original_source_ranks'])
        self.assertTrue(three['every_metadata_navigation_hit_requires_full_current_original_and_derived_SHA_and_native_ID'])
        for channel in ('literal','porter'):
            self.assertEqual(
                previous['queries'][0]['independent_rank_channels'][channel],
                three['queries'][0]['independent_rank_channels'][channel])
        meta=three['queries'][0]['independent_rank_channels']['metadata_path']['source_originals']
        self.assertTrue(meta)
        self.assertTrue(all(
            z['rank_channel']=='metadata_title_and_source_path_only_bm25'
            and z['current_approved_publisher_and_extracted_bytes_rehashed']
            and z['native_original_filedb_entry_id']>0
            and not z['factual_answer_verified'] and not z['quoted_text_is_original_publisher_bytes']
            for z in meta))
        target=meta[0]['original_path']
        self.originals[target]['original'].write_bytes(
            self.originals[target]['original'].read_bytes()+b' tampered')
        proc,out=self.run_cli('metadata-optin-tampered.json',
                              extra=('--include-metadata-path',))
        self.assertEqual(0,proc.returncode,proc.stderr[-1100:])
        result=json.loads(out.read_text())
        checked=result['queries'][0]['independent_rank_channels']['metadata_path']
        self.assertNotIn(target,[x['original_path'] for x in checked['source_originals']])
        self.assertIn(target,[x['original_path'] for x in checked['stale_or_unverified_candidates_omitted']])

    def test_explicit_source_phrase_and_metadata_are_separate_optin_schema(self):
        proc,out=self.run_cli('metadata-with-required-source-phrase.json',
                              extra=('--include-metadata-path',
                                     '--require-source-phrase',
                                     'wedding album proof source'))
        self.assertEqual(0,proc.returncode,proc.stderr[-1200:])
        result=json.loads(out.read_text())
        self.assertEqual('kmd.optional_attested_first_source_unit_phrase_with_metadata_path.v1',
                         result['schema'])
        self.assertTrue(result['optional_metadata_title_path_navigation_enabled'])
        self.assertEqual({'literal','porter','metadata_path'},
                         set(result['queries'][0]['independent_rank_channels']))
        for channel in ('literal','porter','metadata_path'):
            for row in result['queries'][0]['independent_rank_channels'][channel]['source_originals']:
                self.assertTrue(row['current_approved_publisher_and_extracted_bytes_rehashed'])
                self.assertIn('explicit_required_source_phrase_proof',row)
                self.assertFalse(row['factual_answer_verified'])

    def test_real_sqlite_and_original_sha_end_to_end_strict_firstunit(self):
        before={path:(i['original'].read_bytes(),i['derived'].read_bytes())
                for path,i in self.originals.items()}
        prior,file1=self.run_cli('legacy-default.json')
        self.assertEqual(0,prior.returncode,prior.stderr[-900:])
        old=json.loads(file1.read_text())
        self.assertEqual('kmd.readonly_publisher_first_source_unit_dual_lexical_discovery.v1',
                         old['schema'])
        self.assertNotIn('explicit_required_first_source_unit_phrase',old)
        self.assertEqual(3,old['source_scan']['publisher_firstunit_rows_indexed'])
        self.assertGreaterEqual(old['queries'][0]['independent_rank_channels']['porter']['returned_current_originals'],2)
        required,file2=self.run_cli(
            'strict-verified-unit.json',
            extra=('--require-source-phrase','wedding album proof source'),
        )
        self.assertEqual(0,required.returncode,required.stderr[-900:])
        fresh=json.loads(file2.read_text())
        self.assertEqual('kmd.optional_attested_first_source_unit_phrase_gated_lexical.v1',
                         fresh['schema'])
        self.assertEqual('wedding album proof source',fresh['explicit_required_first_source_unit_phrase'])
        self.assertTrue(fresh['ranked_candidate_scan_bounded_and_not_exhaustive_full_corpus_phrase_search'])
        for channel in ('literal','porter'):
            r=fresh['queries'][0]['independent_rank_channels'][channel]
            self.assertEqual(1,r['returned_current_originals'])
            self.assertEqual([],r['stale_or_unverified_candidates_omitted'])
            self.assertGreaterEqual(len(r['verified_source_unit_candidates_missing_requested_phrase']),1)
            row=r['source_originals'][0]
            self.assertEqual('documents/first.md',row['original_path'])
            proof=row['explicit_required_source_phrase_proof']
            self.assertTrue(proof['title_and_generated_metadata_not_used_for_phrase_acceptance'])
            self.assertTrue(proof['entire_approved_original_and_derived_bytes_verified_before_matching'])
            self.assertFalse(row['factual_answer_verified'])
            self.assertEqual(1,proof['matches_in_verified_first_original_unit'])
            original=self.originals[row['original_path']]
            self.assertEqual(original['sha'],row['publisher_original_sha256'])
            self.assertEqual(original['derived_sha'],row['current_derivative_sha256'])
            att=proof['source_attestations'][0]
            derived_text=original['derived'].read_text()
            self.assertEqual('wedding album proof source',
                             derived_text[att['source_start_char']:att['source_end_char']])
            self.assertEqual(att['literal_phrase_sha256'],hashlib.sha256(
                derived_text[att['source_start_char']:att['source_end_char']].encode()).hexdigest())
            self.assertEqual(att['source_context_excerpt'],derived_text[
                att['source_context_start_char']:att['source_context_end_char']])
            self.assertEqual(att['source_context_sha256'],hashlib.sha256(
                att['source_context_excerpt'].encode()).hexdigest())
            self.assertTrue(att['not_a_factual_answer_or_entailment_proof'])
            self.assertEqual('Markdown page 1',att['source_unit_label'])
            self.assertTrue(r['required_phrase_checks_are_only_on_bounded_ranked_candidates'])
            for excluded in r['verified_source_unit_candidates_missing_requested_phrase']:
                self.assertTrue(excluded['current_original_and_derived_SHA_verified'])
                self.assertTrue(excluded['not_a_claim_about_other_document_pages_or_figure_content'])
        for path,original in self.originals.items():
            self.assertEqual(before[path],(
                original['original'].read_bytes(),original['derived'].read_bytes()
            ))

    def test_existing_pdf_preview_option_uses_required_phrase_context_without_extra_flag(self):
        proc,out=self.run_cli('source-phrase-physical-checked-nonpdf.json',extra=(
            '--require-source-phrase','wedding album proof source',
            '--verify-pdf-previews','1',
        ))
        self.assertEqual(0,proc.returncode,proc.stderr[-1000:])
        data=json.loads(out.read_text())
        self.assertTrue(
            data['optional_original_physical_pdf_verification_attests_required_phrase_context_not_separate_query_excerpt'])
        for channel in ('literal','porter'):
            record=data['queries'][0]['independent_rank_channels'][channel]
            self.assertEqual(1,record['returned_current_originals'])
            self.assertEqual(1,record['original_pdf_phrase_page_checks_requested_max'])
            self.assertEqual(0,record['original_pdf_phrase_contexts_independently_verified'])
            paper=record['source_originals'][0]
            attestation=paper['required_source_phrase_original_pdf_page_proof']
            self.assertEqual('not_pdf',attestation['status'])
            self.assertFalse(
                attestation['physical_original_page_verified_for_required_phrase_context'])
            self.assertEqual('not_requested_or_not_pdf',paper['physical_pdf_page']['status'])
        legacy,out2=self.run_cli('existing-pdf-preview-default-nonpdf.json',extra=(
            '--verify-pdf-previews','1',
        ))
        self.assertEqual(0,legacy.returncode,legacy.stderr[-1000:])
        old=json.loads(out2.read_text())
        self.assertEqual('kmd.readonly_publisher_first_source_unit_dual_lexical_discovery.v1',
                         old['schema'])
        self.assertNotIn('optional_original_physical_pdf_verification_attests_required_phrase_context_not_separate_query_excerpt',old)
        self.assertNotIn('required_source_phrase_original_pdf_page_proof',
                         old['queries'][0]['independent_rank_channels']['porter']['source_originals'][0])

    def test_real_cli_refuses_to_write_partial_result_when_verified_source_read_is_locked(self):
        c=module()
        output=self.root/'should-not-write-stale-source-as-empty.json'
        exception=sqlite3.OperationalError('database is locked')
        exception.sqlite_errorcode=sqlite3.SQLITE_BUSY
        argv=[str(self.cli),*self.base_args[2:],
              '--require-source-phrase','wedding album proof source',
              '--output',str(output)]
        with patch.object(sys,'argv',argv),\
             patch.object(c,'verify_index_candidate',
                          side_effect=[exception,exception]) as check,\
             patch.object(c.time,'sleep') as delay:
            with self.assertRaisesRegex(RuntimeError,'query aborted'):
                c.main()
            self.assertEqual(2,check.call_count)
            delay.assert_called_once_with(0.4)
        self.assertFalse(output.exists(),
                         'Persistent SQLITE_BUSY must not become a false no-match JSON receipt')

    def test_real_cli_unexpected_database_error_is_not_reported_as_unverified_source(self):
        c=module()
        output=self.root/'should-not-write-schema-failure.json'
        argv=[str(self.cli),*self.base_args[2:],
              '--require-source-phrase','wedding album proof source',
              '--output',str(output)]
        with patch.object(sys,'argv',argv),\
             patch.object(c,'verify_index_candidate',
                          side_effect=sqlite3.OperationalError('no such table: important')) as verify,\
             patch.object(c.time,'sleep') as delay:
            with self.assertRaisesRegex(sqlite3.OperationalError,'no such table'):
                c.main()
            self.assertEqual(1,verify.call_count)
            delay.assert_not_called()
        self.assertFalse(output.exists())

    def test_multiple_distinct_per_question_required_phrases_share_one_source_index(self):
        batch=[
            {'id':'known','query':'wedding album proof source documents',
             'require_source_phrase':'wedding album proof source'},
            {'id':'negative','query':'wedding album proof source documents',
             'require_source_phrase':'ZJXQ-NO-ORIGINAL-ENTITY-2026'},
            {'id':'ordinary','query':'wedding album proof source documents'},
        ]
        source=self.root/'individual-phrase-batch.json'
        source.write_text(json.dumps({'queries':batch}))
        output=self.root/'per-question-proof.json'
        args=[sys.executable,str(self.cli),
            '--queries-file',str(source),*self.base_args[4:],
            '--output',str(output)]
        proc=subprocess.run(args,cwd=self.repo,capture_output=True,text=True,
            timeout=25,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':'src:.'})
        self.assertEqual(0,proc.returncode,proc.stderr[-900:])
        response=json.loads(output.read_text())
        self.assertEqual(3,response['query_count'])
        self.assertEqual(3,response['source_scan']['publisher_firstunit_rows_indexed'])
        self.assertEqual(2,response['per_query_source_phrase_count'])
        self.assertIsNone(response['global_required_first_source_unit_phrase'])
        self.assertEqual(
            ['known','negative','ordinary'],[row['id'] for row in response['queries']])
        for row in response['queries']:
            channel=row['independent_rank_channels']['porter']
            if row['id']=='known':
                self.assertEqual(1,channel['returned_current_originals'])
                self.assertEqual('documents/first.md',channel['source_originals'][0]['original_path'])
                self.assertTrue(row['source_phrase_rule_applied_to_this_question'])
            elif row['id']=='negative':
                self.assertEqual(0,channel['returned_current_originals'])
                self.assertTrue(row['source_phrase_rule_applied_to_this_question'])
                self.assertGreaterEqual(
                    len(channel['verified_source_unit_candidates_missing_requested_phrase']),1)
            else:
                self.assertNotIn('source_phrase_rule_applied_to_this_question',row)
                self.assertGreaterEqual(channel['returned_current_originals'],2)
                self.assertNotIn('verified_source_unit_candidates_missing_requested_phrase',channel)
        collision=self.root/'reject-global-and-perquery.json'
        args=[sys.executable,str(self.cli),'--queries-file',str(source),
              *self.base_args[4:],
              '--require-source-phrase','wedding album proof source',
              '--output',str(collision)]
        bad=subprocess.run(args,cwd=self.repo,capture_output=True,text=True,timeout=25,
                           env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':'src:.'})
        self.assertNotEqual(0,bad.returncode)
        self.assertIn('conflict',bad.stderr)
        self.assertFalse(collision.exists())

    def test_nonexistent_phrase_proves_only_absence_in_ranked_firstunits(self):
        proc,out=self.run_cli('strict-nonexistent.json',extra=(
            '--require-source-phrase','NONEXISTENT-PROTECTED-TOKEN-4321',
        ))
        self.assertEqual(0,proc.returncode,proc.stderr[-700:])
        data=json.loads(out.read_text())
        self.assertTrue(data['negative_or_empty_results_do_not_prove_absence_in_other_units'])
        for channel in ('literal','porter'):
            item=data['queries'][0]['independent_rank_channels'][channel]
            self.assertEqual(0,item['returned_current_originals'])
            self.assertEqual([],item['source_originals'])
            self.assertGreaterEqual(len(item['verified_source_unit_candidates_missing_requested_phrase']),1)
        wrong,out=self.run_cli('invalid-phrase.json',extra=(
            '--require-source-phrase','\ninvalid',
        ))
        self.assertNotEqual(0,wrong.returncode)
        self.assertFalse(out.exists())




class OnlyKnownReadonlySQLiteBusyMayRetryTests(unittest.TestCase):
    def setUp(self):
        self.c=module()

    @staticmethod
    def sql_error(code,detail='database is locked'):
        err=sqlite3.OperationalError(detail)
        err.sqlite_errorcode=code
        return err

    def test_valid_sqlite_busy_and_locked_have_only_one_readonly_retry(self):
        for code in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED):
            with self.subTest(code=code):
                expected={'approved_original_sha256':'a'*64}
                with patch.object(self.c,'verify_index_candidate',
                                  side_effect=[self.sql_error(code),expected]) as run,\
                     patch.object(self.c.time,'sleep') as delay:
                    actual=self.c.verify_original_candidate_with_bounded_busy_retry(
                        entry='synthetic-approved-candidate',
                    )
                    self.assertEqual(expected,actual)
                    self.assertEqual(2,run.call_count)
                    delay.assert_called_once_with(0.4)

    def test_second_busy_fails_complete_search_not_empty_misclassification(self):
        for code in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED):
            with self.subTest(code=code),\
                 patch.object(self.c,'verify_index_candidate',
                              side_effect=[self.sql_error(code),self.sql_error(code)]) as run,\
                 patch.object(self.c.time,'sleep') as delay:
                with self.assertRaisesRegex(RuntimeError,'query aborted'):
                    self.c.verify_original_candidate_with_bounded_busy_retry(
                        entry='synthetic-approved-candidate')
                self.assertEqual(2,run.call_count)
                delay.assert_called_once_with(0.4)

    def test_unknown_sqlite_failure_never_retried_or_misclassified(self):
        for err in (sqlite3.OperationalError('no such table: originals'),
                    self.sql_error(sqlite3.SQLITE_CORRUPT,'database is corrupt')):
            with self.subTest(error=str(err)),\
                 patch.object(self.c,'verify_index_candidate',side_effect=err) as run,\
                 patch.object(self.c.time,'sleep') as delay:
                with self.assertRaises(sqlite3.OperationalError):
                    self.c.verify_original_candidate_with_bounded_busy_retry(
                        entry='synthetic-approved-candidate')
                self.assertEqual(1,run.call_count)
                delay.assert_not_called()

    def test_real_private_sqlite_exclusive_lock_carries_busy_code(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'exclusive-lock-test.sqlite3'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE important_source(val INTEGER)')
                db.execute('INSERT INTO important_source VALUES (1)')
            owner=sqlite3.connect(path)
            other=sqlite3.connect(path,timeout=0)
            try:
                owner.execute('BEGIN EXCLUSIVE')
                with self.assertRaises(sqlite3.OperationalError) as raised:
                    other.execute('SELECT * FROM important_source').fetchall()
                self.assertTrue(self.c._sqlite_busy_or_locked(raised.exception))
                self.assertEqual(sqlite3.SQLITE_BUSY,
                                 raised.exception.sqlite_errorcode & 255)
            finally:
                owner.rollback();other.close();owner.close()



if __name__=='__main__':
    unittest.main()
