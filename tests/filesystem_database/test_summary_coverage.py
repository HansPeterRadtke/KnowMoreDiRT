"""Revision-aware native KMD summary completeness checks; no production writes."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import unittest
from file_system_catalog.summary_coverage import (
    current_completed_originals, pending_failures, summary_progress_metrics,
    current_source_backlog_by_folder,
)

class RevisionCoverageTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
          CREATE TABLE filesystem_entries(
            id INTEGER PRIMARY KEY,relative_path_display TEXT,entry_type TEXT);
          CREATE TABLE content_chunks(
            chunk_id TEXT PRIMARY KEY,filesystem_entry_id INTEGER,collection_id TEXT,
            content_sha256 TEXT,start_char INTEGER,end_char INTEGER);
          CREATE TABLE content_representations(
            chunk_id TEXT,prompt_version TEXT,representation_kind TEXT,
            analysis_status TEXT,generation_json TEXT,representation_text TEXT,
            representation_text_sha256 TEXT);
        """)
        self.names = [
            "current.pdf","revised.pdf","leaf.pdf","truncated.pdf",
            "invalid-summary.pdf","wrong-source.pdf","wrong-root.pdf"
        ]
        self.original = "a"*64
        self.derived = "b"*64
        self.sources = {p:(self.original,self.derived,(i+1)*1000)
                        for i,p in enumerate(self.names)}
        for i,p in enumerate(self.names,1):
            self.db.execute("INSERT INTO filesystem_entries VALUES(?,?,?)",(i,p,"file"))
        self.db.commit()

    def add(self,path,*,orig=None,derived=None,tree=None,start=0,end=10000,
            kind="summary_long",source_kind="file",text="Source summary",
            text_hash=None,analysis_status="complete",metadata_override=None):
        i=self.names.index(path)+1
        orig=self.original if orig is None else orig
        derived=self.derived if derived is None else derived
        tree=derived if tree is None else tree
        self.db.execute("INSERT INTO content_chunks VALUES(?,?,?,?,?,?)",
                        (path,i,"library:summary",orig,start,end))
        meta = {
            "original_sha256":orig,
            "derived_sha256":derived,
            "source_tree_sha256":tree,
            "source_start_char":start,
            "source_end_char":end,
            "node_id":"root:"+path,
        }
        if metadata_override:
            meta.update(metadata_override)
        self.db.execute("INSERT INTO content_representations VALUES(?,?,?,?,?,?,?)",
                        (path,"kmd-hierarchical-source-summary-v1",kind,
                        analysis_status,json.dumps(meta),text,
                        text_hash or hashlib.sha256(text.encode()).hexdigest()))
        self.db.commit()

    def test_root_complete_revision_rules(self):
        self.add("current.pdf")
        self.add("revised.pdf",derived="f"*64,tree="f"*64)
        self.add("leaf.pdf",kind="summary")
        self.add("truncated.pdf",tree="c"*64)
        self.add("invalid-summary.pdf",text_hash="0"*64)
        self.add("wrong-source.pdf",orig="d"*64)
        self.add("wrong-root.pdf",metadata_override={"source_start_char":8})
        got=current_completed_originals(self.db,self.sources)
        self.assertEqual({"current.pdf"},got)

    def test_pending_failure_receipts_follow_the_current_revision_and_native_root(self):
        self.add("current.pdf")
        sources = [(p, *row) for p, row in self.sources.items()]
        def identity(p, derived):
            return hashlib.sha256((p + "\0" + self.original + "\0" + derived).encode()).hexdigest()
        recorded = {
            "current.pdf": {"identity": identity("current.pdf", self.derived)},
            "leaf.pdf": {"identity": identity("leaf.pdf", self.derived)},
            "revised.pdf": {"identity": identity("revised.pdf", "c" * 64)},
            "retired.pdf": {"attempts": 3},
            "truncated.pdf": {"attempts": 2},
        }
        completed = current_completed_originals(self.db, self.sources)
        self.assertEqual({"leaf.pdf", "truncated.pdf"}, set(pending_failures(recorded, sources, completed)))
        self.assertEqual(len(recorded), 5)

    def test_multiple_versions_only_current_one_qualifies(self):
        self.add("current.pdf",derived="f"*64,tree="f"*64)
        self.assertEqual(set(),current_completed_originals(self.db,self.sources))
        self.db.execute("DELETE FROM content_representations WHERE chunk_id=?",("current.pdf",))
        self.db.execute("DELETE FROM content_chunks WHERE chunk_id=?",("current.pdf",))
        self.add("current.pdf")
        self.assertEqual({"current.pdf"},current_completed_originals(self.db,self.sources))
        self.sources["current.pdf"]=(self.original,"c"*64,1000)
        self.assertEqual(set(),current_completed_originals(self.db,self.sources))

    def test_incomplete_span_under_original_body_character_count_is_not_complete(self):
        # The extracted body count excludes the provenance header. Even a
        # forged source_tree_sha for the entire derivative cannot make an
        # 800-character root cover a 1,000-character source body.
        self.add("current.pdf",start=0,end=800)
        diagnostics={}
        self.assertEqual(set(),current_completed_originals(
            self.db,self.sources,diagnostics=diagnostics))
        self.assertEqual(1,diagnostics[
            "current_root_candidates_with_impossibly_short_source_span_excluded"])
        self.assertEqual(0,diagnostics["unique_current_source_root_documents"])
        self.assertFalse(diagnostics[
            "every_complete_root_graph_and_publisher_original_full_SHA_checked"])

    def test_duplicated_current_root_is_ambiguous_not_complete(self):
        self.add("current.pdf",start=0,end=10000)
        self.db.execute(
            """INSERT INTO content_chunks
               SELECT 'duplicate-valid-root',filesystem_entry_id,
                      collection_id,content_sha256,start_char,end_char
               FROM content_chunks WHERE chunk_id='current.pdf'""")
        self.db.execute(
            """INSERT INTO content_representations
               SELECT 'duplicate-valid-root',prompt_version,
                      representation_kind,analysis_status,generation_json,
                      representation_text,representation_text_sha256
               FROM content_representations WHERE chunk_id='current.pdf'""")
        self.db.commit()
        diagnostics={}
        self.assertEqual(set(),current_completed_originals(
            self.db,self.sources,diagnostics=diagnostics))
        self.assertEqual(1,diagnostics[
            "ambiguous_duplicate_current_source_root_documents_excluded"])
        self.db.execute(
            "DELETE FROM content_representations WHERE chunk_id='duplicate-valid-root'")
        self.db.execute(
            "DELETE FROM content_chunks WHERE chunk_id='duplicate-valid-root'")
        self.db.commit()
        self.assertEqual({"current.pdf"},current_completed_originals(
            self.db,self.sources))

    def test_diagnostics_are_optional_and_strictly_typed(self):
        self.add("current.pdf")
        self.assertEqual({"current.pdf"},current_completed_originals(
            self.db,self.sources))
        with self.assertRaisesRegex(ValueError,"dictionary"):
            current_completed_originals(self.db,self.sources,diagnostics=[])

    def test_text_percent_and_document_percent_are_not_interchangeable(self):
        scores=summary_progress_metrics(
            {"small":("a","b",100),"large":("a","b",9900)},
            {"small","outside"}
        )
        self.assertEqual(50.0,scores["percentage"])
        self.assertEqual(1.0,scores["text_percentage"])
        self.assertEqual(100,scores["indexed_text_characters"])
        self.assertEqual(10000,scores["eligible_text_characters"])
        self.assertEqual(1,scores["remaining_originals"])
        self.assertIn("excluding_provenance",scores["content_progress_basis"])

    def test_folder_backlog_reports_source_characters_not_just_document_numbers(self):
        src={
            "ai-agents/paper-1.pdf":("a"*64,"b"*64,100),
            "ai-agents/paper-2.pdf":("c"*64,"d"*64,9900),
            "infrastructure/book-1.pdf":("e"*64,"f"*64,15000),
            "infrastructure/book-2.pdf":("a"*64,"d"*64,5000),
            "graphics/material.html":("a"*64,"f"*64,500),
        }
        item=current_source_backlog_by_folder(src,{"ai-agents/paper-1.pdf",
                                          "infrastructure/book-2.pdf"})
        self.assertEqual(3,item["eligible_folders"])
        self.assertEqual(3,item["pending_originals_total"])
        rows=item["folders_by_pending_extracted_body_characters"]
        self.assertEqual(["infrastructure","ai-agents","graphics"],
                         [x["folder"] for x in rows])
        self.assertEqual(15000,rows[0]["pending_extracted_body_characters"])
        self.assertEqual(9900,rows[1]["pending_extracted_body_characters"])
        self.assertEqual(500,rows[2]["pending_extracted_body_characters"])
        self.assertEqual(1.0,rows[1]["complete_extracted_body_percentage"])
        self.assertEqual(50.0,rows[1]["complete_originals_percentage"])
        self.assertEqual("infrastructure/book-1.pdf",
                         item["largest_pending_originals_by_extracted_body_characters"][0]["original_path"])
        self.assertTrue(item["not_a_publisher_original_full_byte_or_native_recursive_tree_SHA_audit"])

    def test_folder_backlog_bounds_and_invalid_source_paths_fail_closed(self):
        for limit in (0,31,True,1.5):
            with self.subTest(limit=limit),self.assertRaisesRegex(ValueError,"bounded"):
                current_source_backlog_by_folder({"docs/a.pdf":("a","b",100)},set(),
                                                 max_folders=limit)
        for path in ("../escape", "/absolute.pdf", "docs/../escape", "docs//bad.pdf",
                     "docs"+chr(92)+"evil.pdf"):
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,"source path"):
                current_source_backlog_by_folder({path:("a","b",100)},set())
        with self.assertRaisesRegex(ValueError,"source path"):
            current_source_backlog_by_folder({"x/y":("a","b",True)},set())
        empty=current_source_backlog_by_folder({},set())
        self.assertEqual(0,empty["eligible_folders"])
        self.assertEqual([],empty["folders_by_pending_extracted_body_characters"])

    def test_empty_corpus_is_well_defined(self):
        self.assertEqual(set(),current_completed_originals(self.db,{}))
        out=summary_progress_metrics({},set())
        self.assertEqual(0.0,out["percentage"])
        self.assertEqual(0.0,out["text_percentage"])

if __name__=="__main__":
    unittest.main()
