"""Synthetic source fixtures: real FTS/SQLite, exact mocked physical extraction."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import unittest
from unittest.mock import patch

from file_system_catalog import verified_original_pdf_bundle as bundle
from file_system_catalog.verified_pdf_neighbor_context import (
    PhysicalPdfPageContextUnavailable, verified_page_neighbors,
)
import test_approved_original_catalog_discovery as fixture


class OriginalBundleTests(unittest.TestCase):
    def setUp(self):
        f = fixture.ApprovedOriginalCatalogNavigationTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f = f
        self.path = "graphics/clothing-ray-wave-rendering.pdf"
        self.original = f.records[self.path]["source"]
        self.derived = f.derived / (self.path + ".txt")
        self.derived.parent.mkdir(parents=True, exist_ok=True)
        self.pages = {
            1: b"The laboratory scenario is fictional, not a production guarantee.\n",
            2: b"Zephyr calibration measures the temperature of a simulated component.\n",
            3: b"Cobalt qualification applies only to the independently simulated group.\n",
            4: b"The reported results do not establish commercial safety or real measurements.\n",
        }
        self.derived.write_text("".join(
            f"[[SOURCE UNIT: PDF page {n}]]\n" + text.decode()
            for n, text in self.pages.items()))
        with sqlite3.connect(f.sm) as db:
            db.execute("UPDATE originals SET status='complete',derived_path=?,derived_sha256=?,error=NULL WHERE source_path=?",
                       (self.path + ".txt", hashlib.sha256(self.derived.read_bytes()).hexdigest(), self.path))
        self.queries = ["Zephyr calibration temperature", "Cobalt qualification simulated group"]
        self.args = dict(original_path=self.path, queries=self.queries, original_root=f.orig,
                         derived_root=f.derived, catalog=f.manifest, acquired_ledger=f.ledger,
                         source_map_db=f.sm, native_db=f.native, top=1, snippet_characters=350)
        self.calls = []
        self.addCleanup(patch.stopall)
        for mod in ("publisher_pdf_page", "verified_pdf_neighbor_context"):
            patch("file_system_catalog." + mod + "._poppler", side_effect=self.poppler).start()

    def poppler(self, cmd, fd, deadline):
        self.calls.append(cmd)
        if cmd[0] == "/usr/bin/pdfinfo":
            return b"Pages: 4\n"
        return self.pages.get(int(cmd[cmd.index("-f") + 1]))

    def run_bundle(self, **kw):
        return bundle.search_original_pdf_bundle(**{**self.args, **kw})

    def test_two_queries_keep_ranked_centers_and_deduplicate_adjacent_pages(self):
        before = {p: p.read_bytes() for p in (self.original, self.derived, self.f.sm,
                                             self.f.native, self.f.manifest, self.f.ledger)}
        x = self.run_bundle()
        self.assertEqual([2, 3], x["distinct_verified_center_pages_in_priority_order"])
        self.assertEqual([1, 2, 3, 4], [p["physical_page"] for p in x["returned_context_pages"]])
        self.assertEqual([1, 2], [a["query_index"] for p in x["returned_context_pages"]
                                 for a in p["ranked_source_anchors"]])
        self.assertTrue(x["all_queries_have_verified_center_context"])
        self.assertTrue(x["all_requested_context_pages_have_usable_text"])
        self.assertFalse(x["factual_answer_verified"])
        self.assertFalse(x["cross_store_atomic_immutable_source_generation_pinned"])
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_budget_keeps_centers_before_neighbors_and_reports_omissions(self):
        x = self.run_bundle(page_budget=2)
        self.assertEqual([2, 3], [p["physical_page"] for p in x["returned_context_pages"]])
        self.assertEqual([1, 4], x["pages_omitted_due_to_return_budget"])
        self.assertTrue(x["all_queries_have_verified_center_context"])
        self.assertFalse(x["all_requested_context_pages_have_usable_text"])
        with self.assertRaisesRegex(ValueError, "cannot hold"):
            self.run_bundle(page_budget=1)

    def test_same_page_keeps_both_query_anchors(self):
        x = self.run_bundle(queries=["Zephyr calibration", "temperature component"])
        self.assertEqual([2], x["distinct_verified_center_pages_in_priority_order"])
        center = next(p for p in x["returned_context_pages"] if p["physical_page"] == 2)
        self.assertEqual([1, 2], [a["query_index"] for a in center["ranked_source_anchors"]])

    def test_no_anchor_for_one_query_is_not_complete_context(self):
        x = self.run_bundle(queries=["Zephyr calibration", "unmatchedunicorn"])
        self.assertEqual([2], x["query_indices_without_verified_centers"])
        self.assertFalse(x["all_queries_have_verified_center_context"])
        self.assertFalse(x["all_requested_context_pages_have_usable_text"])

    def test_unavailable_neighbor_is_not_fabricated(self):
        self.pages[1] = None
        x = self.run_bundle()
        self.assertEqual("adjacent_original_pdf_page_text_unavailable",
                         x["returned_context_pages"][0]["status"])
        self.assertIsNone(x["returned_context_pages"][0]["extracted_page_text"])
        self.assertFalse(x["all_requested_context_pages_have_usable_text"])

    def test_corrupted_neighbor_remains_unknown_and_clean_centers_work(self):
        self.pages[1]=b"Valid prose containing a corrupt "+bytes.fromhex("efbfbd")+b" glyph."
        r=self.run_bundle(include_reading_order=True)
        page=r["returned_context_pages"][0]
        self.assertEqual("adjacent_original_pdf_page_text_unavailable",page["status"])
        self.assertIsNone(page["extracted_page_text"])
        self.assertTrue(r["all_queries_have_verified_center_context"])
        self.assertFalse(r["all_requested_context_pages_have_usable_text"])

    def test_consistent_digest_cannot_upgrade_damaged_layout_or_alternate(self):
        def mutate(*args, **kw):
            r=verified_page_neighbors(*args, **kw)
            page=next(x for x in r["pages"] if x["physical_page"]==kw["requested_page"])
            body=page["extracted_page_text"]+"\ufffd"
            page.update(extracted_page_text=body,extracted_text_sha256=hashlib.sha256(body.encode()).hexdigest(),
                        text_characters=len(body),physical_page_poppler_sha256=hashlib.sha256(body.encode()).hexdigest())
            return r
        with patch.object(bundle,"verified_page_neighbors",side_effect=mutate):
            with self.assertRaisesRegex(ValueError,"physical page text or digest"):
                self.run_bundle()
        def bad_alt(*args, **kw):
            r=verified_page_neighbors(*args, **kw)
            if kw.get("include_center_reading_order"):
                a=r["optional_center_reading_order_projection"]
                body=a["extracted_page_text"]+"\ufffd"
                digest=hashlib.sha256(body.encode()).hexdigest()
                a.update(extracted_page_text=body,extracted_text_sha256=digest,reading_order_poppler_sha256=digest,text_characters=len(body))
            return r
        with patch.object(bundle,"verified_page_neighbors",side_effect=bad_alt):
            with self.assertRaisesRegex(ValueError,"alternate reading-order text digest"):
                self.run_bundle(include_reading_order=True)

    def test_unavailable_center_is_explicit(self):
        def read(*args, **kw):
            if kw["requested_page"] == 2:
                raise PhysicalPdfPageContextUnavailable("synthetic extraction unavailable")
            return verified_page_neighbors(*args, **kw)
        with patch.object(bundle, "verified_page_neighbors", side_effect=read):
            x = self.run_bundle(neighbor_radius=0)
        self.assertEqual(2, x["unavailable_center_pages"][0]["physical_page"])
        self.assertFalse(x["all_ranked_center_pages_have_complete_context"])
        self.assertFalse(x["all_queries_have_verified_center_context"])

    def test_role_separation_retains_raw_ranks(self):
        x = self.run_bundle(separate_probable_references=True)
        self.assertEqual(2, len(x["raw_query_results_before_role_separation"]))
        self.assertEqual(2, len(x["query_results_in_input_order"]))

    def test_wrong_query_digest_and_original_id_rejected(self):
        original_reader = bundle.search_large_original_source
        for key, value in (("query_sha256", "0"*64), ("native_filedb_original_id", 99),
                           ("derived_sha256", "1"*64)):
            with self.subTest(key=key):
                def altered(**kw):
                    r = original_reader(**kw)
                    r[key] = value
                    return r
                with patch.object(bundle, "search_large_original_source", side_effect=altered):
                    with self.assertRaisesRegex(ValueError, "matching current"):
                        self.run_bundle()

    def test_changed_page_digest_or_offset_rejected(self):
        original_reader = bundle.search_large_original_source
        for key, value in (("page_text_sha256", "0"*64), ("start_char", 1)):
            with self.subTest(key=key):
                def altered(**kw):
                    r = original_reader(**kw)
                    p = r["source_excerpt_candidates"][0]["physical_PDF_page_validation"]
                    p[key] = value
                    if key == "start_char":
                        p["end_char"] += 1
                    return r
                with patch.object(bundle, "search_large_original_source", side_effect=altered):
                    with self.assertRaisesRegex(ValueError, "physical page or exact"):
                        self.run_bundle()

    def test_native_id_change_after_context_rejected(self):
        def mutate(*args, **kw):
            result = verified_page_neighbors(*args, **kw)
            with sqlite3.connect(self.f.native) as db:
                db.execute("UPDATE filesystem_entries SET id=77 WHERE relative_path_display=?", (self.path,))
            return result
        with patch.object(bundle, "verified_page_neighbors", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "revision changed during context"):
                self.run_bundle()

    def test_catalog_change_after_context_rejected(self):
        def mutate(*args, **kw):
            result = verified_page_neighbors(*args, **kw)
            j = json.loads(self.f.manifest.read_text())
            j["sources"][0]["title"] = "Changed synthetic title"
            self.f.manifest.write_text(json.dumps(j))
            return result
        with patch.object(bundle, "verified_page_neighbors", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "revision changed during context"):
                self.run_bundle()

    def test_reading_order_is_opt_in_and_layout_identity_remains(self):
        normal = self.run_bundle()
        self.assertIsNone(normal["all_returned_pages_have_reading_order"])
        self.assertFalse(any("alternate_reading_order" in p for p in normal["returned_context_pages"]))
        x = self.run_bundle(include_reading_order=True)
        self.assertTrue(x["all_returned_pages_have_reading_order"])
        self.assertEqual([1, 2, 3, 4], x["returned_reading_order_pages"])
        for base, alt in zip(normal["returned_context_pages"], x["returned_context_pages"]):
            self.assertEqual(base["physical_page_poppler_sha256"], alt["physical_page_poppler_sha256"])
            self.assertEqual(base["ranked_source_anchors"], alt["ranked_source_anchors"])
            self.assertTrue(alt["alternate_reading_order"]["does_not_replace_verified_layout_excerpt_or_offsets"])

    def test_unavailable_reading_order_does_not_replace_layout(self):
        def extraction(cmd, fd, deadline):
            if cmd[0] == "/usr/bin/pdftotext" and "-layout" not in cmd:
                return None
            return self.poppler(cmd, fd, deadline)
        with patch("file_system_catalog.verified_pdf_neighbor_context._poppler", side_effect=extraction):
            x = self.run_bundle(include_reading_order=True)
        self.assertEqual([1, 2, 3, 4], x["returned_pages_without_reading_order"])
        self.assertTrue(x["all_requested_context_pages_have_usable_text"])
        self.assertFalse(x["all_returned_pages_have_reading_order"])

    def test_changed_alternate_projection_digest_rejected(self):
        def mutate(*args, **kw):
            result = verified_page_neighbors(*args, **kw)
            if kw.get("include_center_reading_order"):
                result["optional_center_reading_order_projection"]["reading_order_poppler_sha256"] = "0"*64
            return result
        with patch.object(bundle, "verified_page_neighbors", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "alternate reading-order text digest"):
                self.run_bundle(include_reading_order=True)

    def test_final_revision_fence_follows_reading_order_extraction(self):
        def mutate(*args, **kw):
            result = verified_page_neighbors(*args, **kw)
            if kw.get("include_center_reading_order"):
                with sqlite3.connect(self.f.native) as db:
                    db.execute("UPDATE filesystem_entries SET id=77 WHERE relative_path_display=?", (self.path,))
            return result
        with patch.object(bundle, "verified_page_neighbors", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "revision changed during context"):
                self.run_bundle(include_reading_order=True)

    def test_invalid_budget_queries_and_radius_rejected_before_io(self):
        for kw in (dict(queries=["one"]), dict(queries=["same", "same"]),
                   dict(neighbor_radius=2), dict(page_budget=True), dict(top=4)):
            with self.subTest(kw=kw):
                with self.assertRaisesRegex(ValueError, "invalid bounded"):
                    self.run_bundle(**kw)
        self.assertEqual([], self.calls)


if __name__ == "__main__":
    unittest.main()
