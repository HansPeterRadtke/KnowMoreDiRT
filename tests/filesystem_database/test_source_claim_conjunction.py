"""Explicit conjunction composition, not an automatic semantic reasoner."""
from __future__ import annotations

import copy
import hashlib
import itertools
import unittest

from file_system_catalog.source_claim_conjunction import (
    aggregate_conjunction, prepare_conjunction,
)


def source(text, **extra):
    return {"kind": "synthetic_fixture", "title": "Fixture",
            "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest(), **extra}


def fixture():
    atoms = [{"id": "metric", "claim": "Experiment R reported 86.1 percent."},
             {"id": "scope", "claim": "Experiment R excluded spontaneous speech."}]
    sources = {"p": source("Experiment R reported 86.1 percent."),
               "q": source("Experiment R excluded spontaneous speech.")}
    return atoms, sources


def responses(plan, values):
    return [{**c, "relation": v} for c, v in zip(plan["cells"], values, strict=True)]


class ExplicitConjunctionTests(unittest.TestCase):
    def setUp(self):
        self.atoms, self.sources = fixture()
        self.plan = prepare_conjunction("case", self.atoms, self.sources)

    def evaluate(self, values):
        return aggregate_conjunction("case", self.atoms, self.sources,
                                     responses(self.plan, values))

    def test_separate_supports_combine_but_missing_is_not_support(self):
        good = self.evaluate(["yes", "unknown", "unknown", "yes"])
        self.assertEqual("supports", good["candidate_label"])
        self.assertEqual(["p", "q"], good["support_evidence_ids"])
        self.assertEqual([], good["refutation_evidence_ids"])
        self.assertFalse(good["scope_and_semantic_judgments_independently_verified"])
        self.assertFalse(good["original_bytes_reverified_by_composition"])
        self.assertFalse(good["safe_to_cutover_live"])
        bad = self.evaluate(["yes", "unknown", "unknown", "unknown"])
        self.assertEqual("insufficient", bad["candidate_label"])
        self.assertEqual([], bad["support_evidence_ids"])
        self.assertEqual(["scope"], bad["unestablished_atom_ids"])
        self.assertEqual(["p"], bad["atoms"][0]["support_evidence_ids"])

    def test_refutation_and_partial_conflict_are_distinct(self):
        bad = self.evaluate(["yes", "unknown", "unknown", "no"])
        self.assertEqual("contradicts", bad["candidate_label"])
        self.assertEqual(["q"], bad["refutation_evidence_ids"])
        self.assertEqual([], bad["support_evidence_ids"])
        conflict = self.evaluate(["yes", "no", "unknown", "yes"])
        self.assertEqual("conflict", conflict["candidate_label"])
        self.assertEqual(["p", "q"], conflict["support_evidence_ids"])
        self.assertEqual(["q"], conflict["refutation_evidence_ids"])
        partial = self.evaluate(["yes", "no", "unknown", "unknown"])
        self.assertEqual("contradicts", partial["candidate_label"])
        self.assertEqual("conflict", partial["atoms"][0]["candidate_label"])
        self.assertEqual("insufficient", partial["atoms"][1]["candidate_label"])

    def test_complete_truth_tables_against_independent_proof_predicates(self):
        # Exhaustive 2- and 3-atom/two-source states, including all unknown,
        # explicit negative witnesses, multiple support and opposing evidence.
        for n in (2, 3):
            atoms = [{"id": f"a{i}", "claim": f"Scoped proposition {i}."}
                     for i in range(n)]
            plan = prepare_conjunction("truth-table", atoms, self.sources)
            count = 0
            for values in itertools.product(("yes", "no", "unknown"), repeat=2*n):
                result = aggregate_conjunction("truth-table", atoms, self.sources,
                                               responses(plan, values))
                matrix = [values[2*i:2*i+2] for i in range(n)]
                # Independent witness enumeration: any assignment of exactly
                # one source per atom is a positive proof iff all chosen yes.
                positive = any(all(matrix[i][j] == "yes" for i, j in enumerate(witness))
                               for witness in itertools.product(range(2), repeat=n))
                negative = any("no" in row for row in matrix)
                expected = {(True, True): "conflict", (True, False): "supports",
                            (False, True): "contradicts", (False, False): "insufficient"}
                self.assertEqual(expected[positive, negative], result["candidate_label"])
                self.assertEqual(positive, bool(result["support_evidence_ids"]))
                self.assertEqual(negative, bool(result["refutation_evidence_ids"]))
                count += 1
            self.assertEqual(3**(2*n), count)

    def test_bindings_detect_changed_case_atom_source_and_full_matrix(self):
        rows = responses(self.plan, ["yes", "unknown", "unknown", "yes"])
        for case, atoms, sources in [
            ("other", self.atoms, self.sources),
            ("case", [self.atoms[0], {"id":"scope", "claim":"Experiment R included speech."}], self.sources),
            ("case", list(reversed(self.atoms)), self.sources),
            ("case", self.atoms, {**self.sources, "q": source("Changed source.")}),
            ("case", self.atoms, {**self.sources, "q": {**self.sources["q"], "title":"Changed title"}}),
        ]:
            with self.subTest(case=case, atoms=atoms, sources=sources):
                with self.assertRaises(ValueError):
                    aggregate_conjunction(case, atoms, sources, rows)
        self.assertEqual(self.plan, prepare_conjunction("case", self.atoms,
                         dict(reversed(list(self.sources.items())))))
        self.assertEqual(self.evaluate(["yes", "unknown", "unknown", "yes"]),
                         aggregate_conjunction("case", self.atoms, self.sources,
                                               list(reversed(rows))))

    def test_original_revision_and_offsets_bound(self):
        text = self.sources["p"]["text"]
        self.sources["p"] = source(text, kind="publisher_pdf_reading_order_span",
            source_path="approved/paper.pdf", source_url="https://example.invalid/original",
            original_sha256="a"*64, derived_sha256="b"*64, page_text_sha256="c"*64,
            physical_page=2, start_char=4, end_char=4+len(text))
        plan = prepare_conjunction("case", self.atoms, self.sources)
        rows = responses(plan, ["yes", "unknown", "unknown", "yes"])
        for patch in ({"original_sha256":"d"*64}, {"derived_sha256":"d"*64},
                      {"page_text_sha256":"d"*64}, {"physical_page":3},
                      {"start_char":5, "end_char":5+len(text)},
                      {"source_url":"https://example.invalid/different"}):
            changed = copy.deepcopy(self.sources)
            changed["p"].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                aggregate_conjunction("case", self.atoms, changed, rows)

    def test_missing_duplicate_extra_invalid_or_stale_cells_raise(self):
        rows = responses(self.plan, ["yes", "unknown", "unknown", "yes"])
        for bad in (rows[:-1], rows+[rows[0]], [rows[0]]*4,
                    [{**rows[0], "relation": True}, *rows[1:]],
                    [{**rows[0], "relation": "conflict"}, *rows[1:]],
                    [{**rows[0], "binding_sha256": "0"*64}, *rows[1:]],
                    [{**rows[0], "evidence_id": "unseen"}, *rows[1:]],
                    [{**rows[0], "answer": "yes"}, *rows[1:]],
                    [{**rows[0], "atom_id": ["metric"]}, *rows[1:]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                aggregate_conjunction("case", self.atoms, self.sources, bad)

    def test_bounds_duplicate_atom_source_and_unverified_text(self):
        for atoms, sources in [
            (self.atoms[:1], self.sources),
            (self.atoms*3, self.sources),
            ([self.atoms[0], self.atoms[0]], self.sources),
            ([self.atoms[0], {**self.atoms[0], "id":"different"}], self.sources),
            ([{**self.atoms[0], "claim":" "}, self.atoms[1]], self.sources),
            ([{**self.atoms[0], "claim":"x"*1001}, self.atoms[1]], self.sources),
            ([{**self.atoms[0], "operator":"or"}, self.atoms[1]], self.sources),
            (self.atoms, {}),
            (self.atoms, {str(i):source(str(i)) for i in range(5)}),
            (self.atoms, {"a":source("same"), "b":source("same")}),
            (self.atoms, {str(i):source(str(i)*4000) for i in range(3)}),
            (self.atoms, {"p":{**self.sources["p"], "text":"changed"}}),
        ]:
            with self.subTest(atoms_count=len(atoms), sources_count=len(sources)), self.assertRaises(ValueError):
                prepare_conjunction("case", atoms, sources)

    def test_one_source_can_support_both_atoms_without_independence_claim(self):
        sources = {"both":source("Both explicit atoms appear here.")}
        plan = prepare_conjunction("same-source", self.atoms, sources)
        result = aggregate_conjunction("same-source", self.atoms, sources,
                                       responses(plan, ["yes","yes"]))
        self.assertEqual("supports", result["candidate_label"])
        self.assertEqual(["both"], result["support_evidence_ids"])


if __name__ == "__main__":
    unittest.main()
