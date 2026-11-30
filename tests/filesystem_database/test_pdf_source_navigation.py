"""PDF excerpt navigation diagnostics are conservative and source-preserving."""
from __future__ import annotations

from copy import deepcopy
import pytest

from file_system_catalog.pdf_source_navigation import (
    classify_pdf_source_excerpt, role_annotated_publisher_result
)

TOC = """................................. 301
19.2 FLIP .......................................................... 303
19.3 The Tool ...................................................... 307
Part III: Sampling .................................................. 325
Chapter 20: Multiple Importance Sampling 101 ....................... 327
20.1 Direct Light Estimation ....................................... 327
20.2 A Path Tracer with MIS ........................................ 335
"""
BODY = """CHAPTER 20

MULTIPLE IMPORTANCE
SAMPLING 101

ABSTRACT
We present the basics of multiple importance sampling,
a well-known algorithm that can lower the amount of noise
in a path tracer significantly by combining multiple sampling
strategies. In the context of direct light estimation it helps
choose between multiple candidate sampling methods.
"""
BODY_WITH_ONE_DOTTED_LINE = """Our method includes a synthetic table entry:
Test sample ......................................... 50
The rest of this paragraph discusses observations and
direct-light estimation under stochastic sampling strategies.
"""


def hit(excerpt, *, page=2, status="verified"):
    return {
        "source_section_from_extracted_derivative_not_a_physical_page_claim": f"PDF page {page}",
        "original_derived_excerpt": excerpt,
        "physical_PDF_page_validation": {"status": status, "page": page},
        "independent_physical_PDF_page_verified": status == "verified",
    }


def original(*hits):
    return {
        "original_path": "graphics/raytracing/volume.pdf",
        "source_excerpt_candidates": list(hits),
        "complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query": True,
        "returned_extracted_source_passage_candidates": len(hits),
        "independently_physically_verified_publisher_PDF_pages": sum(
            x["independent_physical_PDF_page_verified"] for x in hits
        ),
        "existing_source_identity": "do-not-rewrite",
    }


def test_actual_toc_shape_labeled_navigation_only():
    a = classify_pdf_source_excerpt(TOC, {"status": "verified", "page": 9})
    assert a["classification"] == "probable_table_of_contents"
    assert a["visible_dotted_leader_page_reference_lines"] >= 5
    assert a["pdf_physical_page_location_verified"] is True
    assert a["non_toc_excerpt_proves_factual_claim"] is False


def test_actual_science_paragraph_not_mislabeled_as_toc():
    a = classify_pdf_source_excerpt(BODY, {"status": "verified", "page": 368})
    assert a["classification"] == "unclassified_original_text"
    assert a["non_toc_excerpt_proves_factual_claim"] is False


def test_single_dotted_line_in_real_paragraph_remains_uncategorized():
    assert classify_pdf_source_excerpt(
        BODY_WITH_ONE_DOTTED_LINE, {"status": "verified"}
    )["classification"] == "unclassified_original_text"


def test_bare_contents_heading_is_not_enough_to_claim_toc():
    assert classify_pdf_source_excerpt(
        "Table of Contents\nOne short useful paragraph, not an index.",
        {"status": "verified"}
    )["classification"] == "unclassified_original_text"


def test_heading_plus_two_leaders_is_likely_contents():
    a = classify_pdf_source_excerpt(
        "Table of Contents\nChapter 1 .............. 12\nChapter 2 ............... 18\n",
        {"status": "verified"},
    )
    assert a["classification"] == "probable_table_of_contents"


def test_no_source_status_upgrade():
    a = classify_pdf_source_excerpt(TOC, {"status": "unverified", "reason": "page text mismatch"})
    assert a["pdf_physical_page_location_verified"] is False
    assert a["publisher_intent_independently_inferred"] is False


def test_source_order_unchanged_by_annotation_default():
    src = original(hit(BODY, page=368), hit(TOC, page=9))
    prior = deepcopy(src)
    got = role_annotated_publisher_result(
        src, separate_probable_toc=False, requested_passages=2
    )
    assert [x["physical_PDF_page_validation"]["page"] for x in got["source_excerpt_candidates"]] == [368, 9]
    assert got["possible_toc_navigation_excerpts_separate_from_source_passages"] == []
    assert got["independently_physically_verified_publisher_PDF_pages"] == 2
    assert src == prior
    assert got["existing_source_identity"] == "do-not-rewrite"


def test_opt_in_separation_preserves_navigation_original_and_fills_body():
    src = original(hit(TOC, page=9), hit(BODY, page=368),
                   hit("A practical body passage with only one dotted line: ...... 10", page=370))
    got = role_annotated_publisher_result(
        src, separate_probable_toc=True, requested_passages=2
    )
    assert [x["physical_PDF_page_validation"]["page"]
            for x in got["source_excerpt_candidates"]] == [368, 370]
    assert [x["physical_PDF_page_validation"]["page"]
            for x in got["possible_toc_navigation_excerpts_separate_from_source_passages"]] == [9]
    assert got["independently_physically_verified_publisher_PDF_pages"] == 2
    assert got["probable_toc_navigation_page_occurrences_in_separate_group"] == 1
    assert got["pre_role_candidate_count"] == 3
    assert len(src["source_excerpt_candidates"]) == 3


def test_does_not_hide_unverified_physical_location():
    src = original(hit(TOC, page=9, status="unverified"), hit(BODY, page=368))
    got = role_annotated_publisher_result(
        src, separate_probable_toc=True, requested_passages=1
    )
    assert got["probable_toc_navigation_page_occurrences_in_separate_group"] == 0
    assert len(got["possible_toc_navigation_excerpts_separate_from_source_passages"]) == 1
    assert len(got["source_excerpt_candidates"]) == 1


@pytest.mark.parametrize("bad", [None, "", 12, "x"*2101])
def test_reject_unbounded_or_missing_excerpts(bad):
    with pytest.raises(ValueError):
        classify_pdf_source_excerpt(bad, {"status": "verified"})


def test_reject_corrupted_verified_flag_before_navigation():
    bad = original(hit(BODY))
    bad["source_excerpt_candidates"][0]["independent_physical_PDF_page_verified"] = False
    with pytest.raises(ValueError, match="inconsistent"):
        role_annotated_publisher_result(bad, separate_probable_toc=True, requested_passages=1)


def test_reject_unverified_original_identity():
    x = original(hit(BODY))
    x["complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query"] = False
    with pytest.raises(ValueError):
        role_annotated_publisher_result(x, separate_probable_toc=True, requested_passages=1)


def test_original_source_page_count_mismatch_fails_closed():
    src = original(hit(BODY))
    src["independently_physically_verified_publisher_PDF_pages"] = 0
    with pytest.raises(ValueError, match="tally"):
        role_annotated_publisher_result(
            src, separate_probable_toc=True, requested_passages=1
        )


def test_original_source_candidate_count_mismatch_fails_closed():
    src = original(hit(BODY))
    src["returned_extracted_source_passage_candidates"] = 2
    with pytest.raises(ValueError, match="counts"):
        role_annotated_publisher_result(
            src, separate_probable_toc=False, requested_passages=1
        )


def test_suppressed_toc_cannot_be_replaced_by_unrelated_work():
    src = original(hit(TOC, page=9))
    got = role_annotated_publisher_result(
        src, separate_probable_toc=True, requested_passages=1
    )
    assert got["source_excerpt_candidates"] == []
    assert len(got["possible_toc_navigation_excerpts_separate_from_source_passages"]) == 1
    assert got["independently_physically_verified_publisher_PDF_pages"] == 0
    assert got["probable_toc_navigation_page_occurrences_in_separate_group"] == 1
    assert got["existing_source_identity"] == "do-not-rewrite"


BIBLIOGRAPHY = (
    "[11] A. Person, B. Researcher, in Proc. Some Conference, 2025, pp. 100-110.\n"
    "[12] C. Writer, D. Speaker, IEEE Journal of Speech, 2024, vol. 9.\n"
    "[13] E. Researcher, F. Scientist, arXiv preprint arXiv:2501.00001, 2025.\n"
    "[14] G. Author, H. Scientist, in Proc. Another Conference, 2023.\n"
)
MIXED_WITH_TWO_REFERENCES = (
    "This paper ends with disclosure and acknowledgement of grant support.\n"
    "The source gives the training setup and measurements in this passage.\n"
    "[15] I. Researcher, IEEE Workshop, 2023.\n"
    "[16] J. Author, in Proc. Another Conference, 2024.\n"
)
BODY_WITH_BRACKET_CITATIONS = (
    "We use cpWER [29], a constrained permutation word error method [44]. "
    "Following benchmark work [45] we evaluate both speaker-attributed "
    "accuracy and conversational latency under synthetic overlap, without "
    "making the bibliographic references the subject of this source section."
)


def test_probable_bibliography_classified_only_with_multiple_numbered_author_entries():
    proof={"status":"verified","page":10}
    observed=classify_pdf_source_excerpt(BIBLIOGRAPHY,proof)
    assert observed["classification"]=="probable_bibliography"
    assert observed["visible_numbered_bibliography_entries"]==4
    assert observed["bibliography_publication_format_cues"]>=3
    assert not observed["unclassified_excerpt_proves_factual_claim"]


def test_mixed_publisher_discussion_and_references_not_discarded():
    observed=classify_pdf_source_excerpt(MIXED_WITH_TWO_REFERENCES,{"status":"verified"})
    assert observed["classification"]=="unclassified_original_text"
    assert observed["visible_numbered_bibliography_entries"]==2


def test_bracket_citations_inside_experiment_prose_are_not_bibliography_entries():
    observed=classify_pdf_source_excerpt(BODY_WITH_BRACKET_CITATIONS,{"status":"verified"})
    assert observed["classification"]=="unclassified_original_text"
    assert observed["visible_numbered_bibliography_entries"]==0


def test_named_references_heading_with_two_author_entries_classifies_probable_bibliography():
    text="References\n" + "\n".join(BIBLIOGRAPHY.splitlines()[:2])
    result=classify_pdf_source_excerpt(text,{"status":"verified"})
    assert result["classification"]=="probable_bibliography"
    assert result["references_heading_in_excerpt"]


def test_heading_alone_and_single_bib_entry_do_not_force_reference_navigation():
    result=classify_pdf_source_excerpt(
        "References\n[11] A. Person, IEEE Journal of Speech, 2024.",
        {"status":"verified"},
    )
    assert result["classification"]=="unclassified_original_text"


def test_default_preserves_reference_then_body_order_without_separation():
    old=original(hit(BIBLIOGRAPHY,page=10),hit(MIXED_WITH_TWO_REFERENCES,page=9),
                 hit(BODY_WITH_BRACKET_CITATIONS,page=6))
    before=deepcopy(old)
    result=role_annotated_publisher_result(
        old,separate_probable_toc=False,requested_passages=2
    )
    assert [x["physical_PDF_page_validation"]["page"] for x in result["source_excerpt_candidates"]]==[10,9]
    assert result["source_excerpt_candidates"][0]["pdf_source_excerpt_role"]["classification"]=="probable_bibliography"
    assert result["possible_bibliography_navigation_excerpts_separate_from_source_passages"]==[]
    assert result["probable_bibliography_navigation_page_occurrences_in_separate_group"]==0
    assert old==before


def test_optin_reference_group_separates_reference_only_and_preserves_mixed_original():
    old=original(hit(BIBLIOGRAPHY,page=10),hit(MIXED_WITH_TWO_REFERENCES,page=9),
                 hit(BODY_WITH_BRACKET_CITATIONS,page=6))
    result=role_annotated_publisher_result(
        old,separate_probable_toc=False,requested_passages=2,
        separate_probable_references=True,
    )
    assert [x["physical_PDF_page_validation"]["page"] for x in result["source_excerpt_candidates"]]==[9,6]
    assert [x["physical_PDF_page_validation"]["page"] for x in result["possible_bibliography_navigation_excerpts_separate_from_source_passages"]]==[10]
    assert result["independently_physically_verified_publisher_PDF_pages"]==2
    assert result["probable_bibliography_navigation_page_occurrences_in_separate_group"]==1
    assert result["pre_role_candidate_count"]==3
    assert old["source_excerpt_candidates"][0]["original_derived_excerpt"]==BIBLIOGRAPHY


def test_reference_and_toc_can_be_separated_independently_without_losing_pages():
    old=original(hit(TOC,page=8),hit(BIBLIOGRAPHY,page=10),hit(BODY,page=6))
    result=role_annotated_publisher_result(
        old,separate_probable_toc=True,requested_passages=1,
        separate_probable_references=True,
    )
    assert [x["physical_PDF_page_validation"]["page"] for x in result["source_excerpt_candidates"]]==[6]
    assert [x["physical_PDF_page_validation"]["page"] for x in result["possible_toc_navigation_excerpts_separate_from_source_passages"]]==[8]
    assert [x["physical_PDF_page_validation"]["page"] for x in result["possible_bibliography_navigation_excerpts_separate_from_source_passages"]]==[10]
    assert result["probable_toc_navigation_page_occurrences_in_separate_group"]==1
    assert result["probable_bibliography_navigation_page_occurrences_in_separate_group"]==1


def test_unverified_reference_location_never_counts_as_verified_physical_citation():
    old=original(hit(BIBLIOGRAPHY,page=10,status="unverified"),hit(BODY,page=6))
    result=role_annotated_publisher_result(
        old,separate_probable_toc=False,requested_passages=1,
        separate_probable_references=True,
    )
    assert result["probable_bibliography_navigation_page_occurrences_in_separate_group"]==0
    assert result["independently_physically_verified_publisher_PDF_pages"]==1
    assert result["possible_bibliography_navigation_excerpts_separate_from_source_passages"][0]["physical_PDF_page_validation"]["status"]=="unverified"


def test_reject_truthy_non_boolean_reference_separation_flag():
    old=original(hit(BODY,page=6))
    with pytest.raises(ValueError):
        role_annotated_publisher_result(
            old,separate_probable_toc=False,requested_passages=1,
            separate_probable_references=1,
        )


AUTHOR_YEAR_BIBLIOGRAPHY = (
    "R. Researcher and K. Scientist. 2023. Decomposed Prompting: A Modular "
    "Approach for Complex Reasoning. In Proc. ICLR'23.\n"
    "A. Smith and J. Programmer. 2017. Proximal Policy Optimization "
    "Algorithms. CoRR, abs/1707.06347.\n"
    "M. Lahmy and R. Yozevitch. 2025. Fixed-Budget Evidence Assembly "
    "for Retrieval. CoRR, abs/2512.10787.\n"
    "B. Study and A. Researcher. 2025a. Adaptive Query Retrieval "
    "by Reinforcement Learning. In Proc. ACL.\n"
    "A. Scientist. 2016. Modeling Sequential Decisions. Journal of AI.\n"
)
AUTHOR_YEAR_BODY = (
    "In 2017. Results with reinforcement learning advanced substantially. "
    "In 2023. Similar methods improved. In 2025. We measured ablations "
    "for retrieval under HotpotQA. The measured F1 scores changed "
    "with router cost and accuracy. We refer to ICLR 2024 in this body "
    "but discuss the model's experiments rather than listing references."
)


def test_author_year_reference_list_detected_without_bracketed_numbers():
    role=classify_pdf_source_excerpt(AUTHOR_YEAR_BIBLIOGRAPHY,{"status":"verified","page":11})
    assert role["classification"]=="probable_bibliography"
    assert role["visible_numbered_bibliography_entries"]==0
    assert role["visible_author_year_reference_leads"]>=4
    assert role["author_year_distinct_years"]>=2
    assert role["bibliography_publication_format_cues"]>=3
    assert role["unclassified_excerpt_proves_factual_claim"] is False


def test_author_year_nonreference_technical_prose_not_suppressed():
    role=classify_pdf_source_excerpt(AUTHOR_YEAR_BODY,{"status":"verified","page":7})
    assert role["classification"]=="unclassified_original_text"
    assert role["visible_author_year_reference_leads"]<4


def test_only_one_citation_year_does_not_reject_experiment():
    prose="Results in 2025. Error rates improved. The paper references ICLR and CoRR. "
    role=classify_pdf_source_excerpt(prose,{"status":"verified"})
    assert role["classification"]=="unclassified_original_text"


def test_author_year_references_with_no_publication_markers_left_unclassified():
    text=(
       "Alice. 2023. Exploratory Results.\n"
       "Bob. 2017. Measured Experiments.\n"
       "Carol. 2025. Data Processing.\n"
       "Dan. 2016. Error Reporting.\n"
    )
    role=classify_pdf_source_excerpt(text,{"status":"verified"})
    assert role["visible_author_year_reference_leads"]==4
    assert role["classification"]=="unclassified_original_text"


def test_author_year_navigation_preserves_chapter_results_and_original_source():
    old=original(hit(AUTHOR_YEAR_BIBLIOGRAPHY,page=11),
                 hit(AUTHOR_YEAR_BODY,page=7),hit(BODY,page=16))
    prior=deepcopy(old)
    default=role_annotated_publisher_result(
        old,separate_probable_toc=False,requested_passages=2
    )
    assert [x["physical_PDF_page_validation"]["page"]
            for x in default["source_excerpt_candidates"]]==[11,7]
    separated=role_annotated_publisher_result(
        old,separate_probable_toc=False,requested_passages=2,
        separate_probable_references=True
    )
    assert [x["physical_PDF_page_validation"]["page"]
            for x in separated["source_excerpt_candidates"]]==[7,16]
    assert [x["physical_PDF_page_validation"]["page"]
            for x in separated["possible_bibliography_navigation_excerpts_separate_from_source_passages"]]==[11]
    assert separated["independently_physically_verified_publisher_PDF_pages"]==2
    assert separated["probable_bibliography_navigation_page_occurrences_in_separate_group"]==1
    assert separated["existing_source_identity"]=="do-not-rewrite"
    assert old==prior


def test_numbered_bibliography_and_pdf_contents_behavior_still_unchanged():
    assert classify_pdf_source_excerpt(BIBLIOGRAPHY,{"status":"verified"})["classification"]=="probable_bibliography"
    assert classify_pdf_source_excerpt(TOC,{"status":"verified"})["classification"]=="probable_table_of_contents"
    assert classify_pdf_source_excerpt(BODY,{"status":"verified"})["classification"]=="unclassified_original_text"


def test_author_year_results_discussion_with_venues_not_a_bibliography():
    # Regression: years followed by sentence-start capital letters are not
    # author/year citations without a preceding person-name-like lead.
    body=(
        "In 2017. Results improved with the initial method. The earlier IEEE "
        "conference work appeared in 2018. Results were mixed across the lab. "
        "In 2023. Models got better and ICLR was mentioned as background. "
        "In 2025. Results improved with more data and CoRR served as a source. "
        "In 2026. Our experiments tested the new model, with actual F1 values, "
        "latency measures, ablation tables and a separate discussion."
    )
    role=classify_pdf_source_excerpt(body,{"status":"verified","page":8})
    assert role["classification"]=="unclassified_original_text"
    assert role["unclassified_excerpt_proves_factual_claim"] is False


def test_repeated_year_format_with_same_publisher_venue_not_author_evidence():
    body=(
        "In 2023. We examined IEEE benchmarks. "
        "In 2025. We compared CoRR methods. "
        "In 2026. We computed results at ICLR. "
        "In 2017. A separate baseline had similar results."
    )
    assert classify_pdf_source_excerpt(
        body,{"status":"verified"}
    )["classification"]=="unclassified_original_text"

# Counterexample discovered in a different, current 2026 publisher original:
# two-column numbered scholarly references can expose four correctly formed
# author entries and multiple years but only one venue marker in a short
# 900-character excerpt. Preserve the real excerpt in private acceptance, not
# Git. The following is synthetic, including all names and claims.
SPARSE_TWO_COLUMN_BIBLIOGRAPHY_ONE_CUE = (
    "[36] Jacky Taylor, David Sutton, Robot trajectory monitoring, 2025.\n"
    "[23] Jianlan Reed and James Clarke, Robot learning and policies, 2024.\n"
    "[24] Huihan White, Lance Brown, Reliable visual verification, 2026.\n"
    "[37] Yilin Black and Anqi Miller, Efficient autonomous models, arXiv preprint, 2026.\n"
)


def test_four_numbered_references_one_venue_multiple_years_classify_probable_bibliography():
    role = classify_pdf_source_excerpt(
        SPARSE_TWO_COLUMN_BIBLIOGRAPHY_ONE_CUE,
        {'status': 'verified', 'page': 11}
    )
    assert role['visible_numbered_bibliography_entries'] == 4
    assert role['bibliography_publication_format_cues'] == 1
    assert role['classification'] == 'probable_bibliography'
    assert role['publisher_intent_independently_inferred'] is False
    assert role['non_toc_excerpt_proves_factual_claim'] is False


def test_four_author_entries_without_multiple_years_not_rejected_as_bibliography():
    one_year=SPARSE_TWO_COLUMN_BIBLIOGRAPHY_ONE_CUE.replace('2024', '2025').replace('2026','2025')
    role=classify_pdf_source_excerpt(one_year,{'status':'verified','page':11})
    assert role['classification']=='unclassified_original_text'


def test_four_citation_like_entries_without_consecutive_reference_indices_not_rejected():
    scattered=(SPARSE_TWO_COLUMN_BIBLIOGRAPHY_ONE_CUE
               .replace('[23]', '[5]').replace('[24]', '[14]').replace('[37]', '[64]'))
    role=classify_pdf_source_excerpt(scattered,{'status':'verified','page':11})
    assert role['classification']=='unclassified_original_text'


def test_four_author_entries_without_publication_marker_not_rejected():
    one_cue_removed=SPARSE_TWO_COLUMN_BIBLIOGRAPHY_ONE_CUE.replace('arXiv preprint','technical note')
    role=classify_pdf_source_excerpt(one_cue_removed,{'status':'verified','page':11})
    assert role['classification']=='unclassified_original_text'


def test_sparse_bibliography_optin_navigation_preserves_two_body_pages_and_location():
    old=original(hit(SPARSE_TWO_COLUMN_BIBLIOGRAPHY_ONE_CUE,page=11),
                 hit(BODY,page=2),hit('A method figure and experiments on our source.',page=1))
    before=deepcopy(old)
    result=role_annotated_publisher_result(
        old,separate_probable_toc=False,separate_probable_references=True,
        requested_passages=2)
    assert [x['physical_PDF_page_validation']['page'] for x in result['source_excerpt_candidates']]==[2,1]
    assert [x['physical_PDF_page_validation']['page'] for x in result['possible_bibliography_navigation_excerpts_separate_from_source_passages']]==[11]
    assert result['probable_bibliography_navigation_page_occurrences_in_separate_group']==1
    assert result['independently_physically_verified_publisher_PDF_pages']==2
    assert result['pre_role_candidate_count']==3
    assert old==before
