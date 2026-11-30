"""Conservative PDF excerpt navigation-role diagnostics.

Original, derivative and physical page identities are established by the
separate original-PDF reader. This helper detects *likely* table-of-contents
layout within its returned source excerpt. A location proof and the absence
of an obvious TOC layout do NOT entail a user-visible factual claim.

No network, model, database read or document modification.
"""
from __future__ import annotations

import re

# Most publisher chapter-contents lists have multiple lines consisting of
# a heading, repeated dot leaders, and a page reference. The conservative
# threshold intentionally misses unusual TOCs rather than mislabeling prose.
_DOTTED_PAGE = re.compile(
    r"(?im)^[ \t]*[^\r\n]{0,240}?(?:\.{5,}|(?:[ \t]*\.[ \t]*){5,})"
    r"[ \t]*(?:[0-9]{1,5}|[ivxlcdm]{1,12})[ \t]*$"
)
_CONTENTS_HEADING = re.compile(r"(?im)^\s*(?:table of )?contents\s*$")
# A numbered reference entry requires an author-looking token after the
# bracket. Body citations such as "WER [29], ..." and "[44]. Here ..."
# do not qualify. Two-column PDF text can place an entry after long spaces.
_BIB_ENTRY = re.compile(
    r"(?m)(?:^|[ \t]{3,})\[[1-9][0-9]{0,2}\][ \t]+"
    r"(?:[A-Z][a-zA-Z-]+[ \t]+)?[A-Z](?:\.[ \t]*|[a-z]{2,})"
)
_BIB_CUE = re.compile(
    r"(?i)(?:\barxiv\b|\bCoRR\b|\bICLR\b|\bieee\b|\bacm\b|\bproc\.|"
    r"\bproceedings\b|\bconference\b|\bjournal\b|\bdoi:|\bvol\.|\bpp\.)"
)
# Author-year citation lists in scholarly PDF columns often have no
# [numbered] entries and no visible References heading in a cropped
# excerpt. Repeated '2025. Title...' structures plus venue cues are
# a second conservative signal, never a claim about factual correctness.
_AUTHOR_YEAR_REFERENCE_LEAD = re.compile(
    # A surname-like token immediately before the four-digit year is
    # essential: "In 2025. Results..." is NOT an author-year reference.
    # A lowercase continuation supports a printed two-column hyphen
    # wrap such as "Sab-\n harwal. 2023." in actual publisher PDF text.
    r"(?<!\w)([A-Za-z][A-Za-z-]{2,})\.[ \t]+"
    r"((?:19|20)[0-9]{2})[a-z]?\.[ \t]+(?=[A-Z])"
)
_REFERENCE_HEADING = re.compile(
    r"(?im)^\s*(?:[0-9]+\.[ \t]*)?(?:references|bibliography|works cited)\s*$"
)
_MAX_EXCERPT = 2100
_ROLE = "probable_table_of_contents"
_REFERENCE_ROLE = "probable_bibliography"


def classify_pdf_source_excerpt(excerpt: str, page_proof: dict) -> dict:
    """Mark probable TOC or reference layout without source-truth upgrade.

    The physical-PDF-page validator result must remain attached unchanged.
    A role inferred from PDF-extracted text is not separately attested
    publisher intent or a claim-entailment/accuracy judgment.
    """
    if (not isinstance(excerpt, str) or not excerpt or len(excerpt) > _MAX_EXCERPT
            or not isinstance(page_proof, dict)
            or page_proof.get("status") not in ("verified", "unverified")):
        raise ValueError("original excerpt role requires bounded verified-reader input")
    leader_count = len(_DOTTED_PAGE.findall(excerpt))
    has_heading = bool(_CONTENTS_HEADING.search(excerpt))
    probable = leader_count >= 3 or (has_heading and leader_count >= 2)
    reference_indices = []
    for match in _BIB_ENTRY.finditer(excerpt):
        # Count only author-shaped *entries* already recognized by _BIB_ENTRY,
        # never arbitrary in-text bracketed citations.
        index = re.search(r"\[([1-9][0-9]{0,2})\]", match.group())
        if index is not None:
            reference_indices.append(int(index.group(1)))
    reference_entries = len(reference_indices)
    reference_cues = len(_BIB_CUE.findall(excerpt))
    years = set(re.findall(r"(?<![0-9])(?:19|20)[0-9]{2}(?![0-9])", excerpt))
    ordered_entries = sorted(set(reference_indices))
    consecutive_reference_index_pairs = sum(
        end == start + 1
        for start, end in zip(ordered_entries, ordered_entries[1:])
    )
    author_year_leads = _AUTHOR_YEAR_REFERENCE_LEAD.findall(excerpt)
    author_years = [year for _,year in author_year_leads]
    distinct_cased_surnames = {
        surname.casefold() for surname,_ in author_year_leads
        if surname[0].isupper()
    }
    reference_heading = bool(_REFERENCE_HEADING.search(excerpt))
    # Require at least three new numbered author entries in the excerpt
    # plus publication-format cues; this intentionally leaves mixed pages
    # and ambiguous bibliographies unlabeled rather than suppressing prose.
    # Real two-column publisher reference pages can interleave bibliography
    # indices and show only one publication cue within a short 900-char
    # excerpt. Four author-shaped entries, two different publication years,
    # one venue marker and at least one consecutive entry-number pair
    # together are a conservative *navigation hint* for that case.
    # Weak clues alone must not hide a research paragraph.
    sparse_numbered_bibliography = (
        reference_entries >= 4 and reference_cues >= 1
        and len(years) >= 2 and consecutive_reference_index_pairs >= 1
    )
    probable_reference = (
        (reference_cues >= 2 and
         (reference_entries >= 3 or (reference_heading and reference_entries >= 2)))
        or (reference_cues >= 3 and len(author_years) >= 4
            and len(set(author_years)) >= 2
            and len(distinct_cased_surnames) >= 3)
        or sparse_numbered_bibliography
    )
    classification = (
        _ROLE if probable else
        _REFERENCE_ROLE if probable_reference else "unclassified_original_text"
    )
    return {
        "classification": classification,
        "visible_numbered_bibliography_entries": reference_entries,
        "distinct_publication_years_in_excerpt": len(years),
        "consecutive_numbered_reference_index_pairs": consecutive_reference_index_pairs,
        "sparse_publication_cue_four_numbered_entries_heuristic": sparse_numbered_bibliography,
        "visible_author_year_reference_leads": len(author_years),
        "author_year_distinct_years": len(set(author_years)),
        "distinct_proper_name_reference_leads": len(distinct_cased_surnames),
        "bibliography_publication_format_cues": reference_cues,
        "references_heading_in_excerpt": reference_heading,
        "visible_dotted_leader_page_reference_lines": leader_count,
        "contents_heading_in_excerpt": has_heading,
        "pdf_physical_page_location_verified": page_proof["status"] == "verified",
        "classification_from_current_sha_attested_extracted_excerpt_only": True,
        "publisher_intent_independently_inferred": False,
        "non_toc_excerpt_proves_factual_claim": False,
        "unclassified_excerpt_proves_factual_claim": False,
        "classification_is_conservative_navigation_hint_not_semantic_answer": True,
    }


def role_annotated_publisher_result(
    original: dict, *, separate_probable_toc: bool, requested_passages: int,
    separate_probable_references: bool = False
) -> dict:
    """Keep all verified source locations; optionally separate TOC-like hits.

    The original reader has already reverified publisher/derivative SHA, the
    unique native source identity and each candidate's physical-page status.
    Re-sorting is not requested: the source's ranking is preserved within
    each group. No candidate is replaced with another work.
    """
    if (not isinstance(original, dict)
            or original.get("complete_approved_original_and_derivative_SHA_native_identity_rechecked_after_query") is not True
            or type(separate_probable_toc) is not bool
            or type(separate_probable_references) is not bool
            or type(requested_passages) is not int
            or not 1 <= requested_passages <= 3):
        raise ValueError("unverified publisher result or invalid TOC separation")
    raw = original.get("source_excerpt_candidates")
    if not isinstance(raw, list) or len(raw) > 5:
        raise ValueError("unbounded or missing original passage list")
    expected_count = original.get("returned_extracted_source_passage_candidates")
    expected_verified = original.get("independently_physically_verified_publisher_PDF_pages")
    if (type(expected_count) is not int or expected_count != len(raw)
            or type(expected_verified) is not int
            or not 0 <= expected_verified <= len(raw)):
        raise ValueError("original reader result counts inconsistent")
    annotated = []
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("untrusted original passage")
        proof = row.get("physical_PDF_page_validation")
        role = classify_pdf_source_excerpt(row.get("original_derived_excerpt"), proof)
        if row.get("independent_physical_PDF_page_verified") is not (proof["status"] == "verified"):
            raise ValueError("source physical-page proof flag inconsistent")
        annotated.append({**row, "pdf_source_excerpt_role": role})
    if sum(row["physical_PDF_page_validation"]["status"] == "verified"
           for row in annotated) != expected_verified:
        raise ValueError("original reader physically verified page tally changed")
    navigational = []
    bibliographic = []
    remaining = []
    for row in annotated:
        classification = row["pdf_source_excerpt_role"]["classification"]
        if separate_probable_toc and classification == _ROLE:
            navigational.append(row)
        elif separate_probable_references and classification == _REFERENCE_ROLE:
            bibliographic.append(row)
        else:
            remaining.append(row)
    retained = remaining[:requested_passages]
    physical_count = sum(
        row["physical_PDF_page_validation"]["status"] == "verified" for row in retained
    )
    navigation_physical_count = sum(
        row["physical_PDF_page_validation"]["status"] == "verified"
        for row in navigational
    )
    reference_physical_count = sum(
        row["physical_PDF_page_validation"]["status"] == "verified"
        for row in bibliographic
    )
    return {
        **original,
        "source_excerpt_candidates": retained,
        "independently_physically_verified_publisher_PDF_pages": physical_count,
        "returned_extracted_source_passage_candidates": len(retained),
        "possible_toc_navigation_excerpts_separate_from_source_passages": navigational,
        "possible_bibliography_navigation_excerpts_separate_from_source_passages": bibliographic,
        "separate_probable_references_requested": separate_probable_references,
        "probable_bibliography_navigation_page_occurrences_in_separate_group":
            reference_physical_count,
        "pre_role_candidate_count": len(raw),
        "probable_toc_navigation_page_occurrences_in_separate_group": navigation_physical_count,
        "possible_toc_annotation_uses_current_source_excerpts_not_model": True,
        "no_original_excerpts_rewritten_or_cited_as_proven_facts": True,
        "original_PDF_physical_page_proofs_unchanged_by_role_annotation": True,
    }
