"""Bounded, read-only evidence candidates for risky generated summary claims.

Generated summaries are retrieval hypotheses, NOT publisher facts. This module
locates source text for quantitative claims and possible prediction-to-result
drift, with verifiable original character offsets and hashes. It does not
infer scientific correctness or approve/rewrite native summary records.
"""
from __future__ import annotations

import hashlib
from decimal import Decimal
from itertools import islice
import re
from typing import Any

# Preserve signs and leading decimal separators. Never parse the tail of
# a signed, comma-decimal, or larger number as an independent percent.
_NUMERIC = r"[+\-−]?(?:[0-9]{1,3}(?:[.,][0-9]{1,3})?|[.,][0-9]{1,3})"
# Preserve unsigned upper endpoints of explicit numeric ranges such as 95-100%.
# A standalone minus still belongs to the number.
_NUM_START = r"(?:(?<![\w.,+\-−])|(?<=[0-9]-)(?=[0-9]))"
_NUMBER = re.compile(_NUM_START + r"(?P<number>" + _NUMERIC + r")\s*%", re.I)
_SPELLED_PERCENT = re.compile(
    _NUM_START + r"(?P<number>" + _NUMERIC + r")\s+(?:percent|per\s+cent)\b", re.I)
_POINT_PERCENT = re.compile(
    _NUM_START + r"(?P<number>" + _NUMERIC + r")\s+(?:pp|percentage\s+points?)\b", re.I)
# PDF extraction occasionally inserts a leading dot before a visible integer
# percent. Treat this as a possible *different magnitude* locator, not an
# equivalent number or automatic correction. Spaces within the malformed
# decimal are allowed only here, never in the exact numeric parser.
_LEADING_DECIMAL_CUE = re.compile(
    _NUM_START + r"(?P<separator>[.,])[ \t]*(?P<digits>[0-9]{1,3})[ \t]*%", re.I)


def _canonical_percent(number: str) -> str:
    number = number.replace(",", ".").replace("−", "-")
    if number.startswith("+"):
        number = number[1:]
    if number.startswith("."):
        number = "0" + number
    elif number.startswith("-."):
        number = "-0" + number[1:]
    return number
_GPU = re.compile(r"\bgpus?\b", re.I)
_EFFECT = re.compile(r"\b(?:boosts?|improves?|increases?|accelerates?|enhances?|outperforms?)\b", re.I)
_MODAL = re.compile(r"\b(?:would|could|might|may|potential(?:ly)?|expected|predict(?:s|ed)?|"
                    r"propos(?:e|es|ed)|future|hypothes(?:is|ized))\b", re.I)
# Direct numeric bounds need occurrence-level review: a bound on one
# percentage in a sentence does not necessarily qualify its other percentages.
_NUMERIC_BOUND = r"(?:up\s+to|at\s+most|at\s+least|no\s+more\s+than|no\s+less\s+than|as\s+much\s+as|as\s+little\s+as)"
_BOUND_PHRASE = re.compile(_NUMERIC_BOUND, re.I)
_QUALIFIERS = re.compile(
    r"\b(?:often|sometimes|estimated|estimate|" + _NUMERIC_BOUND + r"|conditional|"
    r"model[- ]scored|based on|compared (?:to|with)|may|might|could|would|"
    r"predict(?:s|ed)?|potential(?:ly)?|upper[- ]bound)\b", re.I,
)
_WORDS = re.compile(r"[a-z]{3,}", re.I)
_STOP = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "they", "their",
    "are", "was", "were", "into", "have", "has", "its", "but", "while",
    "across", "than", "can", "may", "would", "could", "often", "might",
    "under", "over", "use", "uses", "using", "shows", "show", "which",
    "some", "more", "about", "these", "those", "being", "been",
})


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sentences(summary: str):
    """Split only punctuation followed by whitespace and a capital letter.

    Decimal metrics such as 25.3% are kept intact. All retained offsets refer
    to the unmodified input string, not a normalized surrogate.
    """
    start = 0
    for marker in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", summary):
        end = marker.start()
        if summary[start:end].strip():
            yield start, end, summary[start:end]
        start = marker.end()
    if summary[start:].strip():
        yield start, len(summary), summary[start:]


def _tokens(text: str) -> set[str]:
    return set(w.casefold() for w in _WORDS.findall(text) if w.casefold() not in _STOP)


def _page_label(source: str, at: int) -> str | None:
    left = source.rfind("[[SOURCE UNIT:", 0, at + 1)
    if left == -1:
        return None
    close = source.find("]]", left, min(len(source), left + 400))
    return source[left + len("[[SOURCE UNIT:"):close].strip() if close != -1 else None


def _evidence(source: str, sentence: str, locations: list[int], *,
              context_chars: int, maximum: int, region_start: int, region_end: int,
              summary_number_start: int | None = None) -> list[dict[str, Any]]:
    ranking = []
    claim_words = _tokens(sentence)
    for position in locations[:5000]:
        left = max(region_start, position - context_chars // 2)
        right = min(region_end, position + context_chars // 2)
        excerpt = source[left:right]
        shared = len(claim_words & _tokens(excerpt))
        # A matching conditional source is especially useful when assessing
        # an unqualified performance claim, but is NOT proof of a mismatch.
        conditional = bool(_MODAL.search(excerpt))
        ranking.append((-(shared * 3 + int(conditional)), position, left, right, excerpt))
    ranking.sort(key=lambda x: (x[0], x[2], x[3]))
    kept = []
    used = set()
    for _score, position, left, right, excerpt in ranking:
        if (left, right) in used:
            continue
        used.add((left, right))
        # A wide evidence view may contain other claims. Keep qualifier cues
        # close to the *matched* anchor; leave the full view available separately.
        qualifier_matches = [match for match in _QUALIFIERS.finditer(excerpt)
                             if abs(left + match.start() - position) <= 240]
        # This is a lexical *review cue* only. Its position and hash make it
        # possible to inspect the relevant original words independently.
        qualifiers = []
        for match in qualifier_matches:
            phrase = match.group(0)
            phrase_pattern = r"\s+".join(re.escape(word) for word in phrase.split())
            in_sentence = bool(re.search(
                r"(?<!\w)" + phrase_pattern + r"(?!\w)", sentence, re.I,
            ))
            binding = "nearby_context"
            at_number = None
            if summary_number_start is not None and _BOUND_PHRASE.fullmatch(phrase):
                # Only a lexical bound immediately before this source number
                # is a direct-prefix cue. Do not borrow the bound of another
                # number from the wide source excerpt.
                if (left + match.end() >= position
                        or not source[left + match.end():position].isspace()):
                    continue
                binding = "direct_numeric_prefix"
                at_number = bool(re.search(
                    r"(?<!\w)" + phrase_pattern + r"\s+$",
                    sentence[:summary_number_start], re.I,
                ))
            qualifiers.append({
                "source_start_char": left + match.start(),
                "source_end_char": left + match.end(),
                "original_phrase": phrase,
                "original_phrase_sha256": _sha(phrase),
                "phrase_occurs_in_summary_sentence": in_sentence,
                "phrase_occurs_at_matched_summary_number": at_number,
                "qualification_binding": binding,
                "distance_from_matched_evidence_anchor_chars": abs(
                    left + match.start() - position
                ),
                "semantic_relevance_to_claim": "NOT_ASSESSED",
            })
        qualifiers.sort(key=lambda x: (
            x["distance_from_matched_evidence_anchor_chars"],
            x["source_start_char"],
        ))
        kept.append({
            "start_char": left, "end_char": right,
            "source_excerpt": excerpt, "excerpt_sha256": _sha(excerpt),
            "source_unit_label": _page_label(source, position),
            "matched_anchor_char": position,
            "source_qualifiers_observed": sorted({
                match.group(0).casefold() for match in qualifier_matches
            }),
            "possible_missing_qualification_review_cues": [
                item for item in qualifiers
                if (item["phrase_occurs_at_matched_summary_number"] is False
                    or (item["phrase_occurs_at_matched_summary_number"] is None
                        and not item["phrase_occurs_in_summary_sentence"]))
            ][:12],
            "qualification_cues_do_not_prove_a_claim_incorrect": True,
            "qualifier_cue_distance_limit_chars": 240,
            "text_is_original_extracted_bytes": True,
            "semantic_support_verdict": "NOT_ASSESSED",
        })
        if len(kept) >= maximum:
            break
    return kept


def _numeric_source_row_candidates(
    *, source: str, evidence: list[dict[str, Any]],
    focus_subject_label: str, region_start: int, region_end: int,
) -> list[dict[str, Any]]:
    """Exact source-row character locations, no inferred scientific attribution.

    A published PDF's extracted text may weave parallel table columns or
    separate a label from its numerical cell. A missing adjacent label is
    therefore a question for review, NEVER a factual error verdict.
    """
    matcher = re.compile(
        r"(?<![\w])" + re.escape(focus_subject_label) + r"(?![\w])",
        re.I,
    )
    rows = []
    for hit in evidence[:6]:
        at = hit["matched_anchor_char"]
        if not region_start <= at < region_end:
            raise ValueError("number-source anchor outside attested original interval")
        before = max(region_start, source.rfind("\n", region_start, at) + 1)
        after = source.find("\n", at, region_end)
        after = region_end if after == -1 else after
        start = max(before, at - 160)
        end = min(after, at + 160)
        if not start <= at < end or end - start > 320:
            raise ValueError("invalid bounded source-table row excerpt")
        snippet = source[start:end]
        local_prefix = source[max(before, at - 120):at]
        focus_near = bool(matcher.search(local_prefix))
        rows.append({
            "source_row_excerpt":snippet,
            "source_row_excerpt_sha256":_sha(snippet),
            "source_row_start_char":start,
            "source_row_end_char":end,
            "matched_number_start_char":at,
            "source_unit_label":_page_label(source, at),
            "focus_subject_label":focus_subject_label,
            "focus_subject_observed_before_number_on_same_extracted_line":focus_near,
            "review_cue":(
                "focus_subject_not_seen_close_before_numeric_cell_review_source_table"
                if not focus_near
                else "focus_subject_text_near_numeric_cell_still_verify_metric_and_units"
            ),
            "meaning_of_extracted_line_layout_unverified":True,
            "source_numeric_cell_row_attribution_truth_verdict":"NOT_ASSESSED",
            "source_excerpt_is_exact_current_derived_original_text":True,
        })
    return rows


def scan_summary_claims(
    *, summary: str, source: str, maximum_claims: int = 24,
    context_chars: int = 2000, maximum_evidence: int = 3,
    source_start_char: int = 0, source_end_char: int | None = None,
    focus_subject_label: str | None = None,
) -> dict[str, Any]:
    """Screen numerical claims and unqualified GPU performance statements.

    A review candidate is NOT an error verdict. In particular, the source
    passage may describe a different experiment, and facts printed solely
    inside figures may not be present in the extracted text layer.
    """
    if (not isinstance(summary, str) or not summary.strip() or len(summary) > 200_000
            or not isinstance(source, str) or not source.strip()
            or len(source.encode("utf-8")) > 64 * 1024 * 1024):
        raise ValueError("invalid or unbounded summary/source evidence")
    if (type(maximum_claims) is not int or not 1 <= maximum_claims <= 40
            or type(context_chars) is not int or not 160 <= context_chars <= 2000
            or type(maximum_evidence) is not int or not 1 <= maximum_evidence <= 6):
        raise ValueError("invalid bounded claim/evidence request")
    if focus_subject_label is not None and (
            not isinstance(focus_subject_label,str)
            or not 2 <= len(focus_subject_label) <= 100
            or focus_subject_label != focus_subject_label.strip()
            or any(ord(char) < 32 for char in focus_subject_label)):
        raise ValueError("invalid bounded explicit summary subject label")
    if source_end_char is None:
        source_end_char = len(source)
    if (type(source_start_char) is not int or type(source_end_char) is not int
            or not 0 <= source_start_char < source_end_char <= len(source)):
        raise ValueError("invalid verified original source interval")
    # Search only the exact source interval that generated this node, never
    # coincidentally matching a number in a different chapter or child.
    scoped_source = source[source_start_char:source_end_char]
    claims: list[dict[str, Any]] = []
    seen = set()
    for start, end, sentence in _sentences(summary):
        for percent in _NUMBER.finditer(sentence):
            raw_number = percent.group("number")
            value = _canonical_percent(raw_number)
            expected = Decimal(value)
            # Work with complete bounded tokens, not a substring search.
            # The real preceding character remains visible to lookbehind
            # even if a node interval begins in the middle of a number.
            def matches(pattern):
                for match in islice(pattern.finditer(
                        source, source_start_char, source_end_char), 5000):
                    # endpos must not turn a clipped unit word into a
                    # complete one. Numeric-percent tokens end in '%'.
                    if (match.end() == source_end_char and source_end_char < len(source)
                            and pattern in (_SPELLED_PERCENT, _POINT_PERCENT)
                            and re.match(r"[\w]", source[source_end_char])):
                        continue
                    yield match

            # Exact matching must not miss a later target merely because
            # thousands of *other* percentages precede it in a long book.
            literal_pattern = re.compile(_NUM_START + re.escape(raw_number) + r"\s*%", re.I)
            positions = [m.start() for m in matches(literal_pattern)]
            match_kind = "exact_percent_text" if positions else "no_text_match"
            if not positions:
                positions = [m.start() for m in matches(_NUMBER)
                             if Decimal(_canonical_percent(m.group("number"))) == expected]
                if positions:
                    match_kind = "numerically_equivalent_percent_text"
            if not positions:
                positions = [m.start() for m in matches(_SPELLED_PERCENT)
                             if Decimal(_canonical_percent(m.group("number"))) == expected]
                if positions:
                    match_kind = "spelled_percent_unit"
            if not positions:
                positions = [m.start() for m in matches(_POINT_PERCENT)
                             if Decimal(_canonical_percent(m.group("number"))) == expected]
                if positions:
                    match_kind = "percentage_point_unit"
            if not positions and expected == expected.to_integral_value() and expected > 0:
                # A leading decimal is not the same percentage. For example,
                # a source text layer ".99%" may be a genuine 0.99% or a
                # glyph extraction error on a printed 99%. Prefer the actual
                # relevant page to unrelated bare "99" reference numbers.
                positions = [m.start() for m in matches(_LEADING_DECIMAL_CUE)
                             if Decimal(m.group("digits")) == expected]
                if positions:
                    match_kind = "leading_decimal_magnitude_review"
            if not positions:
                # Bare table cells are locators only. Include a signed exact
                # numeric form, but reject partial tokens, percent signs
                # separated by whitespace, and truncated word/number tails.
                bare = re.compile(
                    _NUM_START + re.escape(value) + r"(?![\w.,+\-−]|\s*%)", re.I)
                positions = [m.start() for m in islice(
                    bare.finditer(source, source_start_char, source_end_char), 5000)
                    if m.end() < source_end_char or source_end_char == len(source)
                    or not re.match(r"[\w.,+\-−%]", source[source_end_char])]
                if positions:
                    match_kind = "bare_number_no_unit"
            source_percent_literal_present = match_kind in (
                "exact_percent_text", "numerically_equivalent_percent_text",
            )
            key = (start + percent.start(), "numeric", value)
            if key in seen:
                continue
            seen.add(key)
            evidence = _evidence(
                source, sentence, positions, context_chars=context_chars,
                maximum=maximum_evidence, region_start=source_start_char,
                region_end=source_end_char,
                summary_number_start=percent.start(),
            )
            source_row_review = (
                _numeric_source_row_candidates(
                    source=source, evidence=evidence,
                    focus_subject_label=focus_subject_label,
                    region_start=source_start_char, region_end=source_end_char,
                )
                if focus_subject_label is not None and match_kind == "bare_number_no_unit"
                and re.search(r"(?<![\w])"+re.escape(focus_subject_label)+r"(?![\w])",
                              sentence, re.I)
                else []
            )
            claims.append({
                "review_kind": "quantified_summary_claim",
                "claim_start_char": start, "claim_end_char": end,
                "claim_text": sentence.strip(),
                "claim_sha256": _sha(sentence),
                "matched_value": value + "%",
                "summary_number_start_char": start + percent.start(),
                "summary_number_end_char": start + percent.end(),
                "evidence_status": {
                    "exact_percent_text": "exact_numeric_text_occurs_in_extracted_source",
                    "numerically_equivalent_percent_text":
                        "different_numeric_format_same_percent_value_verify_context",
                    "spelled_percent_unit":
                        "different_numeric_format_same_percent_value_verify_context",
                    "percentage_point_unit":
                        "percentage_point_unit_not_percent_rate_review",
                    "leading_decimal_magnitude_review":
                        "different_decimal_magnitude_check_original_render",
                    "bare_number_no_unit":
                        "number_without_percent_symbol_check_original_table_or_figure_unit",
                    "no_text_match": "not_found_in_extracted_text_check_original_figures",
                }[match_kind],
                "source_numeric_text_match_kind": match_kind,
                "exact_text_occurrence_of_summary_percent": match_kind == "exact_percent_text",
                "source_percent_symbol_present_at_matched_value": source_percent_literal_present,
                "source_percent_word_unit_present_at_matched_value":
                    match_kind == "spelled_percent_unit",
                "source_percentage_point_unit_present_at_matched_value":
                    match_kind == "percentage_point_unit",
                "possible_leading_decimal_magnitude_mismatch_needs_render":
                    match_kind == "leading_decimal_magnitude_review",
                "matching_bare_number_is_not_percentage_unit_proof":
                    match_kind == "bare_number_no_unit",
                "source_evidence": evidence,
                **({"explicit_focus_subject_label": focus_subject_label,
                    "original_extracted_table_row_attribution_candidates": source_row_review,
                    "table_row_candidates_are_not_automatic_false_claim_verdicts": True,
                    "focus_subject_label_supplied_by_reviewer_not_inferred_from_pdf": True}
                   if focus_subject_label is not None else {}),
                "review_prompt": ("Check task/metric labels, sample, comparison,"
                                  " reporting attribution and conditions. If"
                                  " the source contains only a bare numeric"
                                  " table cell, independently verify its"
                                  " column unit from the original PDF."
                                  " A different decimal magnitude is a review cue:"
                                  " inspect the rendered original, not just its text layer."
                                  " Matching a number never establishes support."),
                "automatic_truth_verdict": "NONE",
            })
        if _GPU.search(sentence) and _EFFECT.search(sentence) and not _MODAL.search(sentence):
            locations = [source_start_char + match.start() for match in islice(_GPU.finditer(scoped_source), 5000)]
            # Only potential source conditional evidence warrants this narrow
            # flag; observed GPU usage elsewhere is not a benchmark by itself.
            candidates = _evidence(
                source, sentence, locations, context_chars=context_chars,
                maximum=max(12, maximum_evidence),
                region_start=source_start_char, region_end=source_end_char,
            )
            conditional = [e for e in candidates if
                           _MODAL.search(e["source_excerpt"])
                           and _EFFECT.search(e["source_excerpt"])]
            if conditional:
                claims.append({
                    "review_kind": "possible_forecast_reported_as_result",
                    "claim_start_char": start, "claim_end_char": end,
                    "claim_text": sentence.strip(), "claim_sha256": _sha(sentence),
                    "evidence_status": "conditional_language_in_candidate_source_passage",
                    "source_evidence": conditional[:maximum_evidence],
                    "review_prompt": ("Verify whether the original actually benchmarks"
                                      " this performance claim or only predicts a benefit."
                                      " No error is established by lexical matching alone."),
                    "automatic_truth_verdict": "NONE",
                })
        if len(claims) >= maximum_claims:
            break
    return {
        "schema": "kmd.read_only_summary_claim_evidence_candidates.v1",
        "summary_sha256": _sha(summary), "extracted_source_sha256": _sha(source),
        "summary_characters": len(summary), "source_characters": len(source),
        "reviewed_source_start_char": source_start_char,
        "reviewed_source_end_char": source_end_char,
        "claims": claims[:maximum_claims],
        "review_candidates": len(claims[:maximum_claims]),
        "source_evidence_is_an_exact_text_locator_not_semantic_support": True,
        "generated_summary_is_not_an_original_source": True,
        "automatic_factual_accuracy_or_fidelity_verdict": "NOT_PROVIDED",
        "figure_and_table_visual_verification": "NOT_PERFORMED",
        **({"explicit_source_table_focus_subject":focus_subject_label,
            "source_table_attribution_candidates_only_not_factual_truth":True}
           if focus_subject_label is not None else {}),
        "does_not_change_native_summary_or_corpus": True,
    }
