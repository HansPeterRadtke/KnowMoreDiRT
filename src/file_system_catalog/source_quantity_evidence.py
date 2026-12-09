"""Source-span-located quantitative-unit candidates from generated KMD roots.

This is a lexical evidence locator for e.g. 9.05 ms/hop or 2.33×.
It NEVER proves a model result, runtime speed, training effect or factual
claim; equivalent duration spellings are evidence locators only,
and converted units and physical PDF figures remain unverified. Only SHA-revision-verified extracted original body spans are
consumed by the one-shot caller. No network, model or database operations.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

SCHEMA="kmd.readonly_explicit_generated_quantity_source_candidates.v1"
MAX_QUANTITIES = 40
MAX_ORIGINAL_CHARACTERS = 20_000_000
MAX_SUMMARY_CHARACTERS = 200_000
MAX_MATCHES_PER_TERM = 3000
MAX_SOURCE_LOCATION_CANDIDATES = 3

_NUM = r"\d{1,5}(?:[.,]\d{1,4})?"
# Rate is deliberately kept as part of the quantitative claim; identical
# numeral and unit in a different rate/benchmark is not the same literal.
_TIME = re.compile(
    r"(?<![\w.])(?P<value>" + _NUM + r")\s*"
    r"(?P<unit>GPU[- ]?hours?|GPU[- ]?hrs?|milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|hours?|hrs?|h)"
    r"(?P<rate>/hop|/call|/token|/second|\s+per\s+hop|\s+per\s+token)?"
    r"(?![\w/])",
    re.I,
)
_RATIO = re.compile(
    r"(?<![\w.])(?P<value>" + _NUM + r")\s*(?P<unit>×|x)(?!\w)",
    re.I,
)
_GPU_HOUR_TOTAL = re.compile(
    r"(?<![\w.,])(?P<value>" + _NUM + r")\s*"
    r"(?P<unit>GPU[- ]?hours?|GPU[- ]?hrs?)(?!\w)", re.I
)
_UNIT_MARKER = re.compile(
    r"\[\[SOURCE UNIT:[ \t]*(?P<label>[^\]\r\n]{1,240})\]\](?:\r?\n|[ \t])"
)


def _sha(blob: str) -> str:
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


def _units(source: str) -> list[tuple[int,int,str]]:
    markers=list(_UNIT_MARKER.finditer(source))
    if not markers or markers[0].start()>32768:
        raise ValueError("original extracted text has no bounded source units")
    found=[]
    labels=set()
    for index,match in enumerate(markers):
        label=match.group("label").strip()
        start=match.end()
        stop=(markers[index+1].start() if index+1<len(markers) else len(source))
        if not label or not start<stop or label in labels:
            raise ValueError("original source-unit markers duplicated or malformed")
        labels.add(label)
        found.append((start,stop,label))
    return found



# A narrow context exclusion for the US regulator acronym, not a blanket
# rejection of upper-case scientific duration units. Never classify a
# filing count such as "1,300 SEC 10-K filings" as elapsed seconds.
_SEC_FILING_CONTEXT=re.compile(
    r"\s+(?:Form\s+)?(?:10[-\u2010\u2011\u2013]?[KQ]\b|8[-\u2010\u2011\u2013]?K\b|"
    r"filings?\b|registrants?\b|disclosures?\b)",re.I,
)
_DURATION_SPELLINGS={
    spelling:family
    for family,spellings in (
        ("milliseconds",("ms","millisecond","milliseconds")),
        ("seconds",("s","sec","secs","second","seconds")),
        ("minutes",("min","mins","minute","minutes")),
        ("hours",("h","hr","hrs","hour","hours")),
    )
    for spelling in spellings
}


def _regulatory_sec(match,text):
    return (match.group("unit")=="SEC" and not match.groupdict().get("rate")
            and _SEC_FILING_CONTEXT.match(text,match.end()) is not None)


def _same_unit(kind,left,right):
    if left==right:
        return True
    return (kind=="duration" and left in _DURATION_SPELLINGS
            and right in _DURATION_SPELLINGS
            and _DURATION_SPELLINGS[left]==_DURATION_SPELLINGS[right])


def _claim_iter(summary: str):
    candidates=[]
    for kind,pattern in (("duration",_TIME),("ratio",_RATIO)):
        for match in pattern.finditer(summary):
            if kind=="duration" and _regulatory_sec(match,summary):
                continue
            candidates.append((match.start(),match.end(),kind,match))
    candidates.sort(key=lambda x:(x[0],x[1]))
    previous_end=-1
    for start,end,kind,match in candidates:
        if start<previous_end:
            continue
        previous_end=end
        yield kind,match


def scan_generated_explicit_quantities(
    *, summary: str, derived_original: str, max_quantities: int = MAX_QUANTITIES,
) -> dict:
    """Review explicit generated latency and multiplier units in original text.

    The caller must have independently checked the exact full derivative
    SHA and current generated native root before and after use. Returned
    'exact source' locators are extracted machine text, not verified physical
    PDF quotations or scientific causal conclusions.
    """
    if (not isinstance(summary,str) or not 1<=len(summary)<=MAX_SUMMARY_CHARACTERS
            or not isinstance(derived_original,str)
            or not 1<=len(derived_original)<=MAX_ORIGINAL_CHARACTERS
            or type(max_quantities) is not int
            or not 1<=max_quantities<=MAX_QUANTITIES):
        raise ValueError("unbounded or malformed source quantity check")
    units=_units(derived_original)
    claims=[]
    for kind,match in _claim_iter(summary):
        if len(claims)>=max_quantities:
            raise ValueError("too many generated numeric unit claims; narrow original")
        value=match.group("value")
        raw_unit=match.group("unit")
        rate=match.groupdict().get("rate") or ""
        # For the same numerical literal, a rate suffix is material. Do not
        # call an arbitrary source "9.05 ms" a verified "9.05 ms/hop".
        norm_value=value.replace(",",".")
        unit=raw_unit.casefold()
        exact=[]
        equivalent_spelling=[]
        unit_without_rate=[]
        bare_numbers=[]
        for begin,end,label in units:
            source_part=derived_original[begin:end]
            if len(source_part)>MAX_ORIGINAL_CHARACTERS:
                raise ValueError("unbounded one original source unit")
            pats=(_TIME,) if kind=="duration" else (_RATIO,)
            checked=0
            for pattern in pats:
                for m in pattern.finditer(source_part):
                    checked+=1
                    if checked>MAX_MATCHES_PER_TERM:
                        raise ValueError("too many source numeric-unit candidates")
                    if kind=="duration" and _regulatory_sec(m,source_part):
                        continue
                    source_unit=m.group("unit").casefold()
                    if (m.group("value").replace(",",".")!=norm_value
                            or not _same_unit(kind,source_unit,unit)):
                        continue
                    source_rate=(m.groupdict().get("rate") or "").replace(" ","").casefold()
                    target_rate=rate.replace(" ","").casefold()
                    # Rate equality is textual, not a seconds/millisecond
                    # conversion or cross-document provenance claim.
                    destination=(unit_without_rate if source_rate!=target_rate
                                 else exact if source_unit==unit
                                 else equivalent_spelling)
                    destination.append({
                        "extracted_original_source_unit_not_independent_PDF_page":label,
                        "derived_original_start":begin+m.start(),
                        "derived_original_end":begin+m.end(),
                        "exact_source_quantity_sha256":_sha(m.group(0)),
                    })
            if len(exact)>=MAX_SOURCE_LOCATION_CANDIDATES:
                break
        if exact:
            kind_status="exact_numeric_value_unit_and_rate_in_extracted_original"
            loc=exact[:MAX_SOURCE_LOCATION_CANDIDATES]
        elif equivalent_spelling:
            kind_status="same_numeric_value_equivalent_unit_spelling_and_rate_in_extracted_original"
            loc=equivalent_spelling[:MAX_SOURCE_LOCATION_CANDIDATES]
        elif unit_without_rate:
            kind_status="same_numeric_value_and_unit_but_rate_context_differs"
            loc=unit_without_rate[:MAX_SOURCE_LOCATION_CANDIDATES]
        else:
            bare=re.compile(r"(?<![\w.,])"+re.escape(value)+r"(?![\w.,])")
            for begin,end,label in units:
                for m in bare.finditer(derived_original[begin:end]):
                    bare_numbers.append({
                        "extracted_original_source_unit_not_independent_PDF_page":label,
                        "derived_original_start":begin+m.start(),
                        "derived_original_end":begin+m.end(),
                        "exact_source_quantity_sha256":_sha(m.group(0)),
                    })
                    if len(bare_numbers)>=MAX_SOURCE_LOCATION_CANDIDATES:
                        break
                if len(bare_numbers)>=MAX_SOURCE_LOCATION_CANDIDATES:
                    break
            kind_status=("same_number_only_without_supported_unit_or_rate"
                         if bare_numbers else "not_located_in_current_extracted_original")
            loc=bare_numbers
        # If a generated duration says "20 hours" but the approved
        # source elsewhere says "20 GPU-hours", the numeric literal
        # alone can conceal a wall-clock versus aggregated-accelerator
        # resource distinction. This is a SOURCE REVIEW CUE, NEVER a
        # proof that the generated sentence is false. The source may
        # discuss several different experiments.
        parallel_gpu_hours=[]
        plain_hours = kind=="duration" and unit in (
            "hour","hours","hr","hrs","h"
        )
        if plain_hours:
            for begin,end,label in units:
                for gpu in _GPU_HOUR_TOTAL.finditer(derived_original[begin:end]):
                    if gpu.group("value").replace(",",".") != norm_value:
                        continue
                    parallel_gpu_hours.append({
                        "extracted_source_unit_not_publisher_physical_page":label,
                        "derived_original_start":begin+gpu.start(),
                        "derived_original_end":begin+gpu.end(),
                        "same_numeric_value_with_GPU_hour_units_sha256":
                            _sha(gpu.group(0)),
                        "elapsed_time_or_aggregate_GPU_time_relationship":
                            "REVIEW_PHYSICAL_ORIGINAL",
                    })
                    if len(parallel_gpu_hours)>=MAX_SOURCE_LOCATION_CANDIDATES:
                        break
                if len(parallel_gpu_hours)>=MAX_SOURCE_LOCATION_CANDIDATES:
                    break
        claims.append({
            "generated_summary_start":match.start(),
            "generated_summary_end":match.end(),
            "generated_quantity_sha256":_sha(match.group(0)),
            "numeric_value":norm_value,
            "unit_as_written_in_generated_summary":raw_unit,
            "rate_context_as_written_in_generated_summary":rate,
            "kind":kind,
            "source_locator_status":kind_status,
            "source_locator_examples":loc,
            "potential_GPU_hours_vs_elapsed_hours_review":bool(parallel_gpu_hours),
            "same_numeric_value_parallel_GPU_hour_source_anchors":
                parallel_gpu_hours,
            "source_GPU_hour_candidate_is_not_proof_of_wrong_generated_time":True,
            "number_or_unit_match_does_not_establish_correct_metric_attribution":True,
        })
    counts={}
    for item in claims:
        status=item["source_locator_status"]
        counts[status]=counts.get(status,0)+1
    return {
        "schema":SCHEMA,
        "generated_summary_sha256":_sha(summary),
        "derived_original_sha256":_sha(derived_original),
        "quantity_claim_candidates":len(claims),
        "source_quantity_status_counts":dict(sorted(counts.items())),
        "possible_parallel_GPU_hour_context_review_candidates":sum(
            bool(item["potential_GPU_hours_vs_elapsed_hours_review"]) for item in claims
        ),
        "quantity_candidates_needing_unit_or_parallel_time_context_review":sum(
            item["source_locator_status"] not in (
                "exact_numeric_value_unit_and_rate_in_extracted_original",
                "same_numeric_value_equivalent_unit_spelling_and_rate_in_extracted_original",
            )
            or item["potential_GPU_hours_vs_elapsed_hours_review"]
            for item in claims
        ),
        "quantity_locators":claims,
        "original_source_unit_labels_are_extractor_metadata_not_physical_page_proof":True,
        "no_numbers_or_experiment_attribution_automatically_approved":True,
        "not_a_direct_publisher_table_or_figure_verification":True,
        "no_source_or_generated_summary_text_copied":True,
    }
