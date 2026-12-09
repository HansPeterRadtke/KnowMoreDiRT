"""Explicit numeric units require exact original source-byte locators, not inference."""
from __future__ import annotations

import pytest

from file_system_catalog.source_quantity_evidence import (
    scan_generated_explicit_quantities,
    MAX_QUANTITIES,
)

SOURCE=(
    "Metadata created for publisher original.\n"
    "[[SOURCE UNIT: PDF page 1]]\n"
    "The source measures a router at 9.05 ms/hop and a full model "
    "at 8.3 s/hop. A separate experiment reports 2.33× higher "
    "quality per dollar.\n"
    "[[SOURCE UNIT: PDF page 2]]\n"
    "In another dataset the router needed 17 ms/call and a different "
    "model achieved 1.7x performance.\n"
)


def scan(summary,source=SOURCE,**kwargs):
    return scan_generated_explicit_quantities(
        summary=summary,derived_original=source,**kwargs
    )


def test_exact_latency_seconds_and_multiplier_are_source_limited():
    r=scan("Our selected agent latency is 9.05 ms/hop vs 8.3 s/hop, and 2.33× quality.")
    assert r["quantity_claim_candidates"]==3
    assert r["source_quantity_status_counts"]=={
        "exact_numeric_value_unit_and_rate_in_extracted_original":3,
    }
    assert [x["kind"] for x in r["quantity_locators"]]==[
        "duration","duration","ratio"
    ]
    assert [x["numeric_value"] for x in r["quantity_locators"]]==[
        "9.05","8.3","2.33"
    ]
    assert all(x["source_locator_examples"][0][
        "extracted_original_source_unit_not_independent_PDF_page"]=="PDF page 1"
        for x in r["quantity_locators"])
    assert r["no_numbers_or_experiment_attribution_automatically_approved"]
    assert r["not_a_direct_publisher_table_or_figure_verification"]
    assert r["no_source_or_generated_summary_text_copied"]
    assert "The source measures" not in str(r)


def test_a_number_with_the_right_unit_but_wrong_rate_is_only_review_hint():
    r=scan("The router measured 9.05 ms.",source=SOURCE)
    assert r["source_quantity_status_counts"]=={
        "same_numeric_value_and_unit_but_rate_context_differs":1
    }


def test_right_number_but_wrong_unit_does_not_count_as_unit_support():
    r=scan("The router measured 9.05 s/hop.")
    assert r["quantity_locators"][0]["source_locator_status"] in (
        "same_number_only_without_supported_unit_or_rate",
        "not_located_in_current_extracted_original",
    )
    assert not r["source_quantity_status_counts"].get(
        "exact_numeric_value_unit_and_rate_in_extracted_original"
    )


def test_missing_multiplier_may_be_only_in_a_pdf_figure_not_auto_fraud():
    r=scan("Another benchmark achieved 6.99× faster results.")
    assert r["source_quantity_status_counts"]=={
        "not_located_in_current_extracted_original":1
    }
    assert r["no_numbers_or_experiment_attribution_automatically_approved"]


def test_generated_numeric_value_bare_in_source_requires_unit_review():
    r=scan("An agent completed in 39 ms/hop.",
           source="[[SOURCE UNIT: PDF page 1]]\nThe table reports latency 39 without units.")
    assert r["source_quantity_status_counts"]=={
        "same_number_only_without_supported_unit_or_rate":1
    }


def test_source_quantity_never_combines_adjacent_pdf_units():
    source=(
        "[[SOURCE UNIT: PDF page 1]]\n"
        "Measured latency: 9.05\n"
        "[[SOURCE UNIT: PDF page 2]]\n"
        "ms/hop is a printed label with no number on this page."
    )
    r=scan("Our router runs at 9.05 ms/hop.",source=source)
    assert not r["source_quantity_status_counts"].get(
        "exact_numeric_value_unit_and_rate_in_extracted_original")


def test_two_page_different_source_values_not_attributed_to_wrong_page():
    r=scan("The result was 17 ms/call.")
    x=r["quantity_locators"][0]["source_locator_examples"]
    assert len(x)==1
    assert x[0]["extracted_original_source_unit_not_independent_PDF_page"]=="PDF page 2"


def test_version_numbers_or_model_names_are_not_latency_values():
    r=scan("Qwen3-4B, version 1.3.5, 2025. The model is 7B.")
    assert r["quantity_claim_candidates"]==0


def test_millisecond_and_second_units_never_treated_as_equivalent_without_source():
    r=scan("We report 8300 ms/hop.")
    assert r["quantity_locators"][0]["source_locator_status"] != (
        "exact_numeric_value_unit_and_rate_in_extracted_original")


def test_decimal_comma_is_not_fabricated_source_text_replacement():
    s="[[SOURCE UNIT: PDF page 1]]\nA latency of 9,05 ms was measured."
    r=scan("The latency was 9,05 ms.",source=s)
    assert r["quantity_locators"][0]["numeric_value"]=="9.05"
    assert r["source_quantity_status_counts"]=={
        "exact_numeric_value_unit_and_rate_in_extracted_original":1
    }


def test_uppercase_rate_and_ratio_renderings_supported():
    s="[[SOURCE UNIT: PDF page 1]]\nIt measured 9.05 MS/HOP, and 2.33X relative speed."
    r=scan("The result is 9.05 ms/hop and 2.33x.",source=s)
    assert r["source_quantity_status_counts"]=={
        "exact_numeric_value_unit_and_rate_in_extracted_original":2
    }


def test_real_report_cannot_claim_actual_publisher_physical_pdf_page():
    r=scan("The router uses 9.05 ms/hop.")
    assert r["original_source_unit_labels_are_extractor_metadata_not_physical_page_proof"]
    assert "original_pdf_page_verified" not in r


def test_generated_unit_prefix_not_part_of_larger_word():
    r=scan("Experiment 100student tokens/s model version 2.0.")
    assert r["quantity_claim_candidates"]==0


def test_reject_missing_source_unit_marker():
    with pytest.raises(ValueError,match="no bounded source units"):
        scan("The answer was 9.05 ms/hop.",source="Some text with 9.05 ms/hop.")


def test_reject_duplicate_same_label_source_units():
    with pytest.raises(ValueError,match="duplicated"):
        scan("The answer was 9.05 ms/hop.",
             source="[[SOURCE UNIT: PDF page 1]]\nabc\n"
                    "[[SOURCE UNIT: PDF page 1]]\n9.05 ms/hop")


def test_reject_empty_source_or_generated_summary():
    for summary,source in (("",SOURCE),("9.05 ms/hop","")):
        with pytest.raises(ValueError,match="unbounded"):
            scan(summary,source=source)


def test_overlong_original_or_summary_rejected():
    with pytest.raises(ValueError,match="unbounded"):
        scan("9.05 ms/hop",source="a"*20_000_001)
    with pytest.raises(ValueError,match="unbounded"):
        scan("a"*200_001)


def test_explicit_quantity_count_limit_fails_closed():
    many=" / ".join(["9.05 ms/hop"]*41)
    with pytest.raises(ValueError,match="too many"):
        scan(many)


def test_boolean_count_limit_is_not_accepted_as_one():
    with pytest.raises(ValueError,match="unbounded"):
        scan("9.05 ms/hop",max_quantities=True)


def test_unbounded_repeated_source_matches_fail_closed_instead_of_partial():
    source="[[SOURCE UNIT: PDF page 1]]\n" + ("9.05 ms/hop\n"*3002)
    with pytest.raises(ValueError,match="too many source numeric-unit"):
        scan("9.05 ms/hop",source=source)


def test_unknown_numeric_unit_is_not_invented_by_our_scanner():
    r=scan("The device needed 1700 watts and 50 amperes.")
    assert r["quantity_claim_candidates"]==0


def test_matching_elapsed_number_with_GPU_hours_elsewhere_flags_context():
    source=(
        "[[SOURCE UNIT: PDF page 2]]\n"
        "Only 20 hours of training on A100 GPUs are reported in the overview.\n"
        "[[SOURCE UNIT: PDF page 14]]\n"
        "Fine-tuning requires roughly 5 hours on 4×A100 GPUs, "
        "equivalent to approximately 20 GPU-hours for 9242 samples."
    )
    result=scan("Training took 20 hours on A100 GPUs.",source=source)
    assert result["quantity_claim_candidates"]==1
    assert result["source_quantity_status_counts"]=={
        "exact_numeric_value_unit_and_rate_in_extracted_original":1,
    }
    assert result["possible_parallel_GPU_hour_context_review_candidates"]==1
    assert result["quantity_candidates_needing_unit_or_parallel_time_context_review"]==1
    candidate=result["quantity_locators"][0]
    assert candidate["potential_GPU_hours_vs_elapsed_hours_review"] is True
    assert len(candidate["same_numeric_value_parallel_GPU_hour_source_anchors"])==1
    assert (candidate["same_numeric_value_parallel_GPU_hour_source_anchors"][0][
        "extracted_source_unit_not_publisher_physical_page"
    ]=="PDF page 14")
    assert candidate["source_GPU_hour_candidate_is_not_proof_of_wrong_generated_time"]


def test_plain_hours_without_parallel_gpu_hour_context_is_not_flagged():
    source="[[SOURCE UNIT: PDF page 2]]\nThis training took 20 hours on A100 GPUs."
    result=scan("Training required 20 hours.",source=source)
    assert result["quantity_claim_candidates"]==1
    assert result["possible_parallel_GPU_hour_context_review_candidates"]==0
    assert result["quantity_candidates_needing_unit_or_parallel_time_context_review"]==0


def test_generated_explicit_GPU_hours_is_not_mistaken_for_elapsed_hours():
    source="[[SOURCE UNIT: PDF page 14]]\nFine-tuning cost 20 GPU-hours."
    result=scan("Fine-tuning took 20 GPU-hours.",source=source)
    assert result["quantity_claim_candidates"]==1
    assert result["quantity_locators"][0]["unit_as_written_in_generated_summary"].lower()=="gpu-hours"
    assert result["quantity_locators"][0]["source_locator_status"]==(
        "exact_numeric_value_unit_and_rate_in_extracted_original"
    )
    assert result["possible_parallel_GPU_hour_context_review_candidates"]==0


def test_different_gpu_hour_total_does_not_qualify_an_elapsed_hours_claim():
    source=(
        "[[SOURCE UNIT: PDF page 2]]\nWall-clock time was 20 hours.\n"
        "[[SOURCE UNIT: PDF page 14]]\nThe total was 40 GPU-hours."
    )
    result=scan("Training required 20 hours.",source=source)
    assert result["quantity_claim_candidates"]==1
    assert result["possible_parallel_GPU_hour_context_review_candidates"]==0


def test_source_only_gpu_hours_not_a_fake_exact_elapsed_match():
    source="[[SOURCE UNIT: PDF page 14]]\nTotal accelerator training cost: 20 GPU-hours."
    result=scan("The training took 20 hours.",source=source)
    assert result["quantity_claim_candidates"]==1
    assert result["possible_parallel_GPU_hour_context_review_candidates"]==1
    assert result["quantity_locators"][0]["source_locator_status"]!=(
        "exact_numeric_value_unit_and_rate_in_extracted_original"
    )
    assert result["no_numbers_or_experiment_attribution_automatically_approved"]


def test_gpu_hours_quote_does_not_invent_publisher_physical_page_identity():
    source="[[SOURCE UNIT: PDF page 14]]\nIt took 5 hours on four A100 cards (20 GPU-hours)."
    result=scan("Training took 20 hours.",source=source)
    anchor=result["quantity_locators"][0]["same_numeric_value_parallel_GPU_hour_source_anchors"][0]
    assert "publisher_physical_page" not in anchor
    assert "publisher_pdf_page_verified" not in anchor
    assert anchor["elapsed_time_or_aggregate_GPU_time_relationship"]=="REVIEW_PHYSICAL_ORIGINAL"


def test_regulatory_SEC_filing_count_is_not_seconds():
    source="[[SOURCE UNIT: PDF page 1]]\nWe reviewed 1,300 SEC 10-K filings."
    r=scan("The study uses 1,300 SEC 10-K filings.",source=source)
    assert r["quantity_claim_candidates"]==0
    assert r["source_quantity_status_counts"]=={}


def test_regulatory_acronym_in_original_cannot_support_elapsed_seconds():
    source="[[SOURCE UNIT: PDF page 1]]\nWe review 10 SEC Form 10-K filings."
    r=scan("The task took 10 sec.",source=source)
    assert r["quantity_claim_candidates"]==1
    assert r["quantity_locators"][0]["source_locator_status"]=="same_number_only_without_supported_unit_or_rate"


def test_real_uppercase_seconds_not_discarded():
    source="[[SOURCE UNIT: PDF page 1]]\nMeasured elapsed time: 10 SEC."
    r=scan("It took 10 SEC.",source=source)
    assert r["source_quantity_status_counts"]=={
        "exact_numeric_value_unit_and_rate_in_extracted_original":1}


def test_equivalent_duration_spelling_retains_exact_source_span():
    import hashlib
    source="[[SOURCE UNIT: PDF page 1]]\nGenerated clips exceed 10 minutes."
    r=scan("The clips exceed 10 mins.",source=source)
    item=r["quantity_locators"][0]
    assert item["source_locator_status"]=="same_numeric_value_equivalent_unit_spelling_and_rate_in_extracted_original"
    loc=item["source_locator_examples"][0]
    assert source[loc["derived_original_start"]:loc["derived_original_end"]]=="10 minutes"
    assert loc["exact_source_quantity_sha256"]==hashlib.sha256(b"10 minutes").hexdigest()
    assert r["quantity_candidates_needing_unit_or_parallel_time_context_review"]==0
    assert r["no_numbers_or_experiment_attribution_automatically_approved"]


def test_equivalent_spelling_does_not_hide_rate_difference_or_conversion():
    source="[[SOURCE UNIT: PDF page 1]]\n10 seconds per hop and 20 GPU-hours."
    r=scan("The model took 10 sec and 20 hrs.",source=source)
    a,b=r["quantity_locators"]
    assert a["source_locator_status"]=="same_numeric_value_and_unit_but_rate_context_differs"
    assert b["source_locator_status"]=="same_number_only_without_supported_unit_or_rate"
    assert b["potential_GPU_hours_vs_elapsed_hours_review"]
    r=scan("10000 ms per hop.",source=source)
    assert r["quantity_locators"][0]["source_locator_status"]=="not_located_in_current_extracted_original"


def test_exact_spelling_preferred_over_equivalent_earlier_source():
    source=("[[SOURCE UNIT: PDF page 1]]\n10 minutes.\n"
            "[[SOURCE UNIT: PDF page 2]]\n10 mins.")
    r=scan("10 mins.",source=source)
    item=r["quantity_locators"][0]
    assert item["source_locator_status"]=="exact_numeric_value_unit_and_rate_in_extracted_original"
    assert item["source_locator_examples"][0]["extracted_original_source_unit_not_independent_PDF_page"]=="PDF page 2"
