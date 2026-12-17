"""Tests for citation checking. No API calls."""
from finsight.citations import check_citations, cited_pages, source_list, split_sentences
from finsight.rag_pipeline import NOT_FOUND


def passage(page, text, item="Item 7"):
    return {"page": page, "text": text, "item": item, "company": "Microsoft",
            "fiscal_year": 2026, "doc_type": "10-K", "chunk_ids": [f"DOC_p{page:03d}_c00"]}


PASSAGES = [
    passage(43, "Cash from operations increased $46.8 billion to $182.9 billion for fiscal year 2026."),
    passage(53, "Net cash from operations\n182,935\n136,162\n118,548", item="Item 8"),
]


def test_cited_pages_formats():
    assert cited_pages("A [p. 43]. B [p. 43, 53]. C [pp. 50-51]. D [p.12; p. 13].") == [43, 53, 50, 51, 12, 13]


def test_split_sentences_handles_markdown_and_decimals():
    sentences = split_sentences("The company generated **$182.9 billion** [p. 43].\n- Up $46.8 billion [p. 43].")
    assert sentences == ["The company generated $182.9 billion [p. 43].", "Up $46.8 billion [p. 43]."]


def test_correct_answer_is_valid():
    answer = ("The company generated **$182.9 billion** in net cash from operations for fiscal year 2026 [p. 43]. "
              "The cash flow statement reports this as 182,935 (in millions) [p. 53].")
    check = check_citations(answer, PASSAGES)
    assert check["valid"]
    assert check["cited_pages"] == [43, 53]
    assert check["invalid_pages"] == [] and check["unsupported_numbers"] == []


def test_page_not_in_sources_is_invalid():
    check = check_citations("Cash was $182.9 billion [p. 99].", PASSAGES)
    assert check["invalid_pages"] == [99]
    assert not check["valid"]


def test_wrong_number_is_unsupported():
    check = check_citations("Cash from operations was $190.2 billion [p. 43].", PASSAGES)
    assert [u["number"] for u in check["unsupported_numbers"]] == [190.2]
    assert not check["valid"]


def test_number_on_a_different_page_is_unsupported():
    # 182,935 is on p. 53, not p. 43: right number, wrong citation
    check = check_citations("Operating cash flow was 182,935 million [p. 43].", PASSAGES)
    assert [u["number"] for u in check["unsupported_numbers"]] == [182935.0]


def test_uncited_numeric_sentence_is_flagged_but_not_invalid():
    check = check_citations("Cash grew to $182.9 billion.\nIt rose a lot [p. 43].", PASSAGES)
    assert check["uncited_sentences"] == ["Cash grew to $182.9 billion."]
    assert check["valid"]


def test_interpretation_sentences_are_not_flagged():
    check = check_citations("Interpretation: cash grew about 34% faster than before.", PASSAGES)
    assert check["uncited_sentences"] == []


def test_not_found_answer_is_valid():
    check = check_citations(NOT_FOUND, PASSAGES)
    assert check["valid"] and check["cited_pages"] == []


def test_source_list_labels_and_order():
    sources = source_list("X [p. 53]. Y [p. 43]. Z [p. 99].", PASSAGES)
    assert [s["label"] for s in sources] == [
        "Microsoft FY2026 10-K, p. 53 (Item 8)", "Microsoft FY2026 10-K, p. 43 (Item 7)"]
    assert "182,935" in sources[0]["text"]


def test_form_names_are_not_figures():
    check = check_citations("The 10-K and the 8-K describe several AI risks [p. 43].", PASSAGES)
    assert check["unsupported_numbers"] == [] and check["valid"]
    assert check_citations("The 10-K lists many risks. More detail [p. 43].", PASSAGES)["uncited_sentences"] == []


def test_answer_without_any_citation_is_invalid():
    check = check_citations("Revenue increased because of strong cloud demand.", PASSAGES)
    assert check["missing_citations"] and not check["valid"]


def test_invalid_page_is_not_double_counted_as_unsupported_numbers():
    check = check_citations("Cash was $182.9 billion in 2026 [p. 99].", PASSAGES)
    assert check["invalid_pages"] == [99]
    assert check["unsupported_numbers"] == []


def test_citation_after_full_stop_belongs_to_previous_sentence():
    answer = "- Cash grew to $182.9 billion. [p. 43]\n- Statement total 182,935. [p. 53]"
    assert split_sentences(answer) == ["Cash grew to $182.9 billion. [p. 43]", "Statement total 182,935. [p. 53]"]
    check = check_citations(answer, PASSAGES)
    assert check["uncited_sentences"] == [] and check["valid"]


def test_sentence_inherits_its_lines_citation():
    answer = "- Cash rose $46.8 billion. It reached $182.9 billion. [p. 43]\n- Total cash grew strongly to $200.5 billion."
    check = check_citations(answer, PASSAGES)
    # Both sentences on the first line are covered by [p. 43]; the second line has no citation
    assert check["uncited_sentences"] == ["Total cash grew strongly to $200.5 billion."]
    assert check["valid"]


def test_inherited_citation_still_checks_numbers():
    answer = "- Cash rose $99.9 billion. It reached $182.9 billion. [p. 43]"
    check = check_citations(answer, PASSAGES)
    assert [u["number"] for u in check["unsupported_numbers"]] == [99.9]
    assert not check["valid"]


def test_years_are_not_checked_as_figures():
    # "2026" is not on p. 43's text below, but a year is a label, not a figure to verify
    passages = [passage(43, "Cash from operations increased $46.8 billion to $182.9 billion.")]
    check = check_citations("In fiscal year 2026 (FY2026), cash rose to $182.9 billion [p. 43].", passages)
    assert check["unsupported_numbers"] == [] and check["valid"]


def test_four_digit_amounts_are_still_checked():
    # "2,050" has a thousands comma, so it is an amount, not a year
    check = check_citations("The charge was $2,050 million [p. 43].", PASSAGES)
    assert [u["number"] for u in check["unsupported_numbers"]] == [2050.0]


def test_calculator_results_count_as_supported():
    answer = "Operating margin was about 47.3% [p. 43]."
    assert not check_citations(answer, PASSAGES)["valid"]
    assert check_citations(answer, PASSAGES, computed={47.3, 47.27})["valid"]


def test_year_followed_by_a_comma_is_not_checked():
    passages = [passage(40, "Research and development\n35,562\n32,488")]
    answer = "R&D was $35,562 million in fiscal year 2026, up from $32,488 million in 2025. [p. 40]"
    check = check_citations(answer, passages)
    assert check["unsupported_numbers"] == [] and check["valid"]


# --- false alarms found in the Phase 15 run ---

def test_prose_page_reference_is_not_a_figure_or_a_sentence_end():
    passages = [passage(38, "Revenue\n331,839\n281,724")]
    answer = "Change: 331,839 - 281,724 = 50,115 (inputs from p. 38 for both years). [p. 38]"
    assert len(split_sentences(answer)) == 1
    check = check_citations(answer, passages, computed={50115.0})
    assert check["unsupported_numbers"] == [] and check["valid"]


def test_prose_page_reference_at_end_of_sentence():
    passages = [passage(37, "Diluted earnings per share\n17.95\n13.64")]
    answer = "Diluted EPS rose from $13.64 to $17.95 [p. 37]. Both inputs are from p. 37."
    assert check_citations(answer, passages)["valid"]


def test_day_in_a_date_is_not_a_figure():
    passages = [passage(77, "Total unearned revenue\n75,712")]
    answer = "Total unearned revenue at June 30, 2026 was $75,712 million [p. 77]."
    assert check_citations(answer, passages)["valid"]


def test_billions_rounded_from_millions_are_supported():
    passages = [passage(85, "Total\n331,839\n281,724")]
    good = "Revenue was $331,839 million (about $331.8 billion) [p. 85]."
    assert check_citations(good, passages)["valid"]
    wrong = "Revenue was about $335.8 billion [p. 85]."     # no page figure rounds to this
    assert not check_citations(wrong, passages)["valid"]


# --- several reports (Phase 18) ---

from finsight.citations import cited_refs, source_code  # noqa: E402

TWO_DOCS = [
    {**passage(37, "Revenue\n331,839\n281,724"), "document": "MSFT_FY2026_10K.pdf"},
    {**passage(40, "Revenue\n215,938\n130,497", item="Item 7"), "document": "NVDA_FY2026_10K.pdf",
     "company": "NVIDIA"},
]


def test_source_code_comes_from_file_name_and_year():
    assert source_code(TWO_DOCS[0]) == "MSFT FY2026" and source_code(TWO_DOCS[1]) == "NVDA FY2026"


def test_cited_refs_with_source_codes():
    text = "A [MSFT FY2026, p. 37]. B [MSFT FY2026, p. 37; NVDA FY2026, p. 40, 41]. C [NVDA FY2026 10-K, p. 42]."
    assert cited_refs(text) == [("MSFT FY2026", 37), ("NVDA FY2026", 40), ("NVDA FY2026", 41), ("NVDA FY2026", 42)]


def test_each_number_is_checked_against_its_own_report():
    good = "Microsoft revenue was $331,839 million [MSFT FY2026, p. 37]; NVIDIA's was $215,938 million [NVDA FY2026, p. 40]."
    check = check_citations(good, TWO_DOCS)
    assert check["valid"] and check["cited_sources"] == ["MSFT FY2026 p. 37", "NVDA FY2026 p. 40"]
    # NVIDIA's revenue attributed to Microsoft's page: the right number, the wrong company
    wrong = "Microsoft revenue was $215,938 million [MSFT FY2026, p. 37]."
    assert not check_citations(wrong, TWO_DOCS)["valid"]


def test_page_only_citation_is_ambiguous_with_two_reports():
    check = check_citations("Revenue was $331,839 million [p. 37].", TWO_DOCS)
    assert not check["valid"] and check["invalid_sources"] == ["? (no source named) p. 37"]


def test_page_of_the_other_report_is_invalid():
    check = check_citations("Revenue was $215,938 million [MSFT FY2026, p. 40].", TWO_DOCS)
    assert check["invalid_sources"] == ["MSFT FY2026 p. 40"]


def test_source_list_with_two_reports():
    sources = source_list("X [NVDA FY2026, p. 40]. Y [MSFT FY2026, p. 37].", TWO_DOCS)
    assert [(s["source"], s["page"]) for s in sources] == [("NVDA FY2026", 40), ("MSFT FY2026", 37)]
    assert sources[0]["label"].startswith("NVIDIA FY2026 10-K, p. 40")


def test_iso_date_is_not_a_figure():
    # Found in the Phase 18a run: "The fiscal year ended 2026-01-25" was flagged (the "01")
    passages = [{**passage(37, "Revenue for fiscal year 2026 was $215.9 billion."), "document": "NVDA_FY2026_10K.pdf"}]
    assert check_citations("The fiscal year ended 2026-01-25 [NVDA FY2026, p. 37].", passages)["valid"]
