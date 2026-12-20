"""Model-free checks of prompt context selection."""

import pytest

from teleagent_rag.context_window import format_context, select_context_chunks, select_window


def test_query_aware_window_recovers_late_evidence():
    relevant = "On T304 expiry the UE initiates re-establishment."
    text = "Unrelated power control information. " * 30 + relevant
    assert relevant not in text[:120]
    excerpt = select_window(text, "What happens on T304 expiry?", 120)
    assert relevant in excerpt
    assert len(excerpt) <= 120
    assert excerpt in text


def test_short_passage_and_unmatched_query_keep_original_behavior():
    text = "The UE initiates the procedure."
    assert select_window(text, "procedure", 80) == text
    long_text = text * 20
    assert select_window(long_text, "T999", 100) == long_text[:100].strip()
    assert select_window(long_text, "What is the", 100) == long_text[:100].strip()


def test_distinct_terms_beat_repetition():
    text = "T304 " * 40 + "unrelated text " * 30 + "T304 expiry starts recovery."
    excerpt = select_window(text, "T304 expiry recovery", 90)
    assert "T304 expiry starts recovery." in excerpt


def test_context_preserves_source_order_identity_and_original_chunks():
    chunks = [
        {"chunk_id": f"c{i}", "doc": "spec", "section_id": str(i),
         "text": "Unrelated filler. " * 30 + f"F1-C procedure is defined in section {i}."}
        for i in range(6)
    ]
    selected = select_context_chunks(chunks, "F1-C procedure", max_chunks=4, char_budget=100)
    assert len(selected) == 4
    assert [chunk["chunk_id"] for chunk in selected] == ["c0", "c1", "c2", "c3"]
    assert all("F1-C procedure" in chunk["text"] and len(chunk["text"]) <= 100
               for chunk in selected)
    assert len(chunks[0]["text"]) > 100
    formatted = format_context(selected)
    assert "[Source 1] (spec 0)" in formatted
    assert "[Source 4] (spec 3)" in formatted
    assert "[Source 5]" not in formatted
    # The selected view is idempotent when reused for verification or formatting.
    assert selected == select_context_chunks(selected, "F1-C procedure", max_chunks=4, char_budget=100)


def test_invalid_budget():
    with pytest.raises(ValueError, match="positive"):
        select_window("text", "query", 0)


def test_anchor_audit_compares_identical_passages():
    from teleagent_rag.evaluation.context_audit import audit

    rows = [{"text": "Unrelated filler. " * 30 + "T304 expiry initiates recovery."}]
    cases = [{"id": "Q1", "metadata_row": "0", "question": "What occurs on T304 expiry?",
              "anchor": "T304 expiry initiates recovery."}]
    result = audit(rows, cases, 100)
    assert result["prefix_visible"] == 0
    assert result["query_window_visible"] == 1
    assert result["gained"] == ["Q1"] and result["lost"] == []
