"""Model-free checks for section-level retrieval scoring."""

import pytest

from teleagent_rag.evaluation.retrieval_benchmark import (
    score_retrieval, summarize_retrieval,
)


def test_score_preserves_full_question_and_counts_matches():
    question = "What is the timer configuration? " * 5
    results = [
        {"doc": "other", "section_id": "1.2"},
        {"doc": "spec", "section_id": "1.2"},
        {"doc": "spec", "section_id": "1.2"},
    ]
    row = score_retrieval(question, ("spec", "1.2"), results)
    assert row["question"] == question
    assert row["rank"] == 2
    assert row["rr"] == 0.5
    assert row["hit_topk"] and not row["hit_top1"]
    assert row["relevant_hits_at_k"] == 2
    assert "recall_k" not in row


def test_summary_labels_matching_count_not_recall():
    gold = ("spec", "1.2")
    match = {"doc": "spec", "section_id": "1.2"}
    rows = [score_retrieval("Q1", gold, [match] * 3),
            score_retrieval("Q2", gold, [])]
    stats = summarize_retrieval(rows, 5)
    assert stats["MRR"] == 0.5
    assert stats["topk_accuracy"] == 0.5
    assert stats["avg_relevant_hits_at_k"] == 1.5
    assert "recall_at_k" not in stats


def test_empty_summary_requires_questions():
    with pytest.raises(ValueError, match="empty"):
        summarize_retrieval([], 5)
