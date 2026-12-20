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


def test_frozen_cases_round_trip_and_reuse(tmp_path):
    from types import SimpleNamespace
    from teleagent_rag.evaluation.retrieval_benchmark import (
        evaluate_cases, load_cases, save_cases,
    )

    cases = [
        {"id": "Q0001", "question": "Long query " * 20,
         "gold_doc": "spec", "gold_section": "1.2"},
        {"id": "Q0002", "question": "What is the timer duration?",
         "gold_doc": "spec", "gold_section": "1.3"},
    ]
    path = tmp_path / "frozen.json"
    save_cases(path, cases)
    assert load_cases(path) == cases
    with pytest.raises(FileExistsError):
        save_cases(path, cases)

    calls = []

    def retrieve(query, top_k):
        calls.append((query, top_k))
        return [{"doc": "spec", "section_id": "1.2"}]

    retriever = SimpleNamespace(retrieve=retrieve)
    first = evaluate_cases(load_cases(path), retriever, 5)
    second = evaluate_cases(load_cases(path), retriever, 5)
    assert first == second
    assert [r["id"] for r in first] == ["Q0001", "Q0002"]
    assert [r["rank"] for r in first] == [1, 0]
    assert calls == [(case["question"], 5) for case in cases] * 2


def test_frozen_cases_reject_duplicate_ids(tmp_path):
    from teleagent_rag.evaluation.retrieval_benchmark import save_cases

    case = {"id": "Q1", "question": "What is the timer?",
            "gold_doc": "spec", "gold_section": "1.2"}
    with pytest.raises(ValueError, match="Duplicate"):
        save_cases(tmp_path / "bad.json", [case, case])


def test_case_generation_is_separate_from_retrieval():
    from teleagent_rag.evaluation.retrieval_benchmark import generate_cases

    meta = [{"level": "paragraph", "section_id": "1.2", "doc": "spec",
             "text": "This technical passage includes details about a timer. " * 8}]
    cases = generate_cases(meta, 1, 7, lambda text: "What is the timer configuration?")
    assert cases == [{"id": "Q0001", "question": "What is the timer configuration?",
                      "gold_doc": "spec", "gold_section": "1.2"}]
