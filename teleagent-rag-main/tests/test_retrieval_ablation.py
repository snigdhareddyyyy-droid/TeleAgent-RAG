"""Model-free tests of controlled retrieval comparisons."""

from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest

from teleagent_rag.agents.retrieval_agent import RetrievalAgent
from teleagent_rag.evaluation.retrieval_ablation import (
    VARIANTS, evaluate_variants, validate_reference_cases,
)


def passage(name, doc="spec", section="1.2"):
    return {"chunk_id": name, "doc": doc, "section_id": section, "text": name}


def test_rerank_can_be_disabled_without_unloading_model():
    rows = [passage("first"), passage("second")]
    store = SimpleNamespace(search=lambda query, k: rows)
    agent = RetrievalAgent(SimpleNamespace(embed_query=lambda query: np.ones(2)), store)
    calls = []

    def predict(pairs):
        calls.append(pairs)
        return [-2.0, 2.0]

    agent.reranker = SimpleNamespace(predict=predict)
    assert [r["text"] for r in agent.retrieve("Q", mode="dense", rerank=False)] == ["first", "second"]
    assert not calls
    assert [r["text"] for r in agent.retrieve("Q", mode="dense")] == ["second", "first"]
    assert len(calls) == 1


def test_ablation_same_cases_rotated_order_and_excluded_warmup():
    cases = [
        dict(id="Q1", question="First complete question?", gold_doc="spec",
             gold_section="1.2", anchor="expected clause"),
        dict(id="Q2", question="Second complete question?", gold_doc="spec",
             gold_section="1.2", anchor="expected clause"),
    ]
    calls = []

    def retrieve(question, top_k, **settings):
        calls.append((question, top_k, settings))
        return [passage("expected clause")] if settings["mode"] == "hybrid" else [passage("noise", doc="other")]

    ticks = count()
    report = evaluate_variants(
        cases, SimpleNamespace(retrieve=retrieve), ["dense", "hybrid"], k=5,
        warmup=1, clock=lambda: next(ticks) / 10,
    )
    assert calls == [
        (cases[0]["question"], 5, VARIANTS["dense"]),
        (cases[0]["question"], 5, VARIANTS["hybrid"]),
        (cases[0]["question"], 5, VARIANTS["dense"]),
        (cases[0]["question"], 5, VARIANTS["hybrid"]),
        (cases[1]["question"], 5, VARIANTS["hybrid"]),
        (cases[1]["question"], 5, VARIANTS["dense"]),
    ]
    for result in report.values():
        assert [row["id"] for row in result["results"]] == ["Q1", "Q2"]
        assert result["summary"]["n"] == 2
        assert result["summary"]["p50_latency_s"] == 0.1
    assert report["dense"]["summary"]["topk_accuracy"] == 0
    assert report["hybrid"]["summary"]["topk_accuracy"] == 1
    assert report["hybrid"]["summary"]["anchor_topk_rate"] == 1


def test_reference_labels_and_anchor_validation():
    cases = [dict(id="Q1", question="Q?", gold_doc="spec", gold_section="1.2",
                  metadata_row=0, anchor="expected clause")]
    validate_reference_cases(cases, [passage("expected clause")])
    with pytest.raises(ValueError, match="Reference evidence changed"):
        validate_reference_cases(cases, [passage("wrong text")])
    with pytest.raises(ValueError, match="Missing gold section"):
        validate_reference_cases(cases, [passage("expected clause", section="2.3")])


def test_real_retrieval_modes_share_per_channel_budget():
    calls = []
    dense = passage("dense")
    sparse = passage("sparse")

    def search(query, k):
        calls.append(("dense", k))
        return [dense, passage("shared")]

    def search_keywords(query, k):
        calls.append(("keyword", k))
        return [sparse, passage("shared")]

    store = SimpleNamespace(search=search, search_keywords=search_keywords)
    agent = RetrievalAgent(SimpleNamespace(embed_query=lambda query: np.ones(2)), store, candidate_k=10)
    result = agent.retrieve("same query", mode="hybrid", routing="off", rerank=False, top_k=3)
    assert calls == [("dense", 10), ("keyword", 10)]
    assert result[0]["chunk_id"] == "shared"
    assert len(result) == 3


def test_committed_reference_set_matches_current_metadata():
    import json
    from pathlib import Path
    from teleagent_rag.evaluation.retrieval_benchmark import load_cases

    cases = load_cases("data/evaluation/retrieval_reference_cases.json")
    metadata = json.loads(Path("data/faiss_indexes/main_meta.json").read_text())
    validate_reference_cases(cases, metadata)
    assert len(cases) == 25
    assert all(case["anchor"] for case in cases)
