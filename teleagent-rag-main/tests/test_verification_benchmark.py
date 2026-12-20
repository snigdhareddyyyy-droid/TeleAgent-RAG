"""Model-free regression tests for the paired verification benchmark."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from teleagent_rag.agents.verification_agent import VerificationAgent
from teleagent_rag.evaluation.verification_benchmark import (
    evaluate_modes, load_agents, load_claims, summarize,
)


def case(label):
    return {"id": label, "group_id": "group", "gold": label, "claim": "Example claim " + label,
            "evidence": {"text": "Example source text.", "doc": "spec", "section_id": "1.2"}}


def test_confusion_counts_separate_false_positive_and_false_discovery_rates():
    rows = [
        {"gold": "supported", "accepted": True, "latency_s": 1},
        {"gold": "supported", "accepted": False, "latency_s": 2},
        {"gold": "contradicted", "accepted": True, "latency_s": 3},
        {"gold": "neutral", "accepted": False, "latency_s": 4},
        {"gold": "neutral", "accepted": False, "latency_s": 5},
    ]
    metrics = summarize(rows)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (1, 1, 2, 1)
    assert metrics["support_precision"] == 0.5
    assert metrics["support_recall"] == 0.5
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert metrics["false_discovery_rate"] == 0.5
    assert metrics["by_gold_label"]["contradicted"]["acceptance_rate"] == 1
    assert metrics["by_gold_label"]["neutral"]["acceptance_rate"] == 0
    assert "nli_label_accuracy" not in metrics


def test_nli_confusion_does_not_count_rejected_contradiction_as_correct_label():
    rows = [
        {"gold": "contradicted", "accepted": False, "verdict": "neutral", "latency_s": 0.1},
        {"gold": "supported", "accepted": True, "verdict": "supported", "latency_s": 0.1},
    ]
    result = summarize(rows)
    assert result["decision_accuracy"] == 1
    assert result["nli_label_accuracy"] == 0.5
    assert result["nli_confusion"]["contradicted"]["neutral"] == 1


def test_frozen_cases_are_identical_and_warmup_excluded():
    cases = [case(label) for label in ("supported", "contradicted", "neutral")]
    calls = []

    def fake(name):
        def verify(claim, evidence, threshold):
            calls.append((name, claim, evidence[0]["text"], threshold))
            label = claim.split()[-1]
            result = {"mode": "nli" if name == "nli" else "similarity", "num_claims": 1,
                      "refused": False, "is_faithful": label == "supported",
                      "score": float(label == "supported")}
            if name == "nli":
                result["claim_details"] = [{"status": label}]
            return result
        return SimpleNamespace(verify=verify)

    results = evaluate_modes(cases, {"similarity": fake("similarity"), "nli": fake("nli")},
                             warmup=1, threshold=0.55)
    for name in results:
        rows = results[name]["results"]
        assert [r["id"] for r in rows] == [c["id"] for c in cases]
        assert results[name]["summary"]["n"] == 3
        expected = [(name, c["claim"], c["evidence"]["text"], .55) for c in cases]
        assert [call for call in calls[2:] if call[0] == name] == expected
    assert calls[0][1] == calls[1][1] == cases[0]["claim"]
    assert results["nli"]["summary"]["nli_label_accuracy"] == 1


def test_mode_fallback_is_rejected(monkeypatch):
    monkeypatch.setattr("teleagent_rag.evaluation.verification_benchmark.VerificationAgent",
                        lambda **kwargs: SimpleNamespace(mode="similarity"))
    with pytest.raises(RuntimeError, match="refusing lexical fallback"):
        load_agents(["nli"], {"verification": {"nli_model": "test"}}, "cpu")


def test_committed_claims_have_balanced_labels_and_verified_provenance():
    metadata = json.loads(Path("data/faiss_indexes/main_meta.json").read_text())
    cases = load_claims("data/evaluation/verification_claims.json", metadata)
    assert len(cases) == 36
    assert len({c["group_id"] for c in cases}) == 12
    assert all(sum(c["gold"] == label for c in cases) == 12
               for label in ("supported", "contradicted", "neutral"))
    result = evaluate_modes(cases, {"lexical": VerificationAgent()}, warmup=0)
    assert result["lexical"]["summary"]["n"] == 36
    assert "nli_label_accuracy" not in result["lexical"]["summary"]
    damaged = list(metadata)
    index = cases[0]["evidence"]["metadata_row"]
    damaged[index] = dict(damaged[index], text="Different evidence.")
    with pytest.raises(ValueError, match="Reference evidence changed"):
        load_claims("data/evaluation/verification_claims.json", damaged)


def test_paired_decision_comparison_counts_both_wins_and_losses():
    from teleagent_rag.evaluation.verification_benchmark import compare_decisions

    baseline = [
        {"id": "a", "gold": "contradicted", "accepted": True},
        {"id": "b", "gold": "supported", "accepted": True},
        {"id": "c", "gold": "neutral", "accepted": False},
    ]
    challenger = [
        dict(baseline[0], accepted=False),
        dict(baseline[1], accepted=False),
        baseline[2],
    ]
    summary = compare_decisions(baseline, challenger)
    assert summary == {"both_correct": 1, "challenger_wins": 1,
                       "challenger_losses": 1, "both_wrong": 0,
                       "net_correct_decisions": 0}
    with pytest.raises(ValueError, match="identical"):
        compare_decisions(baseline, challenger[:2])


def test_actual_nli_aggregation_can_be_scored_with_simulated_predictions():
    case_row = case("contradicted")
    verifier = VerificationAgent()
    verifier.mode = "nli"
    verifier.nli_labels = {0: "supported", 1: "neutral", 2: "contradicted"}
    verifier.nli = SimpleNamespace(predict=lambda pairs, **kwargs: [[.04, .04, .92]] * len(pairs))
    result = evaluate_modes([case_row], {"nli": verifier}, warmup=0)["nli"]
    assert result["results"][0]["verdict"] == "contradicted"
    assert not result["results"][0]["accepted"]
    assert result["summary"]["false_positive_rate"] == 0
