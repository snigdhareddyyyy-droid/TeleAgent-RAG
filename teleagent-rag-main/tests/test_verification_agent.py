"""Model-free regression tests for refusal handling."""

from types import SimpleNamespace

import pytest

from teleagent_rag.agents.verification_agent import VerificationAgent


@pytest.mark.parametrize("answer", [
    "T304 is always 500 ms. I do not have enough information about other timers.",
    "I do not have enough information about other timers. T304 is always 500 ms.",
    "T304 is always 500 ms; I do not have enough information about other timers.",
    "I do not have enough information about other timers; T304 is always 500 ms.",
])
def test_refusal_does_not_bypass_factual_claims(answer):
    verifier = VerificationAgent()
    result = verifier.verify(answer, [{"text": "T304 is configurable."}], threshold=0.55)
    assert not result["is_faithful"]
    assert result["needs_retrieval"]
    assert not result["refused"]
    assert result["num_claims"] == 1


def test_pure_refusal_is_not_penalized():
    result = VerificationAgent().verify("I do not have enough information.", [])
    assert result["is_faithful"]
    assert result["refused"]
    assert result["num_claims"] == 0


def test_supported_claim_alongside_refusal_is_verified():
    evidence = "T304 is configurable."
    result = VerificationAgent().verify(
        evidence + " I cannot answer the other question.", [{"text": evidence}],
        threshold=0.55,
    )
    assert result["is_faithful"]
    assert not result["refused"]
    assert result["grounded_claims"] == result["num_claims"] == 1


def test_refusal_phrase_in_technical_claim_is_not_a_refusal():
    result = VerificationAgent().verify(
        "The UE cannot answer paging when it is disconnected.", []
    )
    assert not result["is_faithful"]
    assert not result["refused"]

def test_short_factual_claim_is_not_hidden_by_refusal():
    result = VerificationAgent().verify(
        "T304=500ms. I cannot answer.", [], threshold=0.55
    )
    assert not result["is_faithful"]
    assert not result["refused"]
    assert result["num_claims"] == 1


def test_nli_checks_technical_claim_containing_refusal_words():
    seen = []

    def predict(pairs, **kwargs):
        seen.extend(pairs)
        return [[0.0, 0.0, 1.0] for _ in pairs]

    verifier = VerificationAgent()
    verifier.mode = "nli"
    verifier.nli_labels = {0: "supported", 1: "neutral", 2: "contradicted"}
    verifier.nli = SimpleNamespace(predict=predict)
    claim = "The UE cannot answer paging when disconnected."
    result = verifier.verify(claim + " I cannot answer the other question.",
                             [{"text": "A contrasting illustrative premise."}])
    assert len(seen) == 1 and seen[0][1] == claim
    assert not result["refused"]
    assert result["has_contradiction"]
