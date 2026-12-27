"""Model-free regression tests for claim verification."""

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


@pytest.mark.parametrize(
    ("section", "extra_verdict", "budget", "rechecked", "supported"),
    [
        ("8.4.1.3", (0, 1, 0), 4, True, True),
        ("8.4.1.3", (0, 0, 1), 4, True, False),
        ("8.4.1.4", (0, 1, 0), 4, False, False),
        ("8.4.1.3", (0, 1, 0), 3, False, False),
    ],
)
def test_nli_rechecks_conflicting_votes_on_overlapping_excerpts(
    section, extra_verdict, budget, rechecked, supported,
):
    shared = (
        "SCI format 2-C is used only for unicast. The parameters in this format "
        "include a HARQ process number, an eight-bit Source ID, a sixteen-bit "
        "Destination ID, and a CSI request indicator."
    )
    extra = "SCI format 2-C carries inter-UE coordination information."
    chunks = [
        {"doc": "ts_138212_rel17", "section_id": "8.4.1.3", "text": shared},
        {"doc": "ts_138212_rel17", "section_id": section, "text": f"{extra} {shared}"},
    ]
    calls = []

    def predict(pairs, **kwargs):
        calls.append(pairs)
        if len(calls) == 1:
            return [(1, 0, 0), (0, 0, 1)]
        return [(1, 0, 0), extra_verdict]

    verifier = VerificationAgent(pair_budget=budget)
    verifier.mode = "nli"
    verifier.nli_labels = {0: "supported", 1: "neutral", 2: "contradicted"}
    verifier.nli = SimpleNamespace(predict=predict)
    claim = "The Destination ID in SCI format 2-C has 16 bits."
    result = verifier.verify(claim, chunks)

    assert len(calls) == 1 + rechecked
    if rechecked:
        assert calls[1] == [(shared, claim), (extra, claim)]
    assert result["is_faithful"] is supported
    assert result["has_contradiction"] is not supported
    detail = result["claim_details"][0]
    assert detail["conflicting_sources"] is not supported
    check = detail["checks"][1]
    assert ("overlap_recheck" in check) is supported
    if supported:
        assert check["overlap_recheck"]["original_status"] == "contradicted"
        assert check["overlap_recheck"]["supporting_source"] == 1
