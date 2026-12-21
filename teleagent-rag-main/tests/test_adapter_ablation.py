"""Controlled adapter x RAG tests without downloading any weights."""
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from teleagent_rag.evaluation.adapter_ablation import (
    ARMS, context_hash, evaluate, load_items, prepare_context, summarize,
    validate_contexts,
)
from teleagent_rag.evaluation.paired import read_cases, sample_questions


def test_manifest_matches_original_paired_sample():
    cases = load_items(Path("data/evaluation/qlora_mcq_cases.json"),
                       Path("data/TeleQnA/extracted/teleqna_parsed.json"))
    scope = {r["id"]: r for r in read_cases("scope.csv")}
    expected = sample_questions(scope)
    assert len(cases) == len(expected) == 58
    assert sum(r["random_50"] for r in cases) == 50
    assert sum(bool(r.get("reference")) for r in cases) == 11
    for i, (actual, item) in enumerate(zip(cases, expected)):
        assert all(actual[key] == item[key] for key in
                   ("id", "question", "options", "gold", "category"))
        assert actual["random_50"] == (i < 50)
        assert actual.get("reference") == scope.get(item["id"])


def test_prepare_context_broadens_once_and_preserves_evidence():
    calls = []
    def retrieve(query, **kwargs):
        calls.append((query, kwargs))
        return [dict(chunk_id="found" if kwargs.get("broaden") else "noise",
                     doc="spec", section_id="1", text="T304 timer expiration")]
    retriever = SimpleNamespace(retrieve=retrieve, max_relevance=lambda chunks, default: .2)
    parser = SimpleNamespace(parse=lambda q: {"search_query": "expanded"})
    item = dict(id="q", question="What is T304?", reference={"anchor": "T304 timer"})
    row = prepare_context(item, retriever, parser, k=5, gate=.5, variant="hybrid_full")
    assert len(calls) == 2
    assert calls[0][0] == calls[1][0] == "expanded"
    assert calls[0][1]["keyword_query"] == calls[1][1]["keyword_query"] == item["question"]
    assert calls[1][1]["broaden"] is True
    assert row["retrieved_ids"] == ["found"]
    assert row["broadened"] and row["anchor_topk"] and row["anchor_prompt"]
    assert row["context_sha256"] == context_hash(row["context"])


class FakeModel:
    peft_config = {"default": object()}
    enabled = True

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True


def case(id):
    return dict(id=id, question=f"Question {id}?", options=["yes", "no"],
                gold=1, category="test", random_50=True)


def frozen(item):
    context = "exact retrieved excerpt"
    return dict(id=item["id"], context=context, context_sha256=context_hash(context))


def test_four_arms_same_prompt_and_rotating_order():
    model = FakeModel()
    calls = []
    def complete(system, prompt, max_new_tokens):
        assert max_new_tokens == 8
        with_rag = "exact retrieved excerpt" in prompt
        calls.append((model.enabled, with_rag, prompt, system))
        return "1" if model.enabled or with_rag else "2"
    items = [case("one"), case("two")]
    ticks = count()
    rows = evaluate(items, list(map(frozen, items)), SimpleNamespace(model=model, complete=complete),
                    warmup=1, clock=lambda: next(ticks) * .1)
    conditions = list(ARMS.values())
    assert [x[:2] for x in calls] == conditions * 2 + conditions[1:] + conditions[:1]
    assert calls[4][2:] == calls[5][2:]
    assert calls[6][2:] == calls[7][2:]
    assert model.enabled
    assert len(rows) == 2
    summary = summarize(rows)
    assert summary["base_closed"]["accuracy"] == 0
    assert summary["adapter_closed"]["accuracy"] == 1
    assert summary["base_rag"]["accuracy"] == 1
    assert summary["adapter_rag"]["accuracy"] == 1
    assert summary["effects"]["adapter_effect_closed"]["wins"] == 2
    assert summary["effects"]["adapter_effect_closed"]["accuracy_delta_pp"] == 100
    assert summary["interaction_pp"] == -100
    assert summary["base_closed"]["p50_s"] == .1


def test_reject_changed_context_and_missing_adapter():
    item = case("one")
    context = frozen(item)
    with pytest.raises(ValueError, match="Context hash mismatch"):
        validate_contexts([item], [dict(context, context="different")])
    with pytest.raises(ValueError, match="in order"):
        validate_contexts([item], [dict(context, id="other")])
    with pytest.raises(RuntimeError, match="PEFT adapter"):
        evaluate([item], [context], SimpleNamespace(model=object()))


def test_adapter_is_restored_even_on_inference_error():
    model = FakeModel()
    def fail(*args, **kwargs):
        assert not model.enabled
        raise RuntimeError("test failure")
    item = case("one")
    with pytest.raises(RuntimeError, match="test failure"):
        evaluate([item], [frozen(item)], SimpleNamespace(model=model, complete=fail), warmup=0)
    assert model.enabled


def test_constrained_mode_same_protocol_across_four_arms():
    from teleagent_rag.evaluation.paired import answer
    model = FakeModel()
    calls = []

    def complete_choice(system, prompt, option_count):
        calls.append((model.enabled, "exact retrieved excerpt" in prompt, option_count))
        return "2" if not model.enabled else "1"

    agent = SimpleNamespace(model=model, complete_choice=complete_choice)
    item = case("one")
    rows = evaluate([item], [frozen(item)], agent, warmup=0, answer_mode="constrained")
    assert calls == [(adapter, rag, 2) for adapter, rag in ARMS.values()]
    assert [rows[0]["arms"][arm]["prediction"] for arm in ARMS] == [2, 1, 2, 1]
    assert model.enabled

    agent.complete_choice = lambda *args: "1 and 2"
    with pytest.raises(RuntimeError, match="invalid option"):
        answer(agent, item, mode="constrained")


def test_choice_generation_restricts_single_token_to_option_numbers():
    import torch
    from teleagent_rag.agents.generation_agent import GenerationAgent

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0

        def encode(self, digit, add_special_tokens=False):
            return [int(digit) + 10]

        def decode(self, tokens, **kwargs):
            return str(int(tokens[0]) - 10)

        def __call__(self, text, **kwargs):
            assert text.endswith("Option ")
            return Inputs(input_ids=torch.tensor([[1, 2, 3]]))

    def generate(**kwargs):
        assert kwargs["max_new_tokens"] == 1
        assert kwargs["do_sample"] is False
        allowed = kwargs["prefix_allowed_tokens_fn"](0, kwargs["input_ids"][0])
        assert allowed == [11, 12, 13]
        return torch.tensor([[1, 2, 3, 12]])

    agent = GenerationAgent.__new__(GenerationAgent)
    agent.tokenizer = Tokenizer()
    agent.model = SimpleNamespace(device="cpu", generate=generate)
    agent._eot_ids = [0]
    assert agent.complete_choice("system", "question", 3) == "2"
    with pytest.raises(ValueError, match="1 to 9"):
        agent.complete_choice("system", "question", 10)
    agent.tokenizer.encode = lambda *args, **kwargs: [11, 12]
    with pytest.raises(ValueError, match="single unambiguous"):
        agent.complete_choice("system", "question", 3)
