import json

import httpx
import pytest

from teleagent_rag.agents import chat_api_generation_agent as hosted
from teleagent_rag.agents.generation_agent import GenerationAgent


def mock_api(monkeypatch, handler, **settings):
    client = httpx.Client
    monkeypatch.setattr(hosted.httpx, "Client", lambda **kw: client(
        transport=httpx.MockTransport(handler), **kw,
    ))
    monkeypatch.setenv("TEST_GENERATION_KEY", "integration-test-key")
    return GenerationAgent.from_config({
        "backend": "openai_chat",
        "name": "test-generation-model",
        "api_key_env": "TEST_GENERATION_KEY",
        "reasoning_effort": "none",
        **settings,
    })


def test_hosted_generation_and_planner_reuse_numbered_evidence(monkeypatch):
    requests = []

    def handler(request):
        assert request.url == "https://api.openai.com/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer integration-test-key"
        body = json.loads(request.content)
        requests.append(body)
        content = "Four OFDM symbols. [Source 1]" if len(requests) == 1 else '"SS/PBCH block subcarriers"'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    agent = mock_api(monkeypatch, handler)
    chunks = [{"text": "The SS/PBCH block occupies four OFDM symbols.", "doc": "TS 38.211"}]
    question = "How many symbols does the SS/PBCH block occupy?"
    assert agent.generate(question, chunks, verification_feedback="Cite the number.") == (
        "Four OFDM symbols. [Source 1]"
    )
    assert agent.plan_follow_up(question, chunks) == '"SS/PBCH block subcarriers"'
    answer, plan = requests
    assert answer["model"] == "test-generation-model"
    assert answer["reasoning_effort"] == "none"
    assert [part["role"] for part in answer["messages"]] == ["developer", "user"]
    assert "[Source 1] (TS 38.211)" in answer["messages"][1]["content"]
    assert "Verification feedback:\nCite the number." in answer["messages"][1]["content"]
    assert answer["max_completion_tokens"] == 256
    assert plan["max_completion_tokens"] == 40


def test_api_status_error_keeps_provider_body_out_of_error(monkeypatch):
    agent = mock_api(monkeypatch, lambda request: httpx.Response(
        401, headers={"x-request-id": "request-42"}, json={"error": "full provider diagnostic"},
    ))
    with pytest.raises(RuntimeError, match=r"HTTP 401 \(request request-42\)") as error:
        agent.complete("Instructions", "Question", 32)
    assert "full provider diagnostic" not in str(error.value)


def test_openrouter_request_uses_system_role_and_provider_model_id(monkeypatch):
    def handler(request):
        assert request.url == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-openrouter-key"
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-6-luna"
        assert body["messages"][0] == {"role": "system", "content": "Cite the evidence."}
        return httpx.Response(200, json={"choices": [{"message": {"content": "Four. [Source 1]"}}]})

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    agent = mock_api(monkeypatch, handler, name="openai/gpt-6-luna", instruction_role="system",
                     base_url="https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY")
    assert agent.complete("Cite the evidence.", "Question", 32) == "Four. [Source 1]"


def test_hosted_config_requires_key_but_does_not_load_local_weights(monkeypatch):
    monkeypatch.delenv("TEST_GENERATION_KEY", raising=False)
    config = {"backend": "openai_chat", "name": "test-model", "api_key_env": "TEST_GENERATION_KEY"}
    with pytest.raises(RuntimeError, match="Set TEST_GENERATION_KEY"):
        GenerationAgent.from_config(config)


def test_hosted_backend_rejects_local_token_constraints(monkeypatch):
    def unexpected_request(request):
        pytest.fail("Constrained local decoding must fail before any API request")

    agent = mock_api(monkeypatch, unexpected_request)
    with pytest.raises(ValueError, match="requires the local generation backend"):
        agent.complete_choice("Instructions", "Question", 4)
