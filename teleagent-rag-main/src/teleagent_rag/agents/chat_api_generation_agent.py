"""Hosted generation through the OpenAI Chat Completions API."""

import os

import httpx

from .generation_agent import GenerationAgent


class ChatAPIGenerationAgent(GenerationAgent):
    def __init__(self, *, model_name, base_url, api_key_env, instruction_role="developer",
                 reasoning_effort=None, temperature=None):
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Set {api_key_env} in the environment to use hosted generation")
        url = httpx.URL(base_url)
        if url.scheme != "https" or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("The hosted generation base URL must be HTTPS without credentials, query, or fragment")
        if instruction_role not in {"developer", "system"}:
            raise ValueError("The hosted instruction role must be developer or system")

        self.model_name = model_name
        self.device = "api"
        self.precision = "provider-managed"
        self.instruction_role = instruction_role
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self._client = httpx.Client(
            base_url=url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
        )

    def complete(self, system, user, max_new_tokens, *,
                 repetition_penalty=1.0, assistant_prefix="", stop_at="", allowed_token_ids=None):
        """Request text using the prompt shared with the local model."""
        # The local repetition penalty has no direct equivalent in this API.
        if assistant_prefix or stop_at or allowed_token_ids is not None:
            raise ValueError("Hosted generation requires complete chat turns and standard text decoding")
        body = {
            "model": self.model_name,
            "messages": [
                {"role": self.instruction_role, "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": max_new_tokens,
        }
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            body["temperature"] = self.temperature

        try:
            response = self._client.post("chat/completions", json=body)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            request_id = exc.response.headers.get("x-request-id")
            detail = f" (request {request_id})" if request_id else ""
            raise RuntimeError(f"Hosted generation returned HTTP {exc.response.status_code}{detail}") from None
        except httpx.RequestError as exc:
            raise RuntimeError(f"Hosted generation request failed ({type(exc).__name__})") from None

        try:
            message = response.json()["choices"][0]["message"]
            text = message.get("content") or message.get("refusal")
        except (ValueError, IndexError, KeyError, TypeError, AttributeError):
            raise RuntimeError("Hosted generation returned an invalid chat completion") from None
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Hosted generation returned no answer text")
        return text.strip()

    def _complete_follow_up(self, system: str, user: str) -> str:
        return self.complete(system, user, max_new_tokens=40)

    def complete_choice(self, system: str, user: str, option_count: int) -> str:
        raise ValueError("Tokenizer-constrained choice scoring requires the local generation backend")
