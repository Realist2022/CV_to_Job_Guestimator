"""A retry against vLLM must not echo `tool_calls: []` back to the server.

vLLM's Llama 3 chat template raises "This model only supports single
tool-calls at once!" for an assistant message whose tool_calls is not
exactly one call. Instructor's retry echoes the previous reply, tool_calls
and all, so before the fix every retry 400'd and fell back to Gemini.
"""

import json

import httpx
import openai
from pydantic import BaseModel, field_validator

import src.services.llm_client as llm_client
from src.services.llm_client import InstructorClient


class Answer(BaseModel):
    value: int

    @field_validator("value")
    @classmethod
    def _positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("value must be positive")
        return v


def _reply(content: str) -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "cv-guestimator",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, "tool_calls": []},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_retry_does_not_send_empty_tool_calls(monkeypatch):
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        for message in body["messages"]:
            if "tool_calls" in message and len(message["tool_calls"]) != 1:
                return httpx.Response(
                    400,
                    json={"error": {"message": "This model only supports single tool-calls at once!"}},
                )
        content = '{"value": -1}' if len(requests) == 1 else '{"value": 3}'
        return httpx.Response(200, json=_reply(content))

    real_openai = openai.OpenAI

    def fake_openai(**kwargs):
        return real_openai(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)

    monkeypatch.setattr(llm_client, "OpenAI", fake_openai)
    client = InstructorClient(model="cv-guestimator", base_url="http://vllm.test/v1", api_key="k")

    result = client.complete("sys", "user", Answer, max_retries=2)

    assert result.value == 3
    assert len(requests) == 2
    assert client.last_attempts == 2
