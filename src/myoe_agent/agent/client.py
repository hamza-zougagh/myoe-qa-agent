"""Minimal httpx client for OpenAI-compatible /v1/chat/completions endpoints (e.g. Ollama)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

from myoe_agent.config import AgentConfig


@dataclass
class AssistantMessage:
    """Structured response from a single chat completion turn."""

    content: str = ""
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    raw_message: dict[str, Any] = field(default_factory=dict)

    def to_history_message(self) -> dict[str, Any]:
        """Build the assistant message dict to append back into conversation history."""
        if self.raw_message:
            msg = dict(self.raw_message)
            msg.setdefault("role", "assistant")
            return msg
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning is not None:
            msg["reasoning"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg


class OpenAIChatClient:
    """Minimal synchronous httpx client for local OpenAI-compatible servers."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig.from_env()

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantMessage:
        """Send one /chat/completions request and return a structured AssistantMessage."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            payload["tools"] = tools
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort

        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        with httpx.Client(timeout=self.config.timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]
        msg = choice.get("message") or {}
        return AssistantMessage(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning"),
            tool_calls=list(msg.get("tool_calls") or []),
            finish_reason=choice.get("finish_reason"),
            usage=data.get("usage"),
            raw_message=dict(msg),
        )
