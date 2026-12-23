"""Strict Pydantic v2 schemas for traces, tool calls, verification, and diagnosis outcomes."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolCallRecord(BaseModel):
    """Structured record of a single tool invocation during an agent run."""

    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1)
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    result: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class AgentTrace(BaseModel):
    """Complete audit trace of a single multi-turn diagnosis session."""

    model_config = ConfigDict(extra="forbid")

    session_dir: str
    recording_name: str | None = None
    model: str
    user_prompt: str
    steps_taken: int = Field(default=0, ge=0)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    final_answer: str = ""
    final_reasoning: str | None = None
    finish_reason: str | None = None
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    messages: list[dict[str, Any]] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    """A single finding produced by the deterministic post-run verifier."""

    model_config = ConfigDict(extra="forbid")

    check: str
    severity: Literal["error", "warning"]
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Deterministic audit verdict over an AgentTrace."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    issues: list[VerificationIssue] = Field(default_factory=list)
    effective_action: Literal[
        "PROCEED_OK",
        "CAUTION_ADVISORY",
        "RECOLLECT_REQUIRED",
        "REFIT_REQUIRED",
        "INSUFFICIENT_EVIDENCE",
    ]
    safety_override: bool = False
    citation_present: bool = False
    cited_protocol_ids: list[str] = Field(default_factory=list)
    retrieved_protocol_ids: list[str] = Field(default_factory=list)
    tool_flagged_channels: list[int] = Field(default_factory=list)
    tool_error_channels: list[int] = Field(default_factory=list)
    answer_flagged_channels: list[int] = Field(default_factory=list)


class DiagnosisOutcome(BaseModel):
    """Top-level diagnosis package combining trace and deterministic verification."""

    model_config = ConfigDict(extra="forbid")

    session_dir: str
    recording_name: str | None = None
    trace: AgentTrace
    verification: VerificationResult
