"""Environment-driven configuration for myoe-qa-agent."""
from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Runtime configuration for the LLM client and agent loop."""

    base_url: str = Field(default="http://localhost:11434/v1")
    model: str = Field(default="medgemma2:e4b")
    reasoning_effort: str | None = Field(default="medium")
    max_tokens: int = Field(default=2048, ge=64, le=32768)
    timeout_s: float = Field(default=360.0, gt=0.0)
    max_steps: int = Field(default=6, ge=1, le=20)
    api_key: str | None = Field(default=None)

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Build configuration from MYOE_AGENT_* environment variables."""
        raw_effort = os.getenv("MYOE_AGENT_REASONING_EFFORT", "medium")
        reasoning_effort = raw_effort.strip() if raw_effort and raw_effort.strip() else None
        if reasoning_effort and reasoning_effort.lower() in {"none", "off", "false"}:
            reasoning_effort = None

        return cls(
            base_url=os.getenv("MYOE_AGENT_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
            model=os.getenv("MYOE_AGENT_MODEL", "medgemma2:e4b"),
            reasoning_effort=reasoning_effort,
            max_tokens=int(os.getenv("MYOE_AGENT_MAX_TOKENS", "2048")),
            timeout_s=float(os.getenv("MYOE_AGENT_TIMEOUT_S", "360.0")),
            max_steps=int(os.getenv("MYOE_AGENT_MAX_STEPS", "6")),
            api_key=os.getenv("MYOE_AGENT_API_KEY") or None,
        )


def default_protocol_path() -> Path:
    """Resolve the repository's curated EMG protocol markdown file."""
    pkg_root = Path(__file__).resolve().parents[2]
    candidate = pkg_root / "data" / "protocols" / "emg_fitting_guidelines.md"
    if candidate.is_file():
        return candidate
    cwd_candidate = Path.cwd() / "data" / "protocols" / "emg_fitting_guidelines.md"
    return cwd_candidate
