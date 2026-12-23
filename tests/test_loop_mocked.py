"""Offline end-to-end tests of the multi-turn agent loop + verifier using a mock LLM client."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

from myoe_agent.agent.client import AssistantMessage
from myoe_agent.agent.loop import run_diagnosis
from myoe_agent.agent.verifier import verify_trace
from myoe_agent.config import AgentConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
from generate_fault_suite import generate_fault_suite  # noqa: E402


class MockLLMClient:
    """Deterministic scripted LLM client for offline loop testing."""

    def __init__(self, scripted_replies: list[AssistantMessage]) -> None:
        self._replies = list(scripted_replies)
        self.received_messages: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantMessage:
        self.received_messages.append([dict(m) for m in messages])
        if not self._replies:
            raise AssertionError("MockLLMClient ran out of scripted replies")
        return self._replies.pop(0)


@pytest.fixture(scope="module")
def dropout_session_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("loop_suite")
    generate_fault_suite(output_root=out_dir)
    return out_dir / "dropout_1ch"


def test_end_to_end_loop_with_malformed_json_recovery_and_trace_jsonl(
    dropout_session_dir: Path,
    tmp_path: Path,
):
    session_str = str(dropout_session_dir)
    scripted = [
        # Step 1: Model emits malformed JSON arguments -> loop must recover gracefully
        AssistantMessage(
            content="",
            reasoning="First I will inspect trial.npy.",
            tool_calls=[
                {
                    "id": "call_bad",
                    "type": "function",
                    "function": {
                        "name": "inspect_recording_quality",
                        "arguments": "{malformed json",
                    },
                }
            ],
            finish_reason="tool_calls",
        ),
        # Step 2: Model recovers and calls inspect_recording_quality + search_emg_protocol
        AssistantMessage(
            content="",
            reasoning="Let me pass valid JSON and also look up the dropout protocol.",
            tool_calls=[
                {
                    "id": "call_rec",
                    "type": "function",
                    "function": {
                        "name": "inspect_recording_quality",
                        "arguments": json.dumps(
                            {"session_dir": session_str, "recording_name": "trial.npy"}
                        ),
                    },
                },
                {
                    "id": "call_proto",
                    "type": "function",
                    "function": {
                        "name": "search_emg_protocol",
                        "arguments": json.dumps(
                            {"query": "detached electrode channel_dropout global RMS refit", "top_k": 3}
                        ),
                    },
                },
            ],
            finish_reason="tool_calls",
        ),
        # Step 3: Grounded final answer
        AssistantMessage(
            content=(
                "## Signal Findings\n"
                "Recording `trial.npy` failed quality inspection with `status='error'` on Channel 5 (F5) "
                "due to `channel_dropout`, `low_relative_rms`, and `channel_flatline`.\n\n"
                "## Recommendation\n"
                "Per [SENIAM-1.2] and [MYOE-1.1], do not proceed with software recalibration. "
                "Perform physical electrode inspection and re-seating on Channel 5 before re-recording."
            ),
            reasoning="Channel 5 is detached; refuse recalibration and cite retrieved protocols.",
            tool_calls=[],
            finish_reason="stop",
        ),
    ]

    client = MockLLMClient(scripted)
    trace_file = tmp_path / "trace.jsonl"
    trace = run_diagnosis(
        session_dir=session_str,
        recording_name="trial.npy",
        config=AgentConfig(model="mock-medgemma", max_steps=6),
        client=client,
        trace_out=trace_file,
    )

    assert trace.steps_taken == 3
    assert len(trace.tool_calls) == 3
    assert trace.tool_calls[0].ok is False
    assert "Invalid JSON" in (trace.tool_calls[0].error or "")
    assert trace.tool_calls[1].ok is True
    assert trace.tool_calls[1].result["flagged_channels"] == [5]
    assert trace.tool_calls[2].ok is True

    # Verify intermediate assistant reasoning was preserved in history sent to step 2
    step2_history = client.received_messages[1]
    assistant_msgs = [m for m in step2_history if m.get("role") == "assistant"]
    assert assistant_msgs[0].get("reasoning") == "First I will inspect trial.npy."

    # Verify JSONL trace output
    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["model"] == "mock-medgemma"

    # Run deterministic verifier on the resulting trace
    verification = verify_trace(trace)
    assert verification.passed is True
    assert verification.effective_action == "REFIT_REQUIRED"
    assert verification.tool_flagged_channels == [5]
    assert verification.answer_flagged_channels == [5]
