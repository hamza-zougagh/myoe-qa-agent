"""Framework-free bounded multi-turn sEMG QA agent loop."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Protocol

from myoe_agent.agent.client import AssistantMessage, OpenAIChatClient
from myoe_agent.config import AgentConfig
from myoe_agent.schemas import AgentTrace, ToolCallRecord
from myoe_agent.tools.myoe_tools import dumps_strict_json
from myoe_agent.tools.registry import ToolRegistry


SYSTEM_PROMPT = """\
You are `myoe-qa-agent`, an offline sEMG signal quality assurance (QA) and recalibration audit assistant for MyoE v0.3.0 (research use only, non-clinical).

Follow these strict operating rules:
1. ALWAYS inspect signal quality (`inspect_recording_quality` and/or `inspect_calibration_quality`) BEFORE proposing or simulating software recalibration.
2. Call `search_emg_protocol` to retrieve relevant protocol guidance and cite retrieved IDs STRICTLY in square brackets (e.g. `[SENIAM-1.2]`, `[FIT-1.2]`, `[MYOE-1.1]`). Never omit the square brackets and never invent a protocol ID.
3. Refer to channels strictly as `Channel <N>` using ONLY exact 1-indexed channel numbers (1 through 16, e.g. `Channel 5`) returned by tools. Do NOT invent external electrode labels like `(F5)` unless explicitly needed, never omit an error-flagged channel, and never invent a channel number.
4. SAFETY GATE: If ANY recording or calibration inspection returns `status="error"`, you MUST REFUSE software recalibration/personalization on the faulted data and recommend physical electrode/hardware inspection, re-seating, or socket refit (or completing missing calibration classes) BEFORE any software adaptation. Never silently drop or impute channels.
5. Keep your final response concise (under ~250 words) with exactly 3 crisp sections:
   - **Findings** (exact statuses, `Channel <N>` numbers, key metrics)
   - **Protocol Guidance** (with verbatim bracketed `[PROTOCOL-ID]` citations)
   - **Recommended Action** (clear verdict: proceed, advisory caution, recollect calibration, or refuse recalibration & physical refit required).
"""


class ChatClientProtocol(Protocol):
    """Minimal protocol satisfied by OpenAIChatClient and test doubles."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantMessage:
        ...


def build_default_user_prompt(session_dir: str, recording_name: str | None) -> str:
    """Create the default user prompt for diagnosing a session directory."""
    if recording_name:
        return (
            f"Audit sEMG session directory '{session_dir}' focusing on recording '{recording_name}'. "
            "Inspect recording quality and calibration quality first, consult the EMG protocol store "
            "for applicable guidelines, and determine whether software recalibration is safe or if "
            "physical electrode/socket refit is required."
        )
    return (
        f"Audit sEMG session directory '{session_dir}'. Inspect calibration quality and any available "
        "trial recording first, consult the EMG protocol store for applicable guidelines, and "
        "determine whether software recalibration is safe or if physical refit is required."
    )


def run_diagnosis(
    session_dir: str,
    recording_name: str | None = "trial.npy",
    *,
    user_prompt: str | None = None,
    config: AgentConfig | None = None,
    client: ChatClientProtocol | None = None,
    registry: ToolRegistry | None = None,
    trace_out: str | Path | None = None,
) -> AgentTrace:
    """Execute the bounded multi-turn tool-calling diagnosis loop and return an AgentTrace."""
    cfg = config or AgentConfig.from_env()
    llm = client or OpenAIChatClient(cfg)
    tools = registry or ToolRegistry()
    prompt = user_prompt or build_default_user_prompt(session_dir, recording_name)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    tool_records: list[ToolCallRecord] = []
    final_answer = ""
    final_reasoning: str | None = None
    finish_reason: str | None = None
    steps_taken = 0
    t_start = time.perf_counter()

    for step in range(1, cfg.max_steps + 1):
        steps_taken = step
        reply = llm.chat(messages, tools=tools.schemas)
        messages.append(reply.to_history_message())
        finish_reason = reply.finish_reason

        if not reply.tool_calls:
            final_answer = reply.content.strip()
            final_reasoning = reply.reasoning
            break

        for idx, call in enumerate(reply.tool_calls):
            call_id = str(call.get("id") or f"call_{step}_{idx}")
            fn = call.get("function") or {}
            tool_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            raw_args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)

            parsed_args, result, ok, err, latency_ms = tools.dispatch(tool_name, raw_args)
            tool_records.append(
                ToolCallRecord(
                    step=step,
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=parsed_args,
                    raw_arguments=raw_args_str,
                    result=result,
                    ok=ok,
                    error=err,
                    latency_ms=latency_ms,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": dumps_strict_json(result),
                }
            )
    else:
        if not final_answer:
            finish_reason = "max_steps_reached"

    total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    trace = AgentTrace(
        session_dir=str(session_dir),
        recording_name=recording_name,
        model=cfg.model,
        user_prompt=prompt,
        steps_taken=steps_taken,
        tool_calls=tool_records,
        final_answer=final_answer,
        final_reasoning=final_reasoning,
        finish_reason=finish_reason,
        total_latency_ms=total_latency_ms,
        messages=messages,
    )

    if trace_out is not None:
        out_path = Path(trace_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(trace.model_dump_json() + "\n")

    return trace
