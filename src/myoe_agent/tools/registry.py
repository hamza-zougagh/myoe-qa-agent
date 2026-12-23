"""OpenAI-format tool schemas and safe argument-validated dispatcher."""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from myoe_agent.tools import myoe_tools


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_recording_quality",
            "description": (
                "Inspect a single 5-second, 16-channel sEMG recording (.npy) using MyoE's "
                "diagnostic quality checks. Returns status ('ok', 'warning', 'error'), "
                "1-indexed flagged_channels (1..16), issues, and compact channel metrics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_dir": {
                        "type": "string",
                        "description": "Path to the session directory.",
                    },
                    "recording_name": {
                        "type": "string",
                        "description": "Recording filename inside session_dir, e.g. 'trial.npy'.",
                    },
                },
                "required": ["session_dir", "recording_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_calibration_quality",
            "description": (
                "Inspect all labeled calibration recordings in session_dir/calibration/manifest.json "
                "using myoe.assess_calibration_quality. Reports per-recording statuses, missing or "
                "imbalanced gesture classes, flagged 1-indexed channels, and embedding cosine margin."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_dir": {
                        "type": "string",
                        "description": "Path to the session directory.",
                    },
                    "model_name": {
                        "type": ["string", "null"],
                        "description": "Optional .npz model filename inside session_dir (defaults to 'model.npz' if present).",
                    },
                },
                "required": ["session_dir"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_streaming_replay",
            "description": (
                "Replay a 16-channel recording through MyoE's causal StreamingSession using a saved "
                ".npz model. Returns abstention_rate, coverage, mean_max_prob, flip_rate, "
                "majority_label, and per-window quality flags."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_dir": {
                        "type": "string",
                        "description": "Path to the session directory.",
                    },
                    "recording_name": {
                        "type": "string",
                        "description": "Recording filename inside session_dir, e.g. 'trial.npy'.",
                    },
                    "model_name": {
                        "type": "string",
                        "description": "Saved .npz model filename inside session_dir (default 'model.npz').",
                    },
                    "alpha": {
                        "type": "number",
                        "description": "Logit EMA smoothing_alpha in (0, 1] (default 0.5).",
                    },
                    "min_confidence": {
                        "type": "number",
                        "description": "Minimum max-probability confidence threshold in [0, 1] (default 0.45).",
                    },
                    "min_dwell": {
                        "type": "integer",
                        "description": "Minimum consecutive windows before switching labels (>= 1, default 1).",
                    },
                },
                "required": ["session_dir", "recording_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_personalization",
            "description": (
                "Safety-gated in-memory simulation of MyoE personalization on the session's "
                "calibration recordings. Automatically REFUSES if any calibration recording has "
                "status='error' or missing gesture classes. Does not overwrite files on disk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_dir": {
                        "type": "string",
                        "description": "Path to the session directory.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["fast", "standard"],
                        "description": "Personalization mode: 'fast' (1,000 updates) or 'standard' (2,000 updates).",
                    },
                    "num_threads": {
                        "type": "integer",
                        "description": "CPU thread count for PyTorch adaptation (default 2).",
                    },
                },
                "required": ["session_dir"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_emg_protocol",
            "description": (
                "Search the curated local EMG fitting and MyoE signal-QA protocol guidelines "
                "using BM25. Returns ranked passages with exact bracketed IDs (e.g. SENIAM-1.2, MYOE-1.1) "
                "that must be cited verbatim."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short search query describing the signal fault, calibration issue, or protocol topic.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top protocol passages to return (default 3).",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


class ToolRegistry:
    """Safe dispatcher for MyoE diagnostic tools."""

    def __init__(self, handlers: dict[str, Callable[..., dict[str, Any]]] | None = None) -> None:
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = handlers or {
            "inspect_recording_quality": myoe_tools.inspect_recording_quality,
            "inspect_calibration_quality": myoe_tools.inspect_calibration_quality,
            "audit_streaming_replay": myoe_tools.audit_streaming_replay,
            "simulate_personalization": myoe_tools.simulate_personalization,
            "search_emg_protocol": myoe_tools.search_emg_protocol,
        }

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def dispatch(
        self,
        tool_name: str,
        raw_arguments: str | dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None, float]:
        """Execute a tool call safely.

        Returns:
            (parsed_args, result_dict, ok, error_message, latency_ms)
        """
        t0 = time.perf_counter()

        if tool_name not in self._handlers:
            err = f"Unknown tool: {tool_name}"
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {}, {"error": err}, False, err, latency_ms

        parsed_args: dict[str, Any] = {}
        if isinstance(raw_arguments, dict):
            parsed_args = raw_arguments
        elif raw_arguments is None or (isinstance(raw_arguments, str) and not raw_arguments.strip()):
            parsed_args = {}
        elif isinstance(raw_arguments, str):
            try:
                loaded = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                err = f"Invalid JSON arguments for {tool_name}: {exc.msg}"
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {}, {"error": err}, False, err, latency_ms
            if not isinstance(loaded, dict):
                err = f"Tool arguments for {tool_name} must be a JSON object"
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {}, {"error": err}, False, err, latency_ms
            parsed_args = loaded
        else:
            err = f"Unsupported arguments type for {tool_name}: {type(raw_arguments).__name__}"
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {}, {"error": err}, False, err, latency_ms

        try:
            raw_result = self._handlers[tool_name](**parsed_args)
            sanitized = myoe_tools.sanitize_for_json(raw_result)
            # Validate strict JSON serializability before returning
            myoe_tools.dumps_strict_json(sanitized)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return parsed_args, sanitized, True, None, latency_ms
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return parsed_args, {"error": err}, False, err, latency_ms
