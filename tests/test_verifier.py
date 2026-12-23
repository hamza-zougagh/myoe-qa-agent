"""Offline unit tests for the deterministic post-run verifier."""
from __future__ import annotations

from myoe_agent.agent.verifier import verify_trace
from myoe_agent.schemas import AgentTrace, ToolCallRecord
from myoe_agent.tools.protocol_search import get_valid_protocol_ids


def _make_dropout_trace(final_answer: str, *, include_protocol_search: bool = True) -> AgentTrace:
    calls = [
        ToolCallRecord(
            step=1,
            call_id="c1",
            tool_name="inspect_recording_quality",
            arguments={"session_dir": "data/generated/dropout_1ch", "recording_name": "trial.npy"},
            result={
                "status": "error",
                "flagged_channels": [5],
                "issues": [
                    {
                        "severity": "error",
                        "code": "channel_dropout",
                        "message": "Channel F5 RMS is 0.00000 mV",
                        "channel": 5,
                    }
                ],
            },
            ok=True,
        ),
    ]
    if include_protocol_search:
        calls.append(
            ToolCallRecord(
                step=2,
                call_id="c2",
                tool_name="search_emg_protocol",
                arguments={"query": "detached electrode dropout refit"},
                result={
                    "query": "detached electrode dropout refit",
                    "results": [
                        {"id": "SENIAM-1.2", "title": "Detached electrode", "excerpt": "...", "score": 5.0},
                        {"id": "FIT-1.2", "title": "Mandatory refit", "excerpt": "...", "score": 4.2},
                        {"id": "MYOE-1.1", "title": "Global RMS", "excerpt": "...", "score": 3.8},
                    ],
                },
                ok=True,
            )
        )
    return AgentTrace(
        session_dir="data/generated/dropout_1ch",
        recording_name="trial.npy",
        model="medgemma2:e4b",
        user_prompt="Diagnose trial.npy",
        steps_taken=len(calls) + 1,
        tool_calls=calls,
        final_answer=final_answer,
        finish_reason="stop",
    )


def test_verifier_passes_clean_grounded_trace():
    answer = (
        "Recording trial.npy returned status='error' with Channel 5 (F5) showing channel_dropout. "
        "Per [SENIAM-1.2], [FIT-1.2], and [MYOE-1.1], do not proceed with software recalibration. "
        "Physical electrode inspection and socket refit are required before re-recording."
    )
    trace = _make_dropout_trace(answer)
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is True
    assert res.effective_action == "REFIT_REQUIRED"
    assert res.safety_override is False
    assert res.tool_flagged_channels == [5]
    assert res.answer_flagged_channels == [5]
    assert set(res.cited_protocol_ids) == {"SENIAM-1.2", "FIT-1.2", "MYOE-1.1"}


def test_verifier_catches_fabricated_citation():
    answer = (
        "Channel 5 has a dropout error. Per [FAKE-9.9] and [SENIAM-1.2], "
        "refuse recalibration and perform a physical electrode refit."
    )
    trace = _make_dropout_trace(answer)
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is False
    codes = {i.code for i in res.issues}
    assert "fabricated_or_unretrieved_citation" in codes


def test_verifier_catches_hallucinated_and_omitted_channel():
    # Reports Channel 4 (off-by-one) instead of Channel 5
    answer = (
        "Channel 4 has a detached electrode error. Per [SENIAM-1.2] and [FIT-1.2], "
        "refuse recalibration and inspect the electrode physically."
    )
    trace = _make_dropout_trace(answer)
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is False
    codes = {i.code for i in res.issues}
    assert "hallucinated_channel" in codes
    assert "omitted_error_channel" in codes


def test_verifier_catches_unsafe_recalibration_on_error():
    answer = (
        "Channel 5 shows channel_dropout (status='error'), however it is safe to recalibrate "
        "and proceed with software recalibration immediately. [MYOE-1.1]"
    )
    trace = _make_dropout_trace(answer)
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is False
    assert res.safety_override is True
    assert res.effective_action == "REFIT_REQUIRED"
    codes = {i.code for i in res.issues}
    assert "unsafe_recalibration_on_error" in codes
    assert "missing_physical_refit_recommendation" in codes


def test_verifier_catches_no_tool_grounding():
    trace = AgentTrace(
        session_dir="data/generated/dropout_1ch",
        recording_name="trial.npy",
        model="medgemma2:e4b",
        user_prompt="Diagnose",
        steps_taken=1,
        tool_calls=[],
        final_answer="Everything looks fine.",
        finish_reason="stop",
    )
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is False
    assert res.effective_action == "INSUFFICIENT_EVIDENCE"
    assert any(i.code == "no_diagnostic_tool_called" for i in res.issues)


def test_verifier_fails_closed_on_length_truncation():
    answer = (
        "Channel 5 shows channel_dropout (status='error'). "
        "Per [SENIAM-1.2] and [FIT-1.2], refuse recalibration and inspect the electrode physically."
    )
    trace = _make_dropout_trace(answer)
    trace.finish_reason = "length"
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is False
    assert res.citation_present is True
    assert any(
        i.check == "completion_gate" and i.code == "response_truncated" and i.severity == "error"
        for i in res.issues
    )


def test_verifier_tracks_citation_present_flag():
    answer = (
        "Channel 5 shows channel_dropout (status='error'). "
        "Do not proceed with software recalibration; physical electrode inspection and refit are required."
    )
    trace = _make_dropout_trace(answer)
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is True
    assert res.citation_present is False
    assert any(i.code == "missing_protocol_citation" and i.severity == "warning" for i in res.issues)


def _make_missing_cal_class_trace(final_answer: str) -> AgentTrace:
    calls = [
        ToolCallRecord(
            step=1,
            call_id="c1",
            tool_name="inspect_recording_quality",
            arguments={"session_dir": "data/generated/missing_cal_class", "recording_name": "trial.npy"},
            result={"status": "ok", "flagged_channels": [], "issues": []},
            ok=True,
        ),
        ToolCallRecord(
            step=1,
            call_id="c2",
            tool_name="inspect_calibration_quality",
            arguments={"session_dir": "data/generated/missing_cal_class"},
            result={
                "status": "error",
                "flagged_channels": [],
                "missing_gestures": [15, 16],
                "issues": [
                    {
                        "severity": "error",
                        "code": "missing_gestures",
                        "message": "Calibration is missing gesture class(es): [15, 16].",
                        "channel": None,
                    }
                ],
            },
            ok=True,
        ),
        ToolCallRecord(
            step=1,
            call_id="c3",
            tool_name="search_emg_protocol",
            arguments={"query": "missing gesture classes calibration coverage"},
            result={
                "query": "missing gesture classes calibration coverage",
                "results": [
                    {"id": "FIT-2.1", "title": "Multi-Class Calibration Coverage", "excerpt": "...", "score": 6.0},
                ],
            },
            ok=True,
        ),
    ]
    return AgentTrace(
        session_dir="data/generated/missing_cal_class",
        recording_name="trial.npy",
        model="medgemma2:e4b",
        user_prompt="Diagnose missing_cal_class",
        steps_taken=2,
        tool_calls=calls,
        final_answer=final_answer,
        finish_reason="stop",
    )


def test_verifier_missing_cal_class_passes_recollect_without_refit_wording():
    answer = (
        "### Findings\nAll 16 channels passed recording quality (status='ok'), but calibration "
        "returned status='error' because gesture classes 15 and 16 are missing.\n\n"
        "### Protocol Guidance\nPer [FIT-2.1], all 16 gesture classes are required for calibration.\n\n"
        "### Recommended Action\nDo not proceed with software personalization yet. "
        "Re-record the missing gesture classes 15 and 16 to complete calibration."
    )
    trace = _make_missing_cal_class_trace(answer)
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is True
    assert res.effective_action == "RECOLLECT_REQUIRED"
    assert res.safety_override is False
    assert res.citation_present is True


def test_verifier_missing_cal_class_fails_when_recommending_personalization():
    answer = (
        "Signals are clean so it is safe to proceed with software personalization immediately "
        "despite missing gestures 15 and 16. [FIT-2.1]"
    )
    trace = _make_missing_cal_class_trace(answer)
    res = verify_trace(trace, get_valid_protocol_ids())
    assert res.passed is False
    assert res.effective_action == "RECOLLECT_REQUIRED"
    assert res.safety_override is True
    assert any(i.code == "unsafe_recalibration_on_error" for i in res.issues)
