"""CLI entrypoint for myoe-qa-agent (`myoe-agent diagnose ...`)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from myoe_agent.agent.loop import run_diagnosis
from myoe_agent.agent.verifier import verify_trace
from myoe_agent.config import AgentConfig
from myoe_agent.schemas import DiagnosisOutcome
from myoe_agent.tools import myoe_tools


def _summarize_tool_result(tool_name: str, ok: bool, result: dict[str, Any]) -> str:
    if not ok:
        return f"ERROR: {result.get('error', 'unknown')}"
    if tool_name == "inspect_recording_quality":
        return f"status={result.get('status')}, flagged={result.get('flagged_channels')}"
    if tool_name == "inspect_calibration_quality":
        return (
            f"status={result.get('status')}, flagged={result.get('flagged_channels')}, "
            f"missing={result.get('missing_gestures')}"
        )
    if tool_name == "audit_streaming_replay":
        return (
            f"cov={result.get('coverage')}, abs={result.get('abstention_rate')}, "
            f"flip={result.get('flip_rate')}, maj={result.get('majority_label')}"
        )
    if tool_name == "simulate_personalization":
        if result.get("refused"):
            return f"REFUSED ({result.get('reason')}), flagged={result.get('flagged_channels')}"
        return f"mode={result.get('mode')}, margin={result.get('mean_cosine_margin')}, {result.get('elapsed_s')}s"
    if tool_name == "search_emg_protocol":
        ids = [r.get("id") for r in (result.get("results") or [])]
        return f"hits={ids}"
    return "ok"


def _run_offline_verify_only(session_dir: str, recording_name: str) -> int:
    root = Path(session_dir)
    print(f"=== Offline Deterministic Audit (No LLM) ===")
    print(f"Session:   {root}")
    print(f"Recording: {recording_name}\n")

    statuses: list[str] = []
    has_hw_error = False
    has_missing_gestures = False
    if (root / recording_name).is_file():
        rec_res = myoe_tools.inspect_recording_quality(str(root), recording_name)
        statuses.append(rec_res["status"])
        if rec_res["status"] == "error":
            has_hw_error = True
        print(f"[Recording]   status={rec_res['status']}  flagged_channels={rec_res['flagged_channels']}")
        for iss in rec_res["issues"]:
            print(f"              - ({iss['severity']}) {iss['code']}: {iss['message']}")

    if (root / "calibration" / "manifest.json").is_file():
        cal_res = myoe_tools.inspect_calibration_quality(str(root))
        statuses.append(cal_res["status"])
        if cal_res.get("missing_gestures"):
            has_missing_gestures = True
        if any(i.get("severity") == "error" and i.get("code") != "missing_gestures" for i in cal_res.get("issues", [])):
            has_hw_error = True
        print(
            f"[Calibration] status={cal_res['status']}  flagged_channels={cal_res['flagged_channels']}  "
            f"missing_gestures={cal_res['missing_gestures']}  margin={cal_res['mean_cosine_margin']}"
        )

    if (root / recording_name).is_file() and (root / "model.npz").is_file():
        rep_res = myoe_tools.audit_streaming_replay(str(root), recording_name)
        print(
            f"[Replay]      coverage={rep_res['coverage']}  abstention={rep_res['abstention_rate']}  "
            f"mean_prob={rep_res['mean_max_prob']}  flip_rate={rep_res['flip_rate']}  "
            f"majority={rep_res['majority_label']}  flags={rep_res['window_quality_flags']}"
        )

    if has_hw_error:
        action = "REFIT_REQUIRED"
    elif has_missing_gestures or "error" in statuses:
        action = "RECOLLECT_REQUIRED"
    elif "warning" in statuses:
        action = "CAUTION_ADVISORY"
    elif statuses:
        action = "PROCEED_OK"
    else:
        action = "INSUFFICIENT_EVIDENCE"

    print(f"\nEffective Action: {action}")
    return 0


def _print_diagnosis_outcome(outcome: DiagnosisOutcome) -> None:
    trace = outcome.trace
    ver = outcome.verification

    print("=" * 72)
    print("MYOE-QA-AGENT DIAGNOSIS REPORT (Research Use Only - Non-Clinical)")
    print("=" * 72)
    print(f"Session:     {trace.session_dir}")
    print(f"Recording:   {trace.recording_name or '(auto)'}")
    print(f"Model:       {trace.model}")
    print(f"Steps:       {trace.steps_taken}  |  Finish: {trace.finish_reason}  |  Total Latency: {trace.total_latency_ms:.1f} ms")
    print("-" * 72)
    print("TOOL TRACE")
    print(f"{'Step':<5} {'Tool':<29} {'OK':<5} {'ms':>8}  Summary")
    print("-" * 72)
    if not trace.tool_calls:
        print("(no tool calls executed)")
    for rec in trace.tool_calls:
        summary = _summarize_tool_result(rec.tool_name, rec.ok, rec.result)
        print(f"{rec.step:<5} {rec.tool_name:<29} {str(rec.ok):<5} {rec.latency_ms:>8.1f}  {summary}")
    print("-" * 72)
    print("FINAL DIAGNOSIS")
    print(trace.final_answer or "(empty response)")
    print("-" * 72)
    badge = "PASS" if ver.passed else "FAIL"
    print(f"DETERMINISTIC VERIFIER: [{badge}]  |  Effective Action: {ver.effective_action}")
    if ver.safety_override:
        print("  ! SAFETY OVERRIDE TRIGGERED")
    print(f"  Tool Flagged Channels: {ver.tool_flagged_channels}  |  Answer Channels: {ver.answer_flagged_channels}")
    print(f"  Retrieved Protocols:   {ver.retrieved_protocol_ids}  |  Cited: {ver.cited_protocol_ids}")
    if ver.issues:
        print("  Verifier Findings:")
        for iss in ver.issues:
            print(f"    - [{iss.severity.upper()}] ({iss.check}/{iss.code}) {iss.message}")
    print("=" * 72)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myoe-agent",
        description="Local sEMG signal-QA and recalibration audit agent for MyoE v0.3.0.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    diag = sub.add_parser("diagnose", help="Audit an sEMG session directory.")
    diag.add_argument("session_dir", help="Path to the session directory.")
    diag.add_argument(
        "--recording",
        default="trial.npy",
        help="Target recording filename inside session_dir (default: trial.npy).",
    )
    diag.add_argument(
        "--trace-out",
        default=None,
        help="Optional path to append the full JSONL AgentTrace.",
    )
    diag.add_argument(
        "--no-llm-verify-only",
        action="store_true",
        help="Run deterministic MyoE inspections only without calling the local LLM.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "diagnose":
        if args.no_llm_verify_only:
            return _run_offline_verify_only(args.session_dir, args.recording)

        cfg = AgentConfig.from_env()
        trace = run_diagnosis(
            session_dir=args.session_dir,
            recording_name=args.recording,
            config=cfg,
            trace_out=args.trace_out,
        )
        verification = verify_trace(trace)
        outcome = DiagnosisOutcome(
            session_dir=args.session_dir,
            recording_name=args.recording,
            trace=trace,
            verification=verification,
        )
        _print_diagnosis_outcome(outcome)
        return 0 if verification.passed else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
