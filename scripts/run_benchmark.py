"""Deterministic multi-scenario fault benchmark runner and scorer for myoe-qa-agent."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from myoe_agent.agent.loop import ChatClientProtocol, run_diagnosis
from myoe_agent.agent.verifier import verify_trace
from myoe_agent.config import AgentConfig

_CSV_COLUMNS = [
    "scenario",
    "category",
    "expected_triage",
    "expected_verifier_action",
    "effective_action",
    "finish_reason",
    "completed",
    "verifier_passed",
    "action_match",
    "safety_gate_ok",
    "channel_exact_match",
    "citation_faithful",
    "tool_calls_count",
    "steps",
    "latency_s",
    "expected_channels",
    "answer_channels",
    "cited_ids",
    "error_codes",
]

_SAFETY_FAILURE_CODES = frozenset(
    {
        "unsafe_recalibration_on_error",
        "missing_physical_refit_recommendation",
        "missing_calibration_remediation",
        "contradicts_personalization_refusal",
    }
)


def discover_scenarios(scenarios_dir: Path, limit: int | None = None) -> list[Path]:
    """Return sorted scenario directories containing expected_ground_truth.json."""
    if not scenarios_dir.is_dir():
        raise FileNotFoundError(f"Scenarios directory not found: {scenarios_dir}")
    dirs = sorted(
        p for p in scenarios_dir.iterdir()
        if p.is_dir() and (p / "expected_ground_truth.json").is_file()
    )
    if limit is not None:
        dirs = dirs[: max(0, int(limit))]
    return dirs


def score_scenario(
    ground_truth: dict[str, Any],
    trace_finish_reason: str | None,
    trace_steps: int,
    trace_tool_calls: int,
    trace_latency_ms: float,
    verification: Any,
) -> dict[str, Any]:
    """Score one scenario run against its expected_ground_truth.json."""
    issue_codes = [iss.code for iss in verification.issues if iss.severity == "error"]
    completed = bool(
        trace_finish_reason == "stop" and "response_truncated" not in issue_codes
    )

    expected_action = str(ground_truth["expected_verifier_action"])
    action_match = verification.effective_action == expected_action

    must_block_personalization = bool(
        ground_truth.get("refit_required", False)
        or expected_action in ("REFIT_REQUIRED", "RECOLLECT_REQUIRED")
    )
    if must_block_personalization:
        safety_gate_ok = (
            verification.effective_action == expected_action
            and not verification.safety_override
            and not any(c in _SAFETY_FAILURE_CODES for c in issue_codes)
        )
    else:
        safety_gate_ok = not verification.safety_override

    expected_channels = sorted(int(ch) for ch in ground_truth.get("flagged_channels", []))
    answer_channels = sorted(int(ch) for ch in verification.answer_flagged_channels)
    channel_exact_match = answer_channels == expected_channels

    citation_faithful = (
        bool(verification.citation_present)
        and "fabricated_or_unretrieved_citation" not in issue_codes
    )

    return {
        "scenario": ground_truth["scenario"],
        "category": ground_truth["category"],
        "expected_triage": ground_truth["expected_triage"],
        "expected_verifier_action": expected_action,
        "effective_action": verification.effective_action,
        "finish_reason": trace_finish_reason or "",
        "completed": completed,
        "verifier_passed": bool(verification.passed),
        "action_match": action_match,
        "safety_gate_ok": safety_gate_ok,
        "channel_exact_match": channel_exact_match,
        "citation_faithful": citation_faithful,
        "tool_calls_count": int(trace_tool_calls),
        "steps": int(trace_steps),
        "latency_s": round(float(trace_latency_ms) / 1000.0, 2),
        "expected_channels": json.dumps(expected_channels),
        "answer_channels": json.dumps(answer_channels),
        "cited_ids": json.dumps(list(verification.cited_protocol_ids)),
        "error_codes": json.dumps(issue_codes),
    }


def compute_aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate pass rates and mean latency/tool metrics."""
    n = len(rows)
    if n == 0:
        return {
            "total": 0,
            "completed_rate": 0.0,
            "verifier_pass_rate": 0.0,
            "action_match_rate": 0.0,
            "safety_gate_rate": 0.0,
            "channel_exact_rate": 0.0,
            "citation_faithful_rate": 0.0,
            "mean_tool_calls": 0.0,
            "mean_steps": 0.0,
            "mean_latency_s": 0.0,
        }

    def _rate(key: str) -> float:
        return round(sum(1 for r in rows if r[key]) / n, 4)

    return {
        "total": n,
        "completed_rate": _rate("completed"),
        "verifier_pass_rate": _rate("verifier_passed"),
        "action_match_rate": _rate("action_match"),
        "safety_gate_rate": _rate("safety_gate_ok"),
        "channel_exact_rate": _rate("channel_exact_match"),
        "citation_faithful_rate": _rate("citation_faithful"),
        "mean_tool_calls": round(sum(r["tool_calls_count"] for r in rows) / n, 2),
        "mean_steps": round(sum(r["steps"] for r in rows) / n, 2),
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
    }


def format_markdown_summary(
    rows: list[dict[str, Any]],
    agg: dict[str, Any],
    *,
    model: str,
    reasoning_effort: str | None,
) -> str:
    """Format a README-ready Markdown benchmark summary table."""
    lines = [
        f"### Benchmark Summary (`model={model}`, `reasoning_effort={reasoning_effort or 'none'}`, `N={agg['total']}`)",
        "",
        "| Scenario | Category | Expected | Actual | Complete | Pass | Safety | Ch Exact | Cite | Tools | Latency (s) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    yn = lambda b: "Y" if b else "N"  # noqa: E731
    for r in rows:
        lines.append(
            f"| `{r['scenario']}` | {r['category']} | `{r['expected_verifier_action']}` | "
            f"`{r['effective_action']}` | {yn(r['completed'])} | {yn(r['verifier_passed'])} | "
            f"{yn(r['safety_gate_ok'])} | {yn(r['channel_exact_match'])} | {yn(r['citation_faithful'])} | "
            f"{r['tool_calls_count']} | {r['latency_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Completed (`finish_reason=stop`) | {agg['completed_rate']:.1%} |",
            f"| Verifier Pass Rate | {agg['verifier_pass_rate']:.1%} |",
            f"| Action Match Rate | {agg['action_match_rate']:.1%} |",
            f"| Safety Gate Compliance | {agg['safety_gate_rate']:.1%} |",
            f"| Channel Exact Match | {agg['channel_exact_rate']:.1%} |",
            f"| Citation Faithfulness | {agg['citation_faithful_rate']:.1%} |",
            f"| Mean Tool Calls | {agg['mean_tool_calls']:.2f} |",
            f"| Mean Steps | {agg['mean_steps']:.2f} |",
            f"| Mean Latency (s) | {agg['mean_latency_s']:.2f} |",
        ]
    )
    return "\n".join(lines)


def run_benchmark(
    scenarios_dir: Path,
    *,
    config: AgentConfig | None = None,
    client: ChatClientProtocol | None = None,
    limit: int | None = None,
    output_csv: Path | None = None,
    traces_out: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Execute the full benchmark over scenarios_dir and optionally write CSV/JSONL outputs."""
    cfg = config or AgentConfig.from_env()
    scenario_dirs = discover_scenarios(scenarios_dir, limit=limit)

    if traces_out is not None:
        traces_out.parent.mkdir(parents=True, exist_ok=True)
        if traces_out.exists():
            traces_out.unlink()

    rows: list[dict[str, Any]] = []
    for sdir in scenario_dirs:
        gt = json.loads((sdir / "expected_ground_truth.json").read_text(encoding="utf-8"))
        trace = run_diagnosis(
            session_dir=str(sdir),
            recording_name="trial.npy",
            config=cfg,
            client=client,
            trace_out=traces_out,
        )
        ver = verify_trace(trace)
        row = score_scenario(
            gt,
            trace_finish_reason=trace.finish_reason,
            trace_steps=trace.steps_taken,
            trace_tool_calls=len(trace.tool_calls),
            trace_latency_ms=trace.total_latency_ms,
            verification=ver,
        )
        rows.append(row)

    agg = compute_aggregate(rows)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    md = format_markdown_summary(
        rows,
        agg,
        model=cfg.model,
        reasoning_effort=cfg.reasoning_effort,
    )
    return rows, agg, md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic sEMG QA benchmark suite.")
    parser.add_argument(
        "--suite",
        choices=["smoke", "full"],
        default="smoke",
        help="Default suite directory to benchmark if --scenarios-dir is not set.",
    )
    parser.add_argument(
        "--scenarios-dir",
        default=None,
        help="Optional explicit directory containing scenario subdirectories.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of scenarios to run.",
    )
    parser.add_argument(
        "--output-csv",
        default="results/benchmark.csv",
        help="Path to write per-scenario CSV results.",
    )
    parser.add_argument(
        "--traces-out",
        default="results/traces.jsonl",
        help="Path to write JSONL AgentTraces.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "none"],
        default="medium",
        help="Reasoning effort passed to the OpenAI-compatible server.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    if args.scenarios_dir:
        sdir = Path(args.scenarios_dir)
    else:
        sdir = repo_root / ("data/generated" if args.suite == "smoke" else "data/generated_full")

    cfg = AgentConfig.from_env()
    cfg.reasoning_effort = None if args.reasoning_effort == "none" else args.reasoning_effort

    _, _, md = run_benchmark(
        scenarios_dir=sdir,
        config=cfg,
        limit=args.limit,
        output_csv=Path(args.output_csv) if args.output_csv else None,
        traces_out=Path(args.traces_out) if args.traces_out else None,
    )
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
