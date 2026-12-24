"""Re-score saved JSONL AgentTraces offline with the current deterministic verifier."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

from myoe_agent.agent.verifier import verify_trace
from myoe_agent.schemas import AgentTrace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_benchmark import compute_aggregate, score_scenario  # noqa: E402


def _load_ground_truth_map(scenarios_dir: Path) -> dict[str, dict[str, Any]]:
    gt_map: dict[str, dict[str, Any]] = {}
    for sdir in sorted(p for p in scenarios_dir.iterdir() if p.is_dir()):
        gt_path = sdir / "expected_ground_truth.json"
        if gt_path.is_file():
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            gt_map[gt["scenario"]] = gt
    return gt_map


def _summarize_original_csv(csv_path: Path) -> dict[str, Any] | None:
    if not csv_path.is_file():
        return None
    with csv_path.open("r", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))
    if not raw_rows:
        return None

    def _bool(v: str) -> bool:
        return str(v).strip().lower() == "true"

    rows = [
        {
            "completed": _bool(r["completed"]),
            "verifier_passed": _bool(r["verifier_passed"]),
            "action_match": _bool(r["action_match"]),
            "safety_gate_ok": _bool(r["safety_gate_ok"]),
            "channel_exact_match": _bool(r["channel_exact_match"]),
            "citation_faithful": _bool(r["citation_faithful"]),
            "tool_calls_count": int(r["tool_calls_count"]),
            "steps": int(r["steps"]),
            "latency_s": float(r["latency_s"]),
        }
        for r in raw_rows
    ]
    agg = compute_aggregate(rows)
    warm_latencies = [r["latency_s"] for r in rows[1:]] if len(rows) > 1 else [rows[0]["latency_s"]]
    agg["cold_start_s"] = rows[0]["latency_s"]
    agg["warm_median_s"] = round(statistics.median(warm_latencies), 2)
    return agg


def rescore_trace_file(
    traces_path: Path,
    scenarios_dir: Path,
    *,
    original_csv: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Re-run verify_trace() over every AgentTrace in traces_path against scenarios_dir."""
    gt_map = _load_ground_truth_map(scenarios_dir)
    lines = [ln for ln in traces_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    rows: list[dict[str, Any]] = []
    for line in lines:
        trace = AgentTrace.model_validate_json(line)
        scenario_name = Path(trace.session_dir).name
        if scenario_name not in gt_map:
            raise KeyError(f"Scenario {scenario_name!r} not found in {scenarios_dir}")
        gt = gt_map[scenario_name]
        ver = verify_trace(trace)
        rows.append(
            score_scenario(
                gt,
                trace_finish_reason=trace.finish_reason,
                trace_steps=trace.steps_taken,
                trace_tool_calls=len(trace.tool_calls),
                trace_latency_ms=trace.total_latency_ms,
                verification=ver,
            )
        )

    agg = compute_aggregate(rows)
    if rows:
        warm_latencies = [r["latency_s"] for r in rows[1:]] if len(rows) > 1 else [rows[0]["latency_s"]]
        agg["cold_start_s"] = rows[0]["latency_s"]
        agg["warm_median_s"] = round(statistics.median(warm_latencies), 2)

    orig_agg = _summarize_original_csv(original_csv) if original_csv else None
    return rows, agg, orig_agg


def _print_comparison(label: str, rows: list[dict[str, Any]], new_agg: dict[str, Any], orig_agg: dict[str, Any] | None) -> None:
    print(f"\n=== {label} (N={new_agg['total']}) ===")
    metrics = [
        ("Completed", "completed_rate"),
        ("Verifier Pass", "verifier_pass_rate"),
        ("Action Match", "action_match_rate"),
        ("Safety Gate", "safety_gate_rate"),
        ("Channel Exact", "channel_exact_rate"),
        ("Citation Faithful", "citation_faithful_rate"),
    ]
    if orig_agg is not None:
        print(f"{'Metric':<20} {'Original L4':>14} {'Hardened':>14}")
        print("-" * 50)
        for name, key in metrics:
            print(f"{name:<20} {orig_agg[key]:>13.1%} {new_agg[key]:>13.1%}")
    else:
        print(f"{'Metric':<20} {'Hardened':>14}")
        print("-" * 36)
        for name, key in metrics:
            print(f"{name:<20} {new_agg[key]:>13.1%}")

    print(
        f"Latency: cold_start={new_agg.get('cold_start_s')}s, "
        f"warm_median={new_agg.get('warm_median_s')}s, mean={new_agg['mean_latency_s']}s"
    )
    failing = [r for r in rows if not r["verifier_passed"] or not r["citation_faithful"]]
    if failing:
        print("Flagged scenarios under hardened verifier:")
        for r in failing:
            print(
                f"  - {r['scenario']:<28} pass={r['verifier_passed']} "
                f"ch_exact={r['channel_exact_match']} cite={r['citation_faithful']} "
                f"errors={r['error_codes']}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-score saved L4 JSONL traces offline.")
    parser.add_argument(
        "--scenarios-dir",
        default="data/generated_full",
        help="Directory containing expected_ground_truth.json scenarios.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory containing traces_medium.jsonl / traces_low.jsonl and CSVs.",
    )
    args = parser.parse_args(argv)

    sdir = Path(args.scenarios_dir)
    rdir = Path(args.results_dir)
    found_any = False

    for effort in ("medium", "low"):
        traces_path = rdir / f"traces_{effort}.jsonl"
        csv_path = rdir / f"benchmark_{effort}.csv"
        if not traces_path.is_file():
            print(f"[skip] {traces_path} not found.")
            continue
        found_any = True
        rows, new_agg, orig_agg = rescore_trace_file(traces_path, sdir, original_csv=csv_path)
        _print_comparison(f"reasoning_effort={effort}", rows, new_agg, orig_agg)

    return 0 if found_any else 1


if __name__ == "__main__":
    sys.exit(main())
