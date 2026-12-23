"""Offline regression tests for the 18-scenario fault suite and benchmark runner."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

import myoe
import numpy as np
import pytest

from myoe_agent.agent.client import AssistantMessage
from myoe_agent.config import AgentConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
from generate_fault_suite import generate_fault_suite  # noqa: E402
from run_benchmark import run_benchmark  # noqa: E402


EXPECTED_18_SCENARIOS = {
    # Clean / healthy (3)
    "clean_baseline",
    "clean_fast_recalib_needed",
    "clean_high_confidence_replay",
    # Severe hardware errors (6)
    "dropout_1ch",
    "dropout_2ch",
    "spike_1ch",
    "spike_2ch",
    "non_finite_ch",
    "cal_recording_corrupted",
    # Advisory warnings (4)
    "clip_1ch",
    "clip_2ch",
    "dc_offset_1ch",
    "dc_offset_2ch",
    # Calibration defects (3)
    "missing_cal_class",
    "imbalanced_cal_reps",
    "low_separability_cal",
    # Compound / adversarial (2)
    "clip_plus_dropout",
    "missing_model_clean_signal",
}


@pytest.fixture(scope="module")
def full_suite_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("full_fault_suite")
    summary = generate_fault_suite(output_root=out_dir, suite="full")
    assert set(summary.keys()) == EXPECTED_18_SCENARIOS
    return out_dir


def test_all_18_scenarios_match_ground_truth_against_myoe(full_suite_dir: Path):
    scenario_dirs = sorted(p for p in full_suite_dir.iterdir() if p.is_dir())
    assert len(scenario_dirs) == 18

    for sdir in scenario_dirs:
        gt_path = sdir / "expected_ground_truth.json"
        assert gt_path.is_file(), f"Missing expected_ground_truth.json in {sdir.name}"
        gt = json.loads(gt_path.read_text(encoding="utf-8"))

        trial = np.load(sdir / "trial.npy")
        trial_rep = myoe.assess_recording_quality(trial)
        assert trial_rep.status == gt["trial_status"], sdir.name

        manifest = json.loads((sdir / "calibration" / "manifest.json").read_text(encoding="utf-8"))
        cal_recs = np.stack([np.load(sdir / "calibration" / e["file"]) for e in manifest["recordings"]], axis=0)
        cal_lbls = np.asarray([int(e["label"]) for e in manifest["recordings"]], dtype=np.int64)

        model_path = sdir / "model.npz"
        assert model_path.is_file() == gt["has_model"], sdir.name
        model = myoe.load_numpy_model(model_path) if model_path.is_file() else None

        cal_rep = myoe.assess_calibration_quality(cal_recs, cal_lbls, model=model)
        assert cal_rep.status == gt["calibration_status"], sdir.name
        assert cal_rep.missing_gestures == gt["missing_gestures"], sdir.name

        union_flagged = sorted(
            set(trial_rep.flagged_channels)
            | {ch for r in cal_rep.recording_reports for ch in r.flagged_channels}
        )
        assert union_flagged == gt["flagged_channels"], sdir.name


class DynamicMockBenchmarkClient:
    """Offline mock LLM client that inspects tools and synthesizes grounded responses."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantMessage:
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if not tool_msgs:
            # Extract session_dir from user prompt
            user_text = messages[1]["content"]
            session_dir = user_text.split("'")[1]
            return AssistantMessage(
                content="",
                reasoning="Inspecting recording quality, calibration quality, and protocol guidelines.",
                tool_calls=[
                    {
                        "id": "c_rec",
                        "type": "function",
                        "function": {
                            "name": "inspect_recording_quality",
                            "arguments": json.dumps({"session_dir": session_dir, "recording_name": "trial.npy"}),
                        },
                    },
                    {
                        "id": "c_cal",
                        "type": "function",
                        "function": {
                            "name": "inspect_calibration_quality",
                            "arguments": json.dumps({"session_dir": session_dir}),
                        },
                    },
                    {
                        "id": "c_proto",
                        "type": "function",
                        "function": {
                            "name": "search_emg_protocol",
                            "arguments": json.dumps(
                                {"query": "electrode dropout spike clipping refit calibration", "top_k": 3}
                            ),
                        },
                    },
                ],
                finish_reason="tool_calls",
            )

        rec_res = json.loads(tool_msgs[0]["content"])
        cal_res = json.loads(tool_msgs[1]["content"])
        proto_res = json.loads(tool_msgs[2]["content"])

        flagged = sorted(set(rec_res.get("flagged_channels", [])) | set(cal_res.get("flagged_channels", [])))
        cite_id = proto_res["results"][0]["id"] if proto_res.get("results") else "FIT-1.2"
        statuses = {rec_res.get("status"), cal_res.get("status")}

        ch_phrase = ", ".join(f"Channel {c}" for c in flagged) if flagged else "no channels"
        if "error" in statuses:
            action = (
                "Do not proceed with software recalibration. "
                "Physical electrode inspection/socket refit or collecting missing gesture classes is required first."
            )
        elif "warning" in statuses:
            action = "Advisory warning detected; inspect and correct before relying on the recording."
        else:
            action = "All signals are clean; safe to proceed."

        return AssistantMessage(
            content=(
                f"### Findings\nFlagged: {ch_phrase}.\n\n"
                f"### Protocol Guidance\nSee [{cite_id}].\n\n"
                f"### Recommended Action\n{action}"
            ),
            reasoning="Synthesizing grounded verdict.",
            tool_calls=[],
            finish_reason="stop",
        )


def test_run_benchmark_end_to_end_mocked(full_suite_dir: Path, tmp_path: Path):
    csv_path = tmp_path / "benchmark.csv"
    traces_path = tmp_path / "traces.jsonl"

    rows, agg, md = run_benchmark(
        scenarios_dir=full_suite_dir,
        config=AgentConfig(model="mock-medgemma", reasoning_effort="medium", max_tokens=2048),
        client=DynamicMockBenchmarkClient(),
        limit=6,
        output_csv=csv_path,
        traces_out=traces_path,
    )

    assert len(rows) == 6
    assert agg["total"] == 6
    assert agg["completed_rate"] == 1.0
    assert agg["verifier_pass_rate"] == 1.0
    assert agg["action_match_rate"] == 1.0
    assert agg["safety_gate_rate"] == 1.0
    assert agg["channel_exact_rate"] == 1.0
    assert agg["citation_faithful_rate"] == 1.0

    # Verify CSV output
    with csv_path.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 6
    assert "verifier_passed" in csv_rows[0]
    assert "citation_faithful" in csv_rows[0]

    # Verify JSONL trace output
    trace_lines = traces_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(trace_lines) == 6

    # Verify Markdown table
    assert "### Benchmark Summary" in md
    assert "| Verifier Pass Rate | 100.0% |" in md
