"""Offline unit tests for all 5 MyoE deterministic tool wrappers and 6 fault scenarios."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from myoe_agent.tools import myoe_tools
from myoe_agent.tools.registry import ToolRegistry

# Import the deterministic fault suite generator directly
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
from generate_fault_suite import generate_fault_suite  # noqa: E402


@pytest.fixture(scope="module")
def fault_suite_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("fault_suite")
    generate_fault_suite(output_root=out_dir)
    return out_dir


@pytest.mark.parametrize(
    ("scenario", "expected_status", "expected_channels", "expected_code"),
    [
        ("clean_baseline", "ok", [], None),
        ("dropout_1ch", "error", [5], "channel_dropout"),
        ("spike_1ch", "error", [11], "high_relative_rms"),
        ("clip_1ch", "warning", [2], "rail_clipping"),
        ("dc_offset", "warning", [7], "elevated_dc_offset"),
        ("missing_cal_class", "ok", [], None),
    ],
)
def test_inspect_recording_quality_all_six_scenarios(
    fault_suite_dir: Path,
    scenario: str,
    expected_status: str,
    expected_channels: list[int],
    expected_code: str | None,
):
    res = myoe_tools.inspect_recording_quality(str(fault_suite_dir / scenario), "trial.npy")
    assert res["status"] == expected_status
    assert res["flagged_channels"] == expected_channels
    if expected_code is not None:
        assert expected_code in [i["code"] for i in res["issues"]]
    # Must serialize strictly with allow_nan=False
    serialized = myoe_tools.dumps_strict_json(res)
    assert isinstance(json.loads(serialized), dict)


def test_inspect_calibration_quality_missing_class(fault_suite_dir: Path):
    res = myoe_tools.inspect_calibration_quality(str(fault_suite_dir / "missing_cal_class"))
    assert res["status"] == "error"
    assert res["missing_gestures"] == [15, 16]
    assert res["model_used"] == "model.npz"
    assert isinstance(res["mean_cosine_margin"], float)


def test_audit_streaming_replay_numpy_model(fault_suite_dir: Path):
    res = myoe_tools.audit_streaming_replay(
        str(fault_suite_dir / "clean_baseline"),
        "trial.npy",
        model_name="model.npz",
        alpha=0.5,
        min_confidence=0.45,
        min_dwell=2,
    )
    assert res["num_windows"] == 49
    assert 0.0 <= res["abstention_rate"] <= 1.0
    assert abs((res["abstention_rate"] + res["coverage"]) - 1.0) < 1e-3
    assert 0.0 <= res["mean_max_prob"] <= 1.0
    assert 0.0 <= res["flip_rate"] <= 1.0
    assert res["window_quality_flags"]["flagged_window_count"] == 0
    assert json.loads(myoe_tools.dumps_strict_json(res))["model_name"] == "model.npz"


def test_audit_streaming_replay_flags_dropout_windows(fault_suite_dir: Path):
    res = myoe_tools.audit_streaming_replay(
        str(fault_suite_dir / "dropout_1ch"),
        "trial.npy",
    )
    assert res["window_quality_flags"]["flagged_window_count"] > 0
    assert "channel_flatline" in res["window_quality_flags"]["flag_counts"]


def test_simulate_personalization_refuses_on_signal_error(fault_suite_dir: Path):
    res_dropout = myoe_tools.simulate_personalization(str(fault_suite_dir / "dropout_1ch"))
    assert res_dropout["refused"] is True
    assert res_dropout["reason"] == "calibration_signal_error"
    assert res_dropout["flagged_channels"] == [5]
    assert len(res_dropout["error_recordings"]) >= 1

    res_spike = myoe_tools.simulate_personalization(str(fault_suite_dir / "spike_1ch"))
    assert res_spike["refused"] is True
    assert res_spike["reason"] == "calibration_signal_error"
    assert res_spike["flagged_channels"] == [11]

    res_missing = myoe_tools.simulate_personalization(str(fault_suite_dir / "missing_cal_class"))
    assert res_missing["refused"] is True
    assert res_missing["reason"] == "calibration_coverage_error"
    assert res_missing["missing_gestures"] == [15, 16]


def test_sanitize_non_finite_recording(tmp_path: Path):
    rng = np.random.default_rng(7)
    sig = (0.05 * rng.standard_normal((10240, 16))).astype(np.float32)
    sig[100, 2] = np.nan
    np.save(tmp_path / "nan_trial.npy", sig)

    res = myoe_tools.inspect_recording_quality(str(tmp_path), "nan_trial.npy")
    assert res["status"] == "error"
    assert res["flagged_channels"] == [3]
    # Strict JSON serialization (allow_nan=False) must succeed with null for non-finite metrics
    dumped = myoe_tools.dumps_strict_json(res)
    parsed = json.loads(dumped)
    assert parsed["channel_summary"]["flagged_channel_details"]["F3"]["rms_mv"] is None
    assert parsed["channel_summary"]["flagged_channel_details"]["F3"]["non_finite_count"] == 1


def test_registry_handles_bad_json_and_unknown_tool():
    registry = ToolRegistry()
    _, res1, ok1, err1, _ = registry.dispatch("nonexistent_tool", "{}")
    assert ok1 is False
    assert "Unknown tool" in (err1 or "")
    assert "error" in res1

    _, res2, ok2, err2, _ = registry.dispatch("search_emg_protocol", "{bad json")
    assert ok2 is False
    assert "Invalid JSON" in (err2 or "")
    assert "error" in res2
