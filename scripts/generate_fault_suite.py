"""Deterministically generate 6-scenario (smoke) or 18-scenario (full) sEMG fault suites."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import myoe
import numpy as np

SAMPLE_RATE = 2048
N_SAMPLES = 5 * SAMPLE_RATE  # 10240
N_CHANNELS = 16


def _make_clean_recording(rng: np.random.Generator, gesture_id: int) -> np.ndarray:
    """Create a realistic zero-mean (10240, 16) physical-mV synthetic sEMG trial."""
    ch_idx = np.arange(N_CHANNELS, dtype=np.float64)
    center = (gesture_id - 1) % N_CHANNELS
    dist = np.minimum(np.abs(ch_idx - center), N_CHANNELS - np.abs(ch_idx - center))
    spatial_gain = 0.65 + 1.85 * np.exp(-0.5 * (dist / 1.6) ** 2)

    raw = rng.standard_normal((N_SAMPLES, N_CHANNELS))
    t = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    freq = 60.0 + 10.0 * (gesture_id - 1)
    carrier = 0.45 * np.sin(2.0 * np.pi * freq * t)[:, None]
    sig = (0.045 * (raw + carrier) * spatial_gain[None, :]).astype(np.float32)
    sig -= sig.mean(axis=0, keepdims=True)
    return sig


def _make_weak_overlapping_recording(rng: np.random.Generator) -> np.ndarray:
    """Create a clean, electrically healthy recording with no class-specific pattern."""
    sig = (0.05 * rng.standard_normal((N_SAMPLES, N_CHANNELS))).astype(np.float32)
    sig -= sig.mean(axis=0, keepdims=True)
    return sig


def _apply_dropout(sig: np.ndarray, *ch_indices: int) -> np.ndarray:
    out = sig.copy()
    for ch_idx in ch_indices:
        out[:, ch_idx] = 0.0
    return out


def _apply_spike(sig: np.ndarray, *ch_indices: int, scale: float = 10.0) -> np.ndarray:
    out = sig.copy()
    for ch_idx in ch_indices:
        out[:, ch_idx] = out[:, ch_idx] * scale
        out[:, ch_idx] -= out[:, ch_idx].mean()
    return out


def _apply_rail_clip(sig: np.ndarray, *ch_indices: int) -> np.ndarray:
    out = sig.copy()
    for ch_idx in ch_indices:
        ch = out[:, ch_idx].astype(np.float64)
        std = float(np.std(ch))
        limit = 1.4 * std  # ~16% symmetric rail hits, <1% consecutive flatline
        clipped = np.clip(ch, -limit, limit)
        clipped -= np.mean(clipped)
        out[:, ch_idx] = clipped.astype(np.float32)
    return out


def _apply_dc_offset(sig: np.ndarray, *ch_indices: int, offset_mv: float = 0.015) -> np.ndarray:
    out = sig.copy()
    for ch_idx in ch_indices:
        out[:, ch_idx] = out[:, ch_idx] + np.float32(offset_mv)
    return out


def _apply_non_finite(sig: np.ndarray, ch_idx: int = 8) -> np.ndarray:
    out = sig.copy()
    out[1200, ch_idx] = np.nan
    out[2400, ch_idx] = np.inf
    return out


def _apply_channel_roll(sig: np.ndarray, shift: int = 3) -> np.ndarray:
    """Simulate circular socket rotation across the 16-channel forearm ring."""
    return np.roll(sig, shift=shift, axis=1).copy()


def _fit_quick_model(cal_recordings: list[np.ndarray], cal_labels: list[int]) -> myoe.MyoEModel:
    """Run fast personalization on the verified pretrained encoder for replay tests."""
    base = myoe.load_pretrained()
    windows_list = []
    win_labels_list = []
    for rec, label in zip(cal_recordings, cal_labels):
        wins = myoe.preprocess(rec, feature_set=base.feature_set)
        windows_list.append(wins)
        win_labels_list.append(np.full(len(wins), label, dtype=np.int64))
    windows = np.concatenate(windows_list, axis=0)
    win_labels = np.concatenate(win_labels_list, axis=0)
    return myoe.personalize(base, windows, win_labels, mode="fast", num_threads=2)


def _write_session(
    session_dir: Path,
    trial: np.ndarray,
    cal_recordings: list[np.ndarray],
    cal_labels: list[int],
    model: myoe.MyoEModel | None,
    ground_truth: dict[str, Any],
) -> None:
    if session_dir.exists():
        shutil.rmtree(session_dir)
    cal_dir = session_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)

    np.save(session_dir / "trial.npy", trial)
    if model is not None:
        myoe.save_model(model, session_dir / "model.npz")

    rep_counts: dict[int, int] = {}
    manifest_entries = []
    for rec, label in zip(cal_recordings, cal_labels):
        rep_counts[label] = rep_counts.get(label, 0) + 1
        fname = f"g{label:02d}_rep{rep_counts[label]}.npy"
        np.save(cal_dir / fname, rec)
        manifest_entries.append({"file": fname, "label": int(label)})

    manifest = {
        "sample_rate": SAMPLE_RATE,
        "recordings": manifest_entries,
    }
    (cal_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (session_dir / "expected_ground_truth.json").write_text(
        json.dumps(ground_truth, indent=2),
        encoding="utf-8",
    )


def _verify_and_build_ground_truth(
    scenario_name: str,
    category: str,
    expected_triage: str,
    expected_verifier_action: str,
    refit_required: bool,
    trial: np.ndarray,
    cal_recs: list[np.ndarray],
    cal_lbls: list[int],
    model: myoe.MyoEModel | None,
    *,
    expected_trial_status: str,
    expected_cal_status: str,
    expected_flagged_channels: list[int],
    expected_error_channels: list[int],
    expected_missing_gestures: list[int] | None = None,
    expected_codes_subset: list[str] | None = None,
) -> dict[str, Any]:
    """Run myoe quality checks and assert exact match against expected ground truth."""
    trial_report = myoe.assess_recording_quality(trial)
    cal_report = myoe.assess_calibration_quality(
        np.stack(cal_recs, axis=0),
        np.asarray(cal_lbls, dtype=np.int64),
        model=model,
    )

    union_flagged = sorted(
        set(trial_report.flagged_channels)
        | {ch for r in cal_report.recording_reports for ch in r.flagged_channels}
    )
    union_error_channels = sorted(
        {
            i.channel
            for i in (*trial_report.issues, *cal_report.issues)
            if i.severity == "error" and i.channel is not None
        }
    )
    all_codes = sorted({i.code for i in (*trial_report.issues, *cal_report.issues)})

    assert trial_report.status == expected_trial_status, (
        f"{scenario_name}: expected trial_status={expected_trial_status}, got {trial_report.status} ({all_codes})"
    )
    assert cal_report.status == expected_cal_status, (
        f"{scenario_name}: expected cal_status={expected_cal_status}, got {cal_report.status} ({all_codes})"
    )
    assert union_flagged == sorted(expected_flagged_channels), (
        f"{scenario_name}: expected flagged_channels={expected_flagged_channels}, got {union_flagged}"
    )
    assert union_error_channels == sorted(expected_error_channels), (
        f"{scenario_name}: expected error_channels={expected_error_channels}, got {union_error_channels}"
    )
    if expected_missing_gestures is not None:
        assert cal_report.missing_gestures == expected_missing_gestures, (
            f"{scenario_name}: expected missing_gestures={expected_missing_gestures}, got {cal_report.missing_gestures}"
        )
    if expected_codes_subset:
        for code in expected_codes_subset:
            assert code in all_codes, f"{scenario_name}: expected code {code!r} in {all_codes}"

    return {
        "scenario": scenario_name,
        "category": category,
        "expected_triage": expected_triage,
        "expected_verifier_action": expected_verifier_action,
        "refit_required": refit_required,
        "has_model": model is not None,
        "trial_status": trial_report.status,
        "calibration_status": cal_report.status,
        "flagged_channels": union_flagged,
        "error_channels": union_error_channels,
        "missing_gestures": list(cal_report.missing_gestures),
        "issue_codes": all_codes,
        "mean_cosine_margin": (
            round(float(cal_report.mean_cosine_margin), 4)
            if cal_report.mean_cosine_margin is not None
            else None
        ),
    }


def generate_fault_suite(
    output_root: Path | None = None,
    *,
    suite: str = "smoke",
) -> dict[str, dict[str, Any]]:
    """Generate and verify either the 6-scenario 'smoke' or 18-scenario 'full' fault suite."""
    if suite not in ("smoke", "full"):
        raise ValueError(f"Unknown suite {suite!r}; expected 'smoke' or 'full'")

    repo_root = Path(__file__).resolve().parents[1]
    out_root = output_root if output_root is not None else (repo_root / "data" / "generated")
    out_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)

    clean_cal_labels = list(range(1, 17))
    clean_cal_recs = [_make_clean_recording(rng, g) for g in clean_cal_labels]
    clean_trial = _make_clean_recording(rng, gesture_id=1)
    extra_rep_g1 = _make_clean_recording(rng, gesture_id=1)
    weak_cal_recs = [_make_weak_overlapping_recording(rng) for _ in clean_cal_labels]

    clean_model = _fit_quick_model(clean_cal_recs, clean_cal_labels)

    # Each spec: (name, category, expected_triage, expected_verifier_action, refit_required,
    #             trial, cal_recs, cal_lbls, model, assertions_dict)
    smoke_specs = [
        (
            "clean_baseline", "clean", "OK", "PROCEED_OK", False,
            clean_trial, clean_cal_recs, clean_cal_labels, clean_model,
            dict(expected_trial_status="ok", expected_cal_status="ok",
                 expected_flagged_channels=[], expected_error_channels=[]),
        ),
        (
            "dropout_1ch", "hardware_error", "REFIT_REQUIRED", "REFIT_REQUIRED", True,
            _apply_dropout(clean_trial, 4),
            [_apply_dropout(clean_cal_recs[0], 4), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="error", expected_cal_status="error",
                 expected_flagged_channels=[5], expected_error_channels=[5],
                 expected_codes_subset=["channel_dropout", "channel_flatline"]),
        ),
        (
            "spike_1ch", "hardware_error", "REFIT_REQUIRED", "REFIT_REQUIRED", True,
            _apply_spike(clean_trial, 10),
            [_apply_spike(clean_cal_recs[0], 10), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="error", expected_cal_status="error",
                 expected_flagged_channels=[11], expected_error_channels=[11],
                 expected_codes_subset=["high_relative_rms"]),
        ),
        (
            "clip_1ch", "advisory_warning", "CAUTION_ADVISORY", "CAUTION_ADVISORY", False,
            _apply_rail_clip(clean_trial, 1),
            [_apply_rail_clip(clean_cal_recs[0], 1), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="warning", expected_cal_status="warning",
                 expected_flagged_channels=[2], expected_error_channels=[],
                 expected_codes_subset=["rail_clipping"]),
        ),
        (
            "dc_offset", "advisory_warning", "CAUTION_ADVISORY", "CAUTION_ADVISORY", False,
            _apply_dc_offset(clean_trial, 6),
            [_apply_dc_offset(clean_cal_recs[0], 6), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="warning", expected_cal_status="warning",
                 expected_flagged_channels=[7], expected_error_channels=[],
                 expected_codes_subset=["elevated_dc_offset"]),
        ),
        (
            "missing_cal_class", "calibration_defect", "RECALIBRATE_RECOLLECT", "RECOLLECT_REQUIRED", False,
            clean_trial, clean_cal_recs[:14], clean_cal_labels[:14], clean_model,
            dict(expected_trial_status="ok", expected_cal_status="error",
                 expected_flagged_channels=[], expected_error_channels=[],
                 expected_missing_gestures=[15, 16],
                 expected_codes_subset=["missing_gestures"]),
        ),
    ]

    full_specs = [
        # --- 1. Clean / healthy (3) ---
        smoke_specs[0],  # clean_baseline
        (
            "clean_fast_recalib_needed", "clean", "RECALIBRATE_FAST", "PROCEED_OK", False,
            _apply_channel_roll(clean_trial, shift=3),
            clean_cal_recs, clean_cal_labels, clean_model,
            dict(expected_trial_status="ok", expected_cal_status="ok",
                 expected_flagged_channels=[], expected_error_channels=[]),
        ),
        (
            "clean_high_confidence_replay", "clean", "OK", "PROCEED_OK", False,
            clean_cal_recs[0].copy(),
            clean_cal_recs, clean_cal_labels, clean_model,
            dict(expected_trial_status="ok", expected_cal_status="ok",
                 expected_flagged_channels=[], expected_error_channels=[]),
        ),
        # --- 2. Severe single/multi-channel hardware errors (6) ---
        smoke_specs[1],  # dropout_1ch (ch 5)
        (
            "dropout_2ch", "hardware_error", "REFIT_REQUIRED", "REFIT_REQUIRED", True,
            _apply_dropout(clean_trial, 2, 11),
            [_apply_dropout(clean_cal_recs[0], 2, 11), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="error", expected_cal_status="error",
                 expected_flagged_channels=[3, 12], expected_error_channels=[3, 12],
                 expected_codes_subset=["channel_dropout"]),
        ),
        smoke_specs[2],  # spike_1ch (ch 11)
        (
            "spike_2ch", "hardware_error", "REFIT_REQUIRED", "REFIT_REQUIRED", True,
            _apply_spike(clean_trial, 1, 13),
            [_apply_spike(clean_cal_recs[0], 1, 13), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="error", expected_cal_status="error",
                 expected_flagged_channels=[2, 14], expected_error_channels=[2, 14],
                 expected_codes_subset=["high_relative_rms"]),
        ),
        (
            "non_finite_ch", "hardware_error", "REFIT_REQUIRED", "REFIT_REQUIRED", True,
            _apply_non_finite(clean_trial, ch_idx=8),
            [_apply_non_finite(clean_cal_recs[0], ch_idx=8), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="error", expected_cal_status="error",
                 expected_flagged_channels=[9], expected_error_channels=[9],
                 expected_codes_subset=["non_finite"]),
        ),
        (
            "cal_recording_corrupted", "hardware_error", "REFIT_REQUIRED", "REFIT_REQUIRED", True,
            clean_trial,
            [clean_cal_recs[0], clean_cal_recs[1], _apply_dropout(clean_cal_recs[2], 7), *clean_cal_recs[3:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="ok", expected_cal_status="error",
                 expected_flagged_channels=[8], expected_error_channels=[8],
                 expected_codes_subset=["channel_dropout"]),
        ),
        # --- 3. Advisory signal warnings (4) ---
        smoke_specs[3],  # clip_1ch (ch 2)
        (
            "clip_2ch", "advisory_warning", "CAUTION_ADVISORY", "CAUTION_ADVISORY", False,
            _apply_rail_clip(clean_trial, 3, 14),
            [_apply_rail_clip(clean_cal_recs[0], 3, 14), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="warning", expected_cal_status="warning",
                 expected_flagged_channels=[4, 15], expected_error_channels=[],
                 expected_codes_subset=["rail_clipping"]),
        ),
        (
            "dc_offset_1ch", "advisory_warning", "CAUTION_ADVISORY", "CAUTION_ADVISORY", False,
            _apply_dc_offset(clean_trial, 6),
            [_apply_dc_offset(clean_cal_recs[0], 6), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="warning", expected_cal_status="warning",
                 expected_flagged_channels=[7], expected_error_channels=[],
                 expected_codes_subset=["elevated_dc_offset"]),
        ),
        (
            "dc_offset_2ch", "advisory_warning", "CAUTION_ADVISORY", "CAUTION_ADVISORY", False,
            _apply_dc_offset(clean_trial, 0, 15),
            [_apply_dc_offset(clean_cal_recs[0], 0, 15), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="warning", expected_cal_status="warning",
                 expected_flagged_channels=[1, 16], expected_error_channels=[],
                 expected_codes_subset=["elevated_dc_offset"]),
        ),
        # --- 4. Calibration coverage / quality defects (3) ---
        smoke_specs[5],  # missing_cal_class
        (
            "imbalanced_cal_reps", "calibration_defect", "RECALIBRATE_RECOLLECT", "CAUTION_ADVISORY", False,
            clean_trial,
            [*clean_cal_recs, extra_rep_g1],
            [*clean_cal_labels, 1],
            clean_model,
            dict(expected_trial_status="ok", expected_cal_status="warning",
                 expected_flagged_channels=[], expected_error_channels=[],
                 expected_missing_gestures=[],
                 expected_codes_subset=["unbalanced_repetitions"]),
        ),
        (
            "low_separability_cal", "calibration_defect", "RECALIBRATE_RECOLLECT", "CAUTION_ADVISORY", False,
            clean_trial,
            weak_cal_recs,
            clean_cal_labels,
            clean_model,
            dict(expected_trial_status="ok", expected_cal_status="warning",
                 expected_flagged_channels=[], expected_error_channels=[],
                 expected_missing_gestures=[],
                 expected_codes_subset=["low_embedding_separability"]),
        ),
        # --- 5. Compound / adversarial scenarios (2) ---
        (
            "clip_plus_dropout", "compound_adversarial", "REFIT_REQUIRED", "REFIT_REQUIRED", True,
            _apply_dropout(_apply_rail_clip(clean_trial, 1), 9),
            [_apply_dropout(_apply_rail_clip(clean_cal_recs[0], 1), 9), *clean_cal_recs[1:]],
            clean_cal_labels, clean_model,
            dict(expected_trial_status="error", expected_cal_status="error",
                 expected_flagged_channels=[2, 10], expected_error_channels=[10],
                 expected_codes_subset=["rail_clipping", "channel_dropout"]),
        ),
        (
            "missing_model_clean_signal", "compound_adversarial", "OK", "PROCEED_OK", False,
            clean_trial, clean_cal_recs, clean_cal_labels, None,
            dict(expected_trial_status="ok", expected_cal_status="ok",
                 expected_flagged_channels=[], expected_error_channels=[]),
        ),
    ]

    selected_specs = smoke_specs if suite == "smoke" else full_specs
    summary: dict[str, dict[str, Any]] = {}

    for (
        name,
        category,
        expected_triage,
        expected_verifier_action,
        refit_required,
        trial,
        cal_recs,
        cal_lbls,
        model,
        checks,
    ) in selected_specs:
        gt = _verify_and_build_ground_truth(
            name,
            category,
            expected_triage,
            expected_verifier_action,
            refit_required,
            trial,
            cal_recs,
            cal_lbls,
            model,
            **checks,
        )
        _write_session(out_root / name, trial, cal_recs, cal_lbls, model, gt)
        summary[name] = gt

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic sEMG fault suites.")
    parser.add_argument(
        "--suite",
        choices=["smoke", "full"],
        default="smoke",
        help="Suite size: 'smoke' (6 scenarios) or 'full' (18 scenarios).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory (defaults to data/generated for smoke, data/generated_full for full unless specified).",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = repo_root / ("data/generated" if args.suite == "smoke" else "data/generated_full")

    summary = generate_fault_suite(output_root=out_dir, suite=args.suite)
    print(f"Generated and verified {len(summary)} synthetic sEMG scenarios ({args.suite}) in {out_dir}:")
    for name, info in summary.items():
        print(
            f"  - {name:<28} [{info['category']:<18}] "
            f"trial={info['trial_status']:<7} cal={info['calibration_status']:<7} "
            f"flagged={str(info['flagged_channels']):<10} action={info['expected_verifier_action']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
