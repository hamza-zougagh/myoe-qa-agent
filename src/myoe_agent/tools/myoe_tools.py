"""Five deterministic MyoE diagnostic tool wrappers with strict JSON sanitization."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any

import myoe
import numpy as np

from myoe_agent.tools.protocol_search import search_emg_protocol as _bm25_search


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None for strict JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(v) for v in obj]
    if hasattr(obj, "to_dict"):
        return sanitize_for_json(obj.to_dict())
    return str(obj)


def dumps_strict_json(obj: Any) -> str:
    """Serialize sanitized payload to strict RFC-8259 JSON (no NaN/Inf)."""
    return json.dumps(sanitize_for_json(obj), allow_nan=False)


def _resolve_session_file(session_dir: str | Path, filename: str) -> Path:
    """Resolve a file path inside session_dir while preventing path traversal."""
    root = Path(session_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Session directory does not exist: {session_dir}")
    candidate = (root / filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes session directory: {filename}") from exc
    if not candidate.is_file():
        cal_candidate = (root / "calibration" / filename).resolve()
        if cal_candidate.is_file():
            try:
                cal_candidate.relative_to(root)
                return cal_candidate
            except ValueError:
                pass
        raise FileNotFoundError(f"File not found in session '{root}': {filename}")
    return candidate


def _load_calibration_manifest(session_dir: str | Path) -> tuple[Path, list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Load calibration recordings and integer labels from session_dir/calibration/manifest.json."""
    root = Path(session_dir).resolve()
    cal_dir = root / "calibration"
    manifest_path = cal_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Calibration manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("recordings")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Calibration manifest must contain a non-empty 'recordings' list")

    recordings_list: list[np.ndarray] = []
    labels_list: list[int] = []
    for entry in entries:
        rel_file = entry["file"]
        label = int(entry["label"])
        rec_path = (cal_dir / rel_file).resolve()
        rec_path.relative_to(root)
        if not rec_path.is_file():
            raise FileNotFoundError(f"Calibration recording missing: {rec_path}")
        recordings_list.append(np.load(rec_path))
        labels_list.append(label)

    recordings = np.stack(recordings_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)
    return cal_dir, entries, recordings, labels


def _compact_channel_summary(channel_metrics: dict[str, list[float]], flagged_channels: list[int]) -> dict[str, Any]:
    """Build a compact, model-friendly summary of 16-channel signal metrics."""
    rms_vals = [v for v in channel_metrics.get("rms_mv", []) if isinstance(v, (int, float)) and math.isfinite(v)]
    rel_vals = [v for v in channel_metrics.get("rel_rms", []) if isinstance(v, (int, float)) and math.isfinite(v)]

    flagged_details: dict[str, dict[str, Any]] = {}
    for ch_1idx in flagged_channels:
        idx = ch_1idx - 1
        if 0 <= idx < 16:
            flagged_details[f"F{ch_1idx}"] = {
                "channel": ch_1idx,
                "rms_mv": _round_opt(channel_metrics["rms_mv"][idx], 5),
                "rel_rms": _round_opt(channel_metrics["rel_rms"][idx], 3),
                "flatline_frac": _round_opt(channel_metrics["flatline_frac"][idx], 4),
                "clip_plateau_frac": _round_opt(channel_metrics["clip_plateau_frac"][idx], 4),
                "dc_to_rms": _round_opt(channel_metrics["dc_to_rms"][idx], 4),
                "non_finite_count": int(channel_metrics["non_finite_count"][idx]),
            }

    return {
        "num_channels": 16,
        "median_rms_mv": _round_opt(float(np.median(rms_vals)) if rms_vals else None, 5),
        "min_rms_mv": _round_opt(min(rms_vals) if rms_vals else None, 5),
        "max_rms_mv": _round_opt(max(rms_vals) if rms_vals else None, 5),
        "min_rel_rms": _round_opt(min(rel_vals) if rel_vals else None, 3),
        "max_rel_rms": _round_opt(max(rel_vals) if rel_vals else None, 3),
        "flagged_channel_details": flagged_details,
    }


def _round_opt(val: float | None, digits: int) -> float | None:
    if val is None:
        return None
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval):
        return None
    return round(fval, digits)


def _compute_flip_rate(labels: list[int]) -> float:
    if len(labels) < 2:
        return 0.0
    flips = sum(1 for a, b in zip(labels[:-1], labels[1:]) if a != b)
    return float(flips / (len(labels) - 1))


def _replay_recording_with_model(
    model: Any,
    recording: np.ndarray,
    *,
    alpha: float = 0.5,
    min_confidence: float = 0.45,
    min_dwell: int = 1,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Replay a (10240, 16) recording through myoe.StreamingSession in (16, n) chunks."""
    arr = np.asarray(recording, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 16:
        raise ValueError(f"Expected recording with shape (n_samples, 16); got {arr.shape}")

    session = myoe.StreamingSession(
        model,
        smoothing_alpha=alpha,
        min_confidence=min_confidence,
        min_dwell=min_dwell,
        check_window_quality=True,
    )

    # StreamingSession.push_samples strictly expects (16, n_samples) channels-first.
    channels_first = np.ascontiguousarray(arr.T)
    steps: list[myoe.StepPrediction] = []
    n_samples = channels_first.shape[1]
    for start in range(0, n_samples, chunk_size):
        chunk = channels_first[:, start : start + chunk_size]
        steps.extend(session.push_samples(chunk))

    n_windows = len(steps)
    abstained_count = sum(1 for s in steps if s.abstained)
    abstention_rate = (abstained_count / n_windows) if n_windows > 0 else 1.0
    coverage = 1.0 - abstention_rate
    mean_max_prob = float(np.mean([s.confidence for s in steps])) if n_windows > 0 else 0.0

    emitted = [s.predicted_label for s in steps if s.predicted_label is not None]
    raw_labels = [s.raw_label for s in steps]
    flip_rate = _compute_flip_rate(emitted)
    raw_flip_rate = _compute_flip_rate(raw_labels)

    if emitted:
        majority_label: int | None = Counter(emitted).most_common(1)[0][0]
    else:
        majority_label = None

    flag_counts: Counter[str] = Counter()
    for _, flags in session.window_quality_flags:
        for flag in flags:
            flag_counts[flag] += 1

    return sanitize_for_json(
        {
            "num_windows": n_windows,
            "abstention_rate": round(abstention_rate, 4),
            "coverage": round(coverage, 4),
            "mean_max_prob": round(mean_max_prob, 4),
            "flip_rate": round(flip_rate, 4),
            "raw_flip_rate": round(raw_flip_rate, 4),
            "majority_label": majority_label,
            "window_quality_flags": {
                "flagged_window_count": len(session.window_quality_flags),
                "flag_counts": dict(flag_counts),
            },
            "config": {
                "alpha": alpha,
                "min_confidence": min_confidence,
                "min_dwell": min_dwell,
            },
        }
    )


def inspect_recording_quality(session_dir: str, recording_name: str) -> dict[str, Any]:
    """Tool 1: Inspect a single 5-s, 16-ch recording via myoe.assess_recording_quality."""
    rec_path = _resolve_session_file(session_dir, recording_name)
    recording = np.load(rec_path)
    report = myoe.assess_recording_quality(recording)
    report_dict = report.to_dict()

    return sanitize_for_json(
        {
            "recording_name": recording_name,
            "shape": list(recording.shape),
            "status": report_dict["status"],
            "flagged_channels": report_dict["flagged_channels"],
            "issues": report_dict["issues"],
            "channel_summary": _compact_channel_summary(
                report_dict["channel_metrics"],
                report_dict["flagged_channels"],
            ),
        }
    )


def inspect_calibration_quality(session_dir: str, model_name: str | None = None) -> dict[str, Any]:
    """Tool 2: Inspect calibration set quality, class coverage, and optional separability."""
    root = Path(session_dir).resolve()
    _, entries, recordings, labels = _load_calibration_manifest(root)

    model = None
    resolved_model_name: str | None = None
    if model_name is not None:
        model_path = _resolve_session_file(root, model_name)
        model = myoe.load_numpy_model(model_path)
        resolved_model_name = model_name
    else:
        default_model = root / "model.npz"
        if default_model.is_file():
            model = myoe.load_numpy_model(default_model)
            resolved_model_name = "model.npz"

    report = myoe.assess_calibration_quality(recordings, labels, model=model)

    flagged_recording_details: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {"ok": 0, "warning": 0, "error": 0}
    all_flagged_channels: set[int] = set()
    for idx, (entry, rec_report) in enumerate(zip(entries, report.recording_reports)):
        status_counts[rec_report.status] = status_counts.get(rec_report.status, 0) + 1
        all_flagged_channels.update(rec_report.flagged_channels)
        if rec_report.status != "ok":
            flagged_recording_details.append(
                {
                    "recording_index": idx,
                    "file": entry["file"],
                    "label": int(entry["label"]),
                    "status": rec_report.status,
                    "flagged_channels": list(rec_report.flagged_channels),
                    "issue_codes": [issue.code for issue in rec_report.issues],
                }
            )

    imbalanced = len(set(report.gesture_counts.values())) > 1 if report.gesture_counts else False

    return sanitize_for_json(
        {
            "status": report.status,
            "recording_count": len(entries),
            "per_recording_status_counts": status_counts,
            "model_used": resolved_model_name,
            "flagged_recordings": list(report.flagged_recordings),
            "flagged_channels": sorted(all_flagged_channels),
            "present_gesture_count": len(report.gesture_counts),
            "missing_gestures": list(report.missing_gestures),
            "unbalanced_repetitions": imbalanced,
            "mean_cosine_margin": _round_opt(report.mean_cosine_margin, 4),
            "separability_threshold": _round_opt(report.separability_threshold, 4),
            "issues": [issue.to_dict() for issue in report.issues],
            "flagged_recording_details": flagged_recording_details,
        }
    )


def audit_streaming_replay(
    session_dir: str,
    recording_name: str,
    model_name: str = "model.npz",
    alpha: float = 0.5,
    min_confidence: float = 0.45,
    min_dwell: int = 1,
) -> dict[str, Any]:
    """Tool 3: Replay a recording through StreamingSession using a saved .npz model."""
    rec_path = _resolve_session_file(session_dir, recording_name)
    model_path = _resolve_session_file(session_dir, model_name)

    recording = np.load(rec_path)
    model = myoe.load_numpy_model(model_path)
    metrics = _replay_recording_with_model(
        model,
        recording,
        alpha=float(alpha),
        min_confidence=float(min_confidence),
        min_dwell=int(min_dwell),
    )
    return sanitize_for_json(
        {
            "recording_name": recording_name,
            "model_name": model_name,
            **metrics,
        }
    )


def simulate_personalization(
    session_dir: str,
    mode: str = "fast",
    num_threads: int = 2,
) -> dict[str, Any]:
    """Tool 4: Safety-gated in-memory MyoE personalization simulation (never overwrites disk)."""
    if mode not in ("fast", "standard"):
        raise ValueError(f"Unsupported personalization mode {mode!r}; expected 'fast' or 'standard'")

    root = Path(session_dir).resolve()
    _, entries, recordings, labels = _load_calibration_manifest(root)

    # SAFETY GATE FIRST: inspect every calibration recording for signal errors.
    error_recordings: list[dict[str, Any]] = []
    flagged_channels: set[int] = set()
    for idx, (entry, rec) in enumerate(zip(entries, recordings)):
        rec_report = myoe.assess_recording_quality(rec)
        if rec_report.status == "error":
            flagged_channels.update(rec_report.flagged_channels)
            error_recordings.append(
                {
                    "recording_index": idx,
                    "file": entry["file"],
                    "label": int(entry["label"]),
                    "flagged_channels": list(rec_report.flagged_channels),
                    "issue_codes": [iss.code for iss in rec_report.issues if iss.severity == "error"],
                }
            )

    if error_recordings:
        return sanitize_for_json(
            {
                "refused": True,
                "reason": "calibration_signal_error",
                "error_recordings": error_recordings,
                "flagged_channels": sorted(flagged_channels),
            }
        )

    # Secondary safety gate: ensure calibration class coverage is valid for personalization.
    pre_cal = myoe.assess_calibration_quality(recordings, labels)
    if pre_cal.status == "error":
        return sanitize_for_json(
            {
                "refused": True,
                "reason": "calibration_coverage_error",
                "missing_gestures": list(pre_cal.missing_gestures),
                "issues": [iss.to_dict() for iss in pre_cal.issues if iss.severity == "error"],
                "flagged_channels": sorted(flagged_channels),
            }
        )

    # Select one trial per gesture 1..16 (39 windows each -> 624 total) as required by myoe.personalize.
    base_model = myoe.load_pretrained()
    selected_indices: list[int] = []
    seen_gestures: set[int] = set()
    for idx, label in enumerate(labels.tolist()):
        if label not in seen_gestures and 1 <= label <= 16:
            seen_gestures.add(label)
            selected_indices.append(idx)

    windows_list: list[np.ndarray] = []
    win_labels_list: list[np.ndarray] = []
    for idx in selected_indices:
        wins = myoe.preprocess(recordings[idx], feature_set=base_model.feature_set)
        windows_list.append(wins)
        win_labels_list.append(np.full(len(wins), int(labels[idx]), dtype=np.int64))

    windows = np.concatenate(windows_list, axis=0)
    win_labels = np.concatenate(win_labels_list, axis=0)

    t0 = time.perf_counter()
    personalized = myoe.personalize(
        base_model,
        windows,
        win_labels,
        mode=mode,
        num_threads=int(num_threads),
    )
    elapsed_s = time.perf_counter() - t0

    post_cal = myoe.assess_calibration_quality(recordings, labels, model=personalized)

    post_replay: dict[str, Any] | None = None
    trial_path = root / "trial.npy"
    if trial_path.is_file():
        trial_rec = np.load(trial_path)
        post_replay = _replay_recording_with_model(personalized, trial_rec)

    return sanitize_for_json(
        {
            "refused": False,
            "mode": mode,
            "elapsed_s": round(elapsed_s, 3),
            "post_calibration_status": post_cal.status,
            "mean_cosine_margin": _round_opt(post_cal.mean_cosine_margin, 4),
            "separability_threshold": _round_opt(post_cal.separability_threshold, 4),
            "post_replay": post_replay,
        }
    )


def search_emg_protocol(query: str, top_k: int = 3) -> dict[str, Any]:
    """Tool 5: Search curated local EMG fitting and MyoE QA protocols via BM25."""
    results = _bm25_search(query, top_k=int(top_k))
    return sanitize_for_json(
        {
            "query": query,
            "results": results,
        }
    )
