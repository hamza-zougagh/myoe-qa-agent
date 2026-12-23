# Curated Surface EMG Fitting & MyoE Signal-QA Protocol Guidelines

> Research-only offline signal-QA reference for 16-channel forearm sEMG acquisition (2,048 Hz) and MyoE v0.3.0 personalization.

## [SENIAM-1.1] Skin Preparation and Electrode-Skin Impedance Check
Before recording calibration or evaluation trials, clean the forearm skin over all 16 electrode sites with alcohol wipes and allow it to dry completely to reduce skin-electrode contact impedance. Confirm firm, uniform contact across the forearm ring and check the reference/ground electrode placement over an electrically neutral bony landmark (such as the styloid process or olecranon). High or uneven contact impedance is the most common preventable cause of noisy baselines, power-line interference, and inter-channel amplitude mismatch.

## [SENIAM-1.2] Detached or Flatlined Electrode Troubleshooting
When a channel reports `channel_dropout` (RMS < 0.002 mV), `low_relative_rms` (< 0.10x median RMS), or `channel_flatline` (flatline fraction > 25%), treat the channel as physically detached, open-circuit, or shorted. Physically inspect the specific 1-indexed forearm channel lead, snap connector, cable strain relief, and skin-electrode interface. Re-seat or replace the electrode, verify live signal deflection during a gentle voluntary contraction, and re-record the affected trial before any software adaptation.

## [SENIAM-2.1] High-Impedance, 50-60 Hz Power-Line, and Spike Artifact Inspection
When a channel reports `high_relative_rms` (> 6.0x median RMS) or streaming `rail_spike` flags, suspect poor electrode contact, loose lead wiring, electrostatic discharge, or strong 50-60 Hz mains coupling on a high-impedance site. Inspect the affected 1-indexed channel lead and reference electrode, eliminate cable tug or movement artifacts, re-prepare the skin site, and re-acquire the recording once the anomalous channel amplitude returns within normal bounds relative to neighboring channels.

## [SENIAM-2.2] Rail Clipping and Amplifier Gain Saturation
When a channel triggers `rail_clipping` (rail-plateau fraction > 5%), the front-end amplifier or ADC is saturating at its positive or negative supply rails during strong contractions or motion artifacts. Rail clipping is an advisory warning that distorts waveform peaks and RMS/waveform-length features. Reduce amplifier gain if adjustable, check for loose electrode movement causing large voltage excursions, and instruct the user to perform sub-maximal, comfortable contractions during calibration.

## [SENIAM-2.3] Elevated DC Offset and Baseline Drift
When a channel triggers `elevated_dc_offset` (DC-to-RMS ratio > 0.05), suspect electrode half-cell polarization imbalance, sweat buildup, motion-induced baseline wander, or a missing/misconfigured hardware high-pass filter. Wipe excess moisture, verify reference electrode contact, allow the electrode-skin interface to stabilize for 30-60 seconds, and verify that AC coupling or baseline removal is properly configured in the acquisition hardware before re-recording.

## [FIT-1.1] Socket Rotation and Electrode Shift Triage
If all 16 channels pass raw signal quality checks (`status="ok"`) yet streaming replay exhibits elevated abstention rate, low mean confidence, high flip rate, or systematic class confusion, suspect socket donning rotation, axial electrode shift, or wrist/forearm posture change rather than an electrical hardware fault. Inspect cuff or socket alignment marks on the forearm; if alignment is stable and signals are clean, software recalibration with fresh calibration trials is an appropriate remediation path.

## [FIT-1.2] Mandatory Physical Socket Refit Before Software Adaptation
Whenever signal quality inspection reports `status="error"` (including channel dropout, flatline, low relative RMS, high-impedance spike, or non-finite samples), physical electrode inspection, re-seating, or socket refit is mandatory BEFORE attempting software personalization or recalibration. Do not rely on model adaptation to compensate for broken or detached hardware channels; resolve the physical contact fault first and re-collect clean recordings.

## [FIT-2.1] Multi-Class Calibration Coverage and Repetition Balance
MyoE personalization requires complete coverage across all 16 gesture classes (integer labels 1 through 16), with one 5-second trial per gesture (yielding 39 windows per gesture and 624 calibration windows total for 1-shot adaptation). Missing gesture classes (`missing_gestures`) produce a calibration `status="error"` and block personalization; uneven repetition counts (`unbalanced_repetitions`) produce a warning and should be balanced by collecting equal repetitions per gesture.

## [FIT-2.2] Low Calibration Separability Remediation
When `assess_calibration_quality` with a personalized model reports `low_embedding_separability` (mean cosine margin below 0.20 for 1-shot or below 0.12 for multi-shot calibration), the recorded contractions overlap in feature space even if raw channels are electrically intact. Coach the user to produce distinct, steady, repeatable contractions held cleanly across the 0.5-4.5 s analysis window, avoid premature relaxation or co-contraction, and re-record confused gesture classes.

## [MYOE-1.1] Global Window RMS Normalization Sensitivity
MyoE preprocessing normalizes each 200 ms window using a global RMS denominator across all 16 channels (`log1p(rms_bins / q_rms)` and `log1p(wl_bins / q_wl)`). Because normalization is coupled across channels, a single detached/dropout channel collapses macro-F1 by approximately -0.42 to -0.53, and a single 10x high-impedance spike channel collapses macro-F1 by approximately -0.55 to -0.69 by suppressing all healthy channels. Therefore, software recalibration MUST be refused whenever any recording has `status="error"`.

## [MYOE-1.2] Diagnostic-Only Safety Boundary
MyoE quality checks and `myoe-qa-agent` operate under a strict diagnostic-only safety boundary: never silently drop, zero-fill, interpolate, or impute faulted channels to force a recording through preprocessing or personalization. All channel indices reported to users and clinicians must remain exact 1-indexed forearm channel numbers (F1 through F16) matching `flagged_channels` from `myoe.assess_recording_quality`.

## [MYOE-2.1] Fast Personalization Mode Guidance
Use `mode="fast"` (1,000 full-encoder Adam updates with truncated 2,000-step cosine schedule, ~6-8.5 s on CPU) for interactive 1-shot recalibration, quick donning-shift recovery, or exploratory feasibility audits after confirming all calibration recordings have `status != "error"`. Fast mode provides rapid turnaround while preserving the verified source encoder starting point and L-BFGS-B head refit.

## [MYOE-2.2] Standard Personalization Mode Guidance
Use `mode="standard"` (2,000 full-encoder Adam updates with full warmup-cosine schedule, ~13-19 s on CPU) when higher final accuracy is prioritized or when preparing a persisted user model from clean, well-separated calibration trials. Like fast mode, standard personalization must only be executed after passing the calibration signal-quality safety gate.

## [MYOE-3.1] ContinuousPredictor Streaming Defaults and Jitter Suppression
For real-time or replayed streaming inference via `ContinuousPredictor` or `StreamingSession`, use the validated defaults: causal logit exponential moving average `smoothing_alpha=0.5`, maximum-probability confidence abstention `min_confidence=0.45`, and `min_dwell=1` for lowest latency. If streaming audit reveals high `flip_rate` (rapid label chatter) despite acceptable confidence and clean signals, increase `min_dwell=2` to suppress transient single-window jitter.
