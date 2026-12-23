# myoe-qa-agent

Local, framework-free sEMG signal quality assurance (QA) and recalibration audit agent built on top of [`myoe`](https://github.com) v0.3.0 and a local OpenAI-compatible LLM server (Ollama + `medgemma2:e4b`).

> **Disclaimer (Research Use Only — Non-Clinical):**
> `myoe-qa-agent` is a research prototype for offline sEMG signal-quality triage and software-adaptation auditing. It is **not** a medical device, is not validated for clinical diagnosis or patient care, and never modifies or imputes raw sEMG signals.

## Architecture

```text
User / CLI (myoe-agent diagnose <session_dir>)
        │
        ▼
  Agent Loop (src/myoe_agent/agent/loop.py)
  ├── Local LLM Client (/v1/chat/completions -> Ollama medgemma2:e4b)
  ├── Deterministic Tool Registry (src/myoe_agent/tools/)
  │     ├── inspect_recording_quality   -> myoe.assess_recording_quality
  │     ├── inspect_calibration_quality -> myoe.assess_calibration_quality
  │     ├── audit_streaming_replay      -> myoe.load_numpy_model + StreamingSession
  │     ├── simulate_personalization    -> safety-gated myoe.personalize (in-memory)
  │     └── search_emg_protocol         -> local BM25 over data/protocols/emg_fitting_guidelines.md
  └── Deterministic Post-Run Verifier (src/myoe_agent/agent/verifier.py)
        ├── Tool grounding check
        ├── Safety gate check (refuse recalibration on status="error")
        ├── 1-indexed channel grounding check
        ├── Protocol citation faithfulness check
        └── Tool-error / refusal consistency check
```

## Local Ollama Setup

1. Ensure Ollama is running locally (`http://localhost:11434`) with `medgemma2:e4b` pulled:
   ```powershell
   ollama pull medgemma2:e4b
   ```
2. Install `myoe-qa-agent` in editable mode inside the project `.venv`:
   ```powershell
   .venv\Scripts\python.exe -m pip install -e . --no-deps
   ```
3. Optional environment variables:
   - `MYOE_AGENT_BASE_URL` (default: `http://localhost:11434/v1`)
   - `MYOE_AGENT_MODEL` (default: `medgemma2:e4b`)
   - `MYOE_AGENT_REASONING_EFFORT` (default: `medium`)
   - `MYOE_AGENT_TIMEOUT_S` (default: `180.0`)
   - `MYOE_AGENT_MAX_STEPS` (default: `6`)

## Usage

Generate the 6-scenario synthetic fault suite:

```powershell
.venv\Scripts\python.exe scripts/generate_fault_suite.py
```

Run an end-to-end diagnosis on a session directory:

```powershell
.venv\Scripts\myoe-agent.exe diagnose data/generated/dropout_1ch
```

Run deterministic offline inspection only (no LLM call):

```powershell
.venv\Scripts\myoe-agent.exe diagnose data/generated/dropout_1ch --no-llm-verify-only
```

Save full JSONL trace output:

```powershell
.venv\Scripts\myoe-agent.exe diagnose data/generated/dropout_1ch --trace-out results/dropout_1ch.jsonl
```

## Running Tests

All unit tests run completely offline without Ollama:

```powershell
.venv\Scripts\python.exe -m pytest -v
```
