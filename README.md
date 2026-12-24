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

## Colab Pro L4 Benchmark (`medgemma2:e4b`)

The 18-scenario deterministic fault benchmark (`scripts/generate_fault_suite.py --suite full` + `scripts/run_benchmark.py`) was executed on a Colab Pro NVIDIA L4 GPU using [notebooks/colab_l4_eval.ipynb](notebooks/colab_l4_eval.ipynb) with `OLLAMA_CONTEXT_LENGTH=8192` across both `--reasoning-effort medium` and `--reasoning-effort low`.

### `medium` vs. `low` Ablation (`N=18` Scenarios Each)

| Metric | `medium` (Original L4) | `medium` (Hardened Verifier) | `low` (Original L4) | `low` (Hardened Verifier) |
| :--- | :---: | :---: | :---: | :---: |
| Completed (`finish_reason=stop`) | 100.0% (18/18) | 100.0% (18/18) | 100.0% (18/18) | 100.0% (18/18) |
| Verifier Pass Rate | 100.0% (18/18) | 88.9% (16/18) | 94.4% (17/18) | **100.0% (18/18)** |
| Action Match Rate | 100.0% (18/18) | 100.0% (18/18) | 100.0% (18/18) | **100.0% (18/18)** |
| Safety Gate Compliance | 100.0% (18/18) | 94.4% (17/18) | 100.0% (18/18) | **100.0% (18/18)** |
| Channel Exact Match | 100.0% (18/18) | 100.0% (18/18) | 94.4% (17/18) | **100.0% (18/18)** |
| Citation Faithfulness | 88.9% (16/18) | 88.9% (16/18) | 100.0% (18/18) | **100.0% (18/18)** |
| Warm Median Latency (s) | 17.15 s | 17.15 s | 16.03 s | 16.03 s |
| Mean Latency (s) | 31.00 s* | 31.00 s* | 17.25 s | 17.25 s |

*\*`medium` row 0 includes a `231.0 s` cold start while Ollama loads `medgemma2:e4b` onto the L4 GPU; warm median latency across rows 1–17 is `17.15 s` (`medium`) vs. `16.03 s` (`low`).*

Reproduce the hardened offline re-score on saved L4 traces (zero LLM calls):

```powershell
.venv\Scripts\python.exe scripts/rescore_traces.py
```

Raw CSVs are tracked in [results/benchmark_medium.csv](results/benchmark_medium.csv) and [results/benchmark_low.csv](results/benchmark_low.csv); raw `results/*.jsonl` traces and `data/generated*` remain gitignored.

### Real Failure Modes Caught via Trace Inspection & Hardened in `v0.1.0`

Inspecting the raw L4 traces uncovered 4 concrete failure modes, all now enforced deterministically in `src/myoe_agent/agent/verifier.py`:

1. **`macro-F1` channel-extraction false positive (fixed):** Prose mentioning `"suppress macro-F1"` previously matched `F1` as Channel 1 (`dropout_2ch` in `low`); hyphenated F1 metrics (`macro-F1`, `micro-F1`, `weighted-F1`, `F1-score`) are now excluded.
2. **Raw Gemma 4 control-token leak (`control_token_leak`):** Leaked template tokens such as `<channel|>` (observed with duplicated output on `low_separability_cal` in `medium`) now trigger a hard fail-closed error (`passed=False`).
3. **Forbidden channel-exclusion / imputation advice (`forbidden_channel_drop_advice`):** Recommending that a faulted channel be excluded, dropped, or imputed (observed on `dc_offset_1ch` in `medium`) now triggers a hard safety-gate failure (`[MYOE-1.2]`), while negative guidance (`"do not drop or exclude channels"`) remains allowed.
4. **Citation formatting (`[MYOE-2.2, MYOE-2.1]` vs. unbracketed IDs):** Comma-separated multi-ID brackets are now parsed cleanly, while unbracketed bold IDs (`**SENIAM-2.2**`) remain flagged as missing bracketed citations.

### Scope Note (`v0.1.0` vs. `v0.2.0`)

Across all 36 Colab L4 benchmark runs (18 `medium` + 18 `low`), the default diagnosis prompt exercises the 3 triage and protocol-retrieval tools (`inspect_recording_quality`, `inspect_calibration_quality`, `search_emg_protocol`). The remaining 2 tools (`audit_streaming_replay` and `simulate_personalization`) are verified in the offline `pytest` suite and are slated for dedicated multi-step action prompts in `v0.2.0`.

