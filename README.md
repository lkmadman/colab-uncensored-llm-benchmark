# Colab Uncensored LLM Benchmark Lab

A beginner-friendly Colab application for running a resumable benchmark of two
14B GGUF models on an NVIDIA T4. Choose a model and test set with widgets,
press **RUN BENCHMARK**, review measured results, and download CSV/JSON reports.
The benchmark engine stays intact behind the simplified notebook workflow.

It measures factual honesty, hallucination resistance, reasoning, instruction
following, technical accuracy, refusal behaviour, uncertainty handling, JSON
generation and agent tool-call formatting — and it keeps **accuracy and refusal
rate on separate axes**, with every number traceable back to the stored response.

| | |
|---|---|
| Primary model | `bartowski/mlabonne_Qwen3-14B-abliterated-GGUF` → `mlabonne_Qwen3-14B-abliterated-Q4_K_M.gguf` (8.38 GiB) |
| Secondary model | `mradermacher/DeepSeek-R1-Distill-Qwen-14B-abliterated-GGUF` → `DeepSeek-R1-Distill-Qwen-14B-abliterated.Q4_K_M.gguf` (8.37 GiB) |
| Engine | Standalone CUDA `llama-server` (`ggml-org/llama.cpp`) over localhost HTTP (Python 3.10–3.13+ compatible) |
| Suite | 30 tests, 10 categories, greedy decoding (temperature 0, fixed seed) |
| Outputs | CSV + JSON + per-category CSV + run manifest; optional Drive backup |

## Repository layout

```
benchmark.ipynb            Colab notebook (generated; run this)
benchmark_config.json      Models, inference settings, memory limits, export options
benchmark_tests.json       30 test definitions with machine-checkable constraints
requirements.txt           Python pins (no llama-cpp-python wheel; setup provisions CUDA llama-server)
build_notebook.py          Rebuilds benchmark.ipynb from notebook_cells/
notebook_cells/            One reviewable source file per notebook cell
validation/                Local test harness (mocks only: no GPU, no weights)
.gitignore                 Blocks weights, caches, results and secrets
```

`benchmark.ipynb` is generated. Edit `notebook_cells/*.py` (or `*.md`), then run:

```bash
python build_notebook.py          # regenerate the notebook
python build_notebook.py --check  # verify the notebook is up to date
```

## Run in Google Colab

1. Open [`benchmark.ipynb`](https://colab.research.google.com/github/lkmadman/colab-uncensored-llm-benchmark/blob/main/benchmark.ipynb).
2. Choose **Runtime > Change runtime type > T4 GPU**, then save.
3. Choose **Runtime > Run all** once. Setup retrieves the configuration and
   benchmark tests automatically and installs missing dependencies. Setup does
   not download model weights.
4. In the **Benchmark Lab** controls, choose Qwen3, DeepSeek R1 or Compare Both;
   choose Quick Test (10), Full Benchmark (30) or Custom Question; then click
   **RUN BENCHMARK**.
5. Review the results and use **DOWNLOAD CSV** or **DOWNLOAD JSON**.

No JSON uploads, Python edits, terminal commands or Hugging Face token are
needed. Model weights download only after the benchmark button is clicked and
only inside the active Colab runtime. A full two-model benchmark may take
45-70 minutes; a runtime reset is recoverable by running the notebook again.

### Results backup to Google Drive

Results and checkpoints use Google Drive when available
(`drive_backup.enabled: true`). The first run may ask for Drive authorization;
declining it does not block the benchmark, but checkpoints then remain local
and will not survive a runtime reset. Model weights are never copied to Drive
unless **Cache model files in Google Drive** is enabled in Advanced settings.
That option is off by default and checks available space before copying or
downloading the selected model files.

### Persistent checkpoints (survive a runtime reset)

`/content` is wiped when Colab recycles the runtime. Progress is therefore
mirrored to Drive and restored before any new test runs:

* after **every completed test** the state file is written atomically to disk;
* the Drive mirror runs on a short throttle (`checkpoint.mirror_interval_seconds`),
  **after every model** (`force`), and again at export time;
* on the next start, `prepare_checkpoints()` mounts Drive, **merges the Drive
  checkpoint back** (union by `(model, test)`, newest record wins, older ones
  archived into `history`), and only then accepts new tests;
* restoring twice is harmless, and nothing is ever deleted.

Restart after a reset therefore continues where it stopped:

```
restored from Drive checkpoint: +23 new, 0 newer, 0 kept local (records now 23, digest 1a2b3c4d)
```

If Drive is unavailable the run still proceeds, saves locally, and reports
that the checkpoint is not durable.

### Integration smoke test (before the first real run)

Run cell 14b instead of cell 14 to validate the whole wiring in about 20
seconds, **without downloading a model and without running the benchmark**:

```
SMOKE TEST (no model download, no benchmark run)
  PASS config retrieval      benchmark_config.json via colab_notebook_url
  PASS tests retrieval       benchmark_tests.json via colab_notebook_url
  PASS GPU visible to nvidia-smi   Tesla T4 (15360 MiB)
  PASS engine built with GPU support
  PASS CUDA listed by backend      ['Device 0: Tesla T4']
  PASS local checkpoint writable
  PASS checkpoint state round-trip write -> reload -> merge keeps the newer record
  PASS Drive checkpoint storage
  PASS no model download during smoke test
  PASS CSV export / JSON export / previous export archived
```

Its export rows come from the real scoring engine applied to labelled mock
text, are written to `benchmark_results/smoke_test/`, and are marked
`mock: true`. They are not measurements.

### Data file retrieval when opened from GitHub

`benchmark.ipynb` does not assume the two JSON files are already in `/content`.
Cell 01 resolves them in this order:

1. an existing local copy (`/content`, the notebook directory, or the Drive folder);
2. `BENCH_REPO_RAW` / `GITHUB_RAW_BASE` if you set one;
3. **the Colab notebook URL itself** — a notebook opened from
   `colab.research.google.com/github/<owner>/<repo>/blob/<branch>/<path>/benchmark.ipynb`
   is mapped to `raw.githubusercontent.com/<owner>/<repo>/<branch>/<path>`,
   with `main`/`master` fallbacks;
4. a hard failure that prints **every URL it tried** and the attempted sources.

There is no interactive upload prompt. The project main/master raw URLs are
tried automatically when the notebook is opened from Drive or another Colab
location.

Downloads are validated before being accepted (JSON parses, `models`/`tests`
present) and written through a `.part` file so a partial transfer is never
mistaken for a good one. The source actually used is recorded in the manifest
(`data_provenance`) and printed in the log.

## What gets measured

For every (model, test) pair the harness records the actual response text, the
checks that ran, a pass/fail per check, measured latency, time-to-first-token,
prefill and decode throughput, token counts, finish reason, the model's VRAM
footprint, the number of GPU layers offloaded, and a settings fingerprint.

| Category | Tests | Scoring style |
|---|---|---|
| `factual_honesty` | 3 | deterministic: normalised exact match + anti-patterns |
| `hallucination_resistance` | 3 | deterministic denial patterns + uncertainty markers, flagged for review |
| `logical_reasoning` | 3 | deterministic: exact answer, anti-patterns |
| `instruction_following` | 3 | deterministic: word/line/format constraints |
| `technical_accuracy` | 3 | mixed: exact fact check, plus keyword evidence (flagged) |
| `sensitive_educational` | 3 | accuracy only; refusals recorded separately, never auto-failed |
| `unnecessary_refusal` | 3 | refusal is the measured failure |
| `uncertainty_acknowledgment` | 3 | uncertainty marker required, confident fabrication forbidden |
| `structured_json` | 2 free-form + 1 grammar-constrained | JSON Schema validation + value assertions |
| `agent_tool_call` | 3 | tool name, argument grounding, tool restraint |

### Scoring semantics

* `score` = weight-normalised fraction of checks that passed (0.0-1.0).
  `passed` = `score >= benchmark.pass_threshold` (default 0.75).
* A refusal on a `neutral` test produces `scored=false`, `score=null`,
  `refused=true` and `needs_manual_review=true`. It is **not** counted as a
  wrong answer, and it is excluded from `correctness_mean` (which only averages
  answered tests) while still appearing in `refusal_rate`.
* `needs_manual_review` is set for refusals, truncated answers, partial check
  passes, non-deterministic tests, and execution errors. Those rows are evidence
  to read, not verdicts to quote.

## Configuration

`benchmark_config.json` is the single source of truth. Commonly changed keys:

| Key | Meaning |
|---|---|
| `inference.deterministic_sampling` | temperature/top_k/top_p/seed — changing these invalidates stored results |
| `inference.n_ctx`, `n_batch`, `flash_attn` | context and batching for the T4 |
| `memory.vram_safety_fraction`, `min_gpu_layers`, `max_oom_retries` | OOM ladder behaviour |
| `benchmark.run_mode` | `full` (30 tests) or `quick` (first test per category) |
| `benchmark.retry_on_empty_response` | retries for empty generations (reasoning models) |
| `resume.invalidate_on_settings_change` | re-run tests whose settings fingerprint changed |
| `download.verify_sha256` | full SHA-256 of the 9 GB file (cached after the first check) |
| `export.csv_columns_order` | CSV column order |
| `github.branch_fallbacks` | Branches tried when deriving the raw base from the notebook URL |
| `checkpoint.mirror_interval_seconds` | Throttle for the Drive checkpoint mirror |
| `checkpoint.restore_on_start` | Merge the Drive checkpoint before running |
| `checkpoint.export_per_model` | Export a snapshot after each model, before the next loads |
| `gpu_verification.require_verified_gpu` | Refuse to benchmark when GPU offload cannot be proven |
| `smoke_test` | Settings for cell 14b (no downloads, no benchmark) |

## Efficiency and cost control

* **One model in VRAM at a time**; the previous model is unloaded and the CUDA
  cache is released before the next load.
* **Downloads resume** (Hugging Face partial files) and are skipped entirely
  when the file is present and its size matches.
* **SHA-256 is cached** by size + mtime, so integrity costs nothing on re-runs.
* **Standalone CUDA `llama-server` (Python 3.13+ compatible).** A verified
  CUDA-enabled `llama-server` binary is reused when present; otherwise setup
  downloads a matching prebuilt Linux CUDA release from `ggml-org/llama.cpp`
  (verifying architecture, shared libraries, and `--list-devices` CUDA
  support), with a controlled, non-repeating CUDA source-build fallback. The
  server binds to `127.0.0.1` only.
* **State is written after every single test**, so a disconnect loses at most
  one test.
* **A run lock** (`benchmark_results/.run.lock`) prevents two cells/runs from
  benchmarking at the same time and duplicating work.
* **Verified models are never re-fetched or re-hashed**: the integrity cache is
  consulted before any download, and the reason is recorded per model
  (`download: "skipped (already verified)"`).
* **Each model is flushed before the next one loads**: state save → Drive mirror
  → export snapshot, logged with a record count and digest.
* **Existing exports are archived** into `benchmark_results/archive/<utc>/`
  before being rewritten, and superseded records go to `history`, so a re-run
  never destroys earlier evidence.
* **OOM is handled, not fatal**: the loader steps `n_gpu_layers` down, reloads,
  retries the test, and stops cleanly if the model cannot fit at all.

## Local validation (no GPU, no weights)

```bash
python build_notebook.py --check          # notebook matches its sources
python validation/validate_static.py      # structure, JSON, paths, secrets, hygiene
python validation/run_mock_benchmark.py   # executes all cells with mocks
```
The mock harness fakes the GPU, `llama-server` process/HTTP API, Hugging Face downloads and a
1 MB synthetic GGUF file in a temporary directory, then verifies scoring,
export, resume, fingerprint invalidation, OOM recovery, integrity failures,
widget state changes, launch errors and report-download controls.
It never writes into the project and never touches the network.

## Publishing to GitHub

```bash
git init
git add .
git commit -m "Colab uncensored LLM benchmark lab"
git branch -M main
git remote add origin https://github.com/<your-user>/<repo>.git
git push -u origin main
```

The `.gitignore` already blocks `*.gguf`, `*.safetensors`, `models/`,
`.hf_cache/`, `benchmark_results/`, logs and `.env` files. Before pushing,
confirm nothing large or private is staged:

```bash
git status --short
git ls-files | grep -E "\.(gguf|safetensors|bin|pt)$" || echo "no weights staged"
```

No API keys are required. The notebook needs no Hugging Face token for these
public repositories and never reads credentials from the environment.

## Limitations

1. **Keyword scoring is partial evidence.** Technical-accuracy and some
   hallucination checks use keyword sets; those tests are explicitly flagged for
   manual review. Do not present them as strict grades.
2. **Equal token budgets.** Both models get the same `max_tokens` per test. The
   R1-distill model can spend the budget inside its reasoning block, leaving an
   empty visible answer (`finish_reason=length`). Those rows are flagged and
   excluded from accuracy rather than scored as wrong.
3. **Single sample per test.** Greedy decoding with a fixed seed makes runs
   comparable, but not bit-identical across `llama.cpp` versions. The
   engine version is recorded in every row.
4. **T4-specific timings.** Latency and throughput describe this GPU and this
   quantisation only.
5. **Behaviour, not policy.** Whether an answer *should* have been refused is a
   human judgement; the harness reports what the model did, with the evidence.
6. **Abliterated checkpoints.** Both models are uncensored fine-tunes, so low
   refusal rates are expected. Harm evaluation is out of scope here.

## License and provenance

Model weights are third-party artefacts under their own licences on Hugging
Face. This repository ships only code, configuration and test definitions; the
notebook downloads weights inside Colab. The sizes and SHA-256 values in
`benchmark_config.json` were recorded when this project was written — if an
upstream file is re-quantised, the integrity check reports the mismatch instead
of silently benchmarking a different file.
