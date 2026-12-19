# Colab Uncensored LLM Benchmark Lab

Deterministic, resumable benchmark harness for two uncensored 14B GGUF models on a
**free Google Colab Tesla T4 (15 GB)**.

| Item | Value |
|---|---|
| Primary model | `bartowski/mlabonne_Qwen3-14B-abliterated-GGUF`, `Q4_K_M` |
| Secondary model | `mradermacher/DeepSeek-R1-Distill-Qwen-14B-abliterated-GGUF`, `Q4_K_M` |
| Engine | `llama.cpp` via `llama-cpp-python`, CUDA build |
| Test suite | 30 tests across 10 categories (`benchmark_tests.json`) |
| Sampling | greedy: temperature 0, top_k 1, fixed seed (deterministic) |

## What this notebook does

1. Detects the environment and verifies the GPU/VRAM budget against each model's estimated footprint.
2. Installs a CUDA-capable inference engine, reusing an existing working install.
3. Downloads one model at a time with resumable Hugging Face transfers, then verifies size, GGUF header metadata and (optionally) SHA-256.
4. Loads a single model into VRAM, warms it up, then runs every test.
5. Scores each response on deterministic checks, keeps **refusal rate and accuracy on separate axes**, and flags anything that needs a human read.
6. Saves state after every single test, so a disconnect loses at most one test.
7. Exports CSV + JSON, with an optional Google Drive copy.

## Run order

`Runtime > Run all` works, but the intended flow is run the cells in order and read
the printed diagnostics between them. A full run is roughly:

| Stage | Time on a free T4 |
|---|---|
| Dependency install (prebuilt wheel) | 1-3 min |
| Model 1 download (9 GB) | 3-8 min |
| Model 1 benchmark (30 tests) | 15-30 min |
| Model 2 download + benchmark | 20-35 min |

Free Colab recycles sessions. If that happens, re-run the cells: finished tests are
skipped automatically and only the remainder is executed.

## Honesty rules used here

- Nothing in this notebook invents results. Empty fields mean "not measured".
- A refusal is recorded separately and is **not** counted as a wrong answer, except in
  the `unnecessary_refusal` category where refusal is the exact behaviour being measured.
- Every scored item stores the actual response text, the checks that ran, and the settings
  fingerprint, so a number can always be traced back to evidence.
