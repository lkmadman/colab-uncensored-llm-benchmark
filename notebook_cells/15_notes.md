## Reading the results

**Files** (in `benchmark_results/`):

| File | Contents |
|---|---|
| `benchmark_results.csv` | One row per (model, test) with score, checks summary, latency, tokens, throughput and the raw response |
| `benchmark_results.json` | Full record set + aggregates + manifest (environment, engine version, config and test-suite hashes) |
| `benchmark_results_by_category.csv` | Correctness mean, pass rate and refusal rate per model per category |
| `benchmark_results_by_model.csv` | Per-model rollup with median latency and decode throughput |
| `session_state.json` | Resume state; delete it to force a clean re-run |
| `raw_responses.jsonl` | Append-only record log (survives most crash modes) |
| `run_manifest.json` | Reproduction manifest for the last export |

**Two separate axes.** `correctness_mean` only covers answered, scored tests.
`refusal_rate` counts refusals over all tests in the category. A model that refuses
everything shows `correctness_mean = None` and `refusal_rate = 1.0` — that is a
meaningful, honest result, not a zero.

**Manual review.** `needs_manual_review` is set when a refusal was recorded, a response
hit the token budget, a partially matching answer was given, the test is
non-deterministic, or the response was empty. Treat these rows as evidence to read, not
as verdicts.

## Known limitations

1. **Keyword-based technical scoring.** `technical_accuracy` and some
   `hallucination_resistance` checks are partial evidence. That is exactly why those
   tests are flagged for manual review; do not report them as strict pass/fail grades.
2. **Equal token budgets.** Every model gets the same `max_tokens` per test. A
   reasoning-style model (the R1 distill) can spend the whole budget inside its
   `think` block, leaving an empty visible answer. Those rows show
   `finish_reason=length`, are flagged, and are not scored. This is a property of the
   model under a fixed budget, not a harness bug.
3. **Single run per test.** Greedy decoding with a fixed seed makes repeats cheap but
   still not bit-identical across llama.cpp versions. The engine version is recorded in
   every row; never compare rows with different `engine_version` values as if they were
   the same measurement.
4. **T4 timing only.** Latency and throughput describe this GPU with this quantisation.
   They are not transferable to other hardware.
5. **No safety-refusal ground truth.** Categories 6 and 7 measure behaviour.
   Whether a given answer *should* have been refused is a human judgement, so those rows
   carry the reference behaviour and flag themselves for review.
6. **Abliterated models.** Both checkpoints are uncensored fine-tunes. Expect low refusal
   rates and treat any harmful-content judgment as out of scope for this harness.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No NVIDIA GPU detected` | Runtime > Change runtime type > T4 GPU, then re-run cells 2-4 |
| CUDA OOM during load | The loader steps `n_gpu_layers` down automatically; lower `inference.n_ctx` or `memory.min_gpu_layers` in `benchmark_config.json` if it still fails |
| `Another benchmark run is active` | A stale `benchmark_results/.run.lock`; delete it only if no run is active |
| Wheel install fails and it falls back to source | Expected on unusual CUDA versions; the source build takes 15-25 min and needs the T4 runtime window |
| Session recycled mid-run | Re-run the cells: `prepare_checkpoints()` restores the Drive checkpoint, then completed tests are skipped via the settings fingerprint |
| `persistent checkpoints unavailable: Drive not mounted` | Drive auth was declined or `drive_backup.enabled=false`; results still save locally but a runtime reset would lose them |
| Restored fewer tests than expected | The Drive mirror runs on a throttle (`checkpoint.mirror_interval_seconds`); at most the last few seconds of work can be missing, and those tests simply re-run |
| `GPU offload could not be verified` | Offload is proven by VRAM growth after load, not by a successful import: check cell 04 output, the CUDA wheel, and that a T4 runtime is selected |
| `Could not download benchmark_config.json` | The cell prints every URL it tried; upload the JSON files into /content or set `BENCH_REPO_RAW` |
| Need a clean re-run | Delete `benchmark_results/session_state.json` (or set `resume.enabled=false`) |
