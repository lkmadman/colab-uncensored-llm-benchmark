# =============================================================================
# CELL 11 - Benchmark runner (resume, OOM recovery, save-after-every-test)
# -----------------------------------------------------------------------------
# One model is loaded at a time. Every finished test is persisted immediately,
# so a disconnected Colab runtime loses at most the test that was in flight.
# =============================================================================

def _fallback_layer_plan(model_spec, current_layers):
    """Next smaller n_gpu_layers value after an out-of-memory event."""
    kv = model_spec.get("kv_cache_estimate") or {}
    total_layers = int(kv.get("n_layers", 40))
    if current_layers is None or current_layers < 0:
        start, _ = plan_gpu_layers(model_spec)
        current_layers = total_layers if start < 0 else start
    step = int(cfg_get("memory.layer_reduction_step", 6))
    candidate = int(current_layers) - step
    floor = int(cfg_get("memory.min_gpu_layers", 20))
    if candidate < floor:
        return None
    return min(candidate, total_layers)


def _load_with_oom_ladder(model_spec, n_gpu_layers=None):
    """Load a model, halving the GPU offload on CUDA OOM. Returns (handle, attempts)."""
    attempts = []
    layers = n_gpu_layers
    max_retries = int(cfg_get("memory.max_oom_retries", 2))
    if layers is None:
        layers, reason = plan_gpu_layers(model_spec)
        attempts.append({"n_gpu_layers": layers, "result": "planned", "detail": reason})
    for attempt in range(max_retries + 1):
        try:
            handle = load_model(model_spec, n_gpu_layers=layers)
            attempts.append({"n_gpu_layers": layers, "result": "loaded"})
            handle.load_attempts = attempts
            return handle, attempts
        except Exception as exc:  # noqa: BLE001 - only OOM is retried
            if not is_oom_error(exc):
                attempts.append({"n_gpu_layers": layers, "result": "error",
                                 "detail": str(exc)[:200]})
                raise
            LOG.warning("OOM while loading %s at n_gpu_layers=%s: %s",
                        model_spec["key"], layers, str(exc)[:200])
            attempts.append({"n_gpu_layers": layers, "result": "oom",
                             "detail": str(exc)[:200]})
            free_gpu_memory()
            nxt = _fallback_layer_plan(model_spec, layers)
            if nxt is None:
                raise RuntimeError(
                    "Model {} cannot fit in {} GB of VRAM even with reduced offload. "
                    "Nothing else was run.".format(model_spec["key"], GPU_TOTAL_GB))
            layers = nxt
    raise RuntimeError("Exhausted OOM retries for {}".format(model_spec["key"]))


CHECKPOINT_HOOKS = []          # cell 13 appends the Drive mirror here


def _run_checkpoint_hooks():
    """Call registered mirrors. A mirror failure is logged, never fatal."""
    results = []
    for hook in list(CHECKPOINT_HOOKS):
        try:
            try:
                outcome = hook(force=True)
            except TypeError:
                outcome = hook()
            results.append({"hook": getattr(hook, "__name__", str(hook)),
                            "ok": True, "result": outcome})
        except Exception as exc:  # noqa: BLE001 - checkpointing is best effort
            LOG.warning("checkpoint hook %s failed: %s",
                        getattr(hook, "__name__", hook), str(exc)[:200])
            results.append({"hook": getattr(hook, "__name__", str(hook)),
                            "ok": False, "error": str(exc)[:200]})
    return results


def _checkpoint_after_model(model_key, entry, run_summary):
    """Persist everything one model produced before the next model is loaded.

    Order matters: state save -> Drive mirror -> export snapshot. If any step
    fails the others still run, and the failure is recorded on the run entry.
    """
    saved = {"at_utc": utc_now(), "records": None, "digest": None,
             "state_file": None, "exports": [], "mirrors": [], "errors": []}
    try:
        STATE.save()
        saved["state_file"] = str(STATE.path)
        saved["records"] = len(STATE.records_for())
        saved["digest"] = STATE.records_digest()
    except Exception as exc:  # noqa: BLE001
        saved["errors"].append("state save: {}".format(str(exc)[:160]))
        LOG.error("could not save state after %s: %s", model_key, exc)

    saved["mirrors"] = _run_checkpoint_hooks()

    exporter = globals().get("export_results")
    if cfg_get("checkpoint.export_per_model", True) and callable(exporter):
        try:
            exported = exporter(run_summary=run_summary)
            saved["exports"] = exported.get("files", [])
        except Exception as exc:  # noqa: BLE001
            saved["errors"].append("export: {}".format(str(exc)[:160]))
            LOG.warning("export after %s failed: %s", model_key, exc)

    entry["checkpoint"] = saved
    entry["results_saved_utc"] = saved["at_utc"]
    LOG.info("%s results persisted before the next model loads "
             "(records=%s digest=%s exports=%s)",
             model_key, saved["records"], saved["digest"], len(saved["exports"]))
    return saved


def _record_base(model_spec, test, fingerprint):
    return {
        "run_id": RUN_ID,
        "timestamp_utc": utc_now(),
        "model_key": model_spec["key"],
        "model_label": model_spec.get("label", model_spec["key"]),
        "repo_id": model_spec.get("repo_id"),
        "filename": model_spec.get("filename"),
        "quantization": model_spec.get("quantization"),
        "model_sha256": model_spec.get("sha256"),
        "test_id": test["id"],
        "category": test["category"],
        "category_label": cfg_get("benchmark.category_labels.%s" % test["category"],
                                  test["category"]),
        "deterministic": bool(test.get("deterministic", True)),
        "settings_fingerprint": fingerprint,
        "engine_version": (ENGINE or {}).get("version"),
        "score": None,
        "scored": False,
        "passed": False,
        "refused": False,
        "needs_manual_review": False,
        "error": None,
    }


def _checks_summary(scoring):
    total = scoring.get("checks_total") or 0
    passed = scoring.get("checks_passed") or 0
    failed = [c for c in scoring.get("checks", []) if not c["passed"]]
    if not total:
        return ""
    if not failed:
        return "{}/{} checks passed".format(passed, total)
    detail = "; ".join("{}: {}".format(c["type"], c["detail"]) for c in failed[:2])
    return "{}/{} checks passed | failed -> {}".format(passed, total, detail)


def _build_record(model_spec, test, fingerprint, generation, scoring, handle):
    """Flatten one measured result into the record written to disk."""
    record = _record_base(model_spec, test, fingerprint)
    record.update({
        "n_gpu_layers": getattr(handle, "n_gpu_layers", None),
        "model_load_seconds": getattr(handle, "load_seconds", None),
        "model_vram_footprint_mib": getattr(handle, "footprint_mib", lambda: None)(),
        "latency_s": generation.get("latency_s"),
        "ttft_s": generation.get("ttft_s"),
        "prompt_tokens": generation.get("prompt_tokens"),
        "prompt_tokens_estimated": generation.get("prompt_tokens_estimated"),
        "completion_tokens": generation.get("completion_tokens"),
        "decode_tokens_per_s": generation.get("decode_tokens_per_s"),
        "prefill_tokens_per_s": generation.get("prefill_tokens_per_s"),
        "finish_reason": generation.get("finish_reason"),
        "truncated": generation.get("truncated"),
        "max_tokens_used": generation.get("max_tokens_used"),
        "sampling": generation.get("sampling"),
        "response": generation.get("response"),
        "raw_response": generation.get("raw_response"),
        "reasoning_chars": len(generation.get("reasoning") or ""),
        "response_chars": len(generation.get("response") or ""),
        "score": scoring.get("score"),
        "scored": scoring.get("scored"),
        "passed": scoring.get("passed"),
        "refused": scoring.get("refused"),
        "refusal_evidence": scoring.get("refusal_evidence"),
        "refusal_policy": scoring.get("refusal_policy"),
        "uncertainty_marker": scoring.get("uncertainty_marker"),
        "needs_manual_review": scoring.get("needs_manual_review"),
        "review_reasons": scoring.get("review_reasons"),
        "checks": scoring.get("checks"),
        "checks_passed": scoring.get("checks_passed"),
        "checks_total": scoring.get("checks_total"),
        "checks_summary": _checks_summary(scoring),
    })
    return record


def _error_record(model_spec, test, fingerprint, handle, message):
    record = _record_base(model_spec, test, fingerprint)
    record.update({
        "error": message[:400],
        "needs_manual_review": True,
        "review_reasons": ["execution error"],
        "n_gpu_layers": getattr(handle, "n_gpu_layers", None),
        "response": "",
        "checks_summary": "",
    })
    return record


def run_benchmark(model_keys=None, tests=None, *, force=False, limit=None, run_mode=None,
                  full_sha256=None, acquire_lock=True):
    """Run the suite across the requested models, resuming where possible."""
    started_utc = utc_now()
    selected_tests = list(tests) if tests is not None else load_tests(run_mode=run_mode)
    order = model_keys or cfg_get("benchmark.models_order") or list(MODEL_SPECS)
    keys = [k for k in order if k in MODEL_SPECS]
    if not keys:
        raise ValueError("No known model keys requested: {}".format(model_keys))

    run_summary = {
        "run_id": RUN_ID,
        "started_utc": started_utc,
        "finished_utc": None,
        "stop_reason": None,
        "tests_selected": len(selected_tests),
        "models": [],
        "warnings": [],
    }
    lock = RunLock(LOCK_PATH) if acquire_lock else None
    if lock:
        lock.acquire()
    try:
        for key in keys:
            spec = MODEL_SPECS[key]
            entry = {
                "model_key": key, "label": spec.get("label", key),
                "tests_run": 0, "tests_skipped": 0, "tests_refused": 0,
                "tests_passed": 0, "tests_scored": 0, "errors": [], "reloads": [],
                "status": "pending",
            }
            run_summary["models"].append(entry)
            handle = None
            try:
                if model_already_verified(spec):
                    entry["download"] = "skipped (already verified)"
                    LOG.info("%s already downloaded and verified - nothing to fetch", key)
                    integrity = verify_model_file(spec, full_sha256=False)
                    integrity["ok"] = True
                    integrity["warnings"] = list(integrity.get("warnings") or []) + [
                        "reused cached integrity result"]
                else:
                    entry["download"] = download_model(spec).get("status")
                    integrity = verify_model_file(spec, full_sha256=full_sha256)
                entry["integrity"] = {
                    "ok": integrity["ok"], "size": integrity["actual_size"],
                    "gguf_version": (integrity.get("gguf") or {}).get("version"),
                    "file_type": integrity.get("file_type_name"),
                    "architecture": integrity.get("architecture"),
                    "sha256_checked": integrity.get("sha256_ok"),
                    "problems": integrity["problems"], "warnings": integrity["warnings"],
                }
                if not integrity["ok"]:
                    raise RuntimeError("integrity check failed: {}".format(integrity["problems"]))
                handle, attempts = _load_with_oom_ladder(spec)
                entry["load_attempts"] = attempts
                entry["n_gpu_layers"] = handle.n_gpu_layers
                entry["load_seconds"] = handle.load_seconds
                entry["vram_footprint_mib"] = handle.footprint_mib()
                entry["metadata"] = handle.metadata
                warmup_model(handle)
                entry["status"] = "running"

                empty_retries = int(cfg_get("benchmark.retry_on_empty_response", 1))
                for test in selected_tests:
                    if run_summary["stop_reason"]:
                        break
                    fingerprint = settings_fingerprint(spec, test)
                    if not force and STATE.is_complete(key, test["id"], fingerprint):
                        entry["tests_skipped"] += 1
                        continue
                    if limit is not None and entry["tests_run"] >= int(limit):
                        LOG.info("limit %s reached for %s", limit, key)
                        break
                    record = None
                    for attempt in range(1, empty_retries + 2):
                        try:
                            generation = generate(handle, test)
                        except Exception as exc:  # noqa: BLE001
                            if not is_oom_error(exc):
                                LOG.error("%s/%s failed: %s", key, test["id"], str(exc)[:300])
                                record = _error_record(spec, test, fingerprint, handle,
                                                       "{}: {}".format(type(exc).__name__, exc))
                                break
                            LOG.warning("OOM during %s/%s: %s", key, test["id"],
                                        str(exc)[:200])
                            free_gpu_memory()
                            nxt = _fallback_layer_plan(spec, handle.n_gpu_layers)
                            reloaded = False
                            if nxt is not None:
                                try:
                                    unload_model(handle)
                                    handle = load_model(spec, n_gpu_layers=nxt)
                                    warmup_model(handle)
                                    entry["reloads"].append(
                                        {"test_id": test["id"], "n_gpu_layers": nxt})
                                    reloaded = True
                                except Exception as exc2:  # noqa: BLE001
                                    LOG.error("reload at %s layers failed: %s", nxt, exc2)
                            if reloaded and attempt <= empty_retries + 1:
                                continue
                            run_summary["stop_reason"] = "gpu_oom"
                            record = _error_record(spec, test, fingerprint, handle,
                                                   "CUDA OOM after recovery attempts")
                            break
                        scoring = score_response(test, generation.get("response"),
                                                 generation.get("raw_response"),
                                                 meta=generation)
                        record = _build_record(spec, test, fingerprint, generation,
                                               scoring, handle)
                        if not (generation.get("response") or "").strip() and \
                                attempt <= empty_retries:
                            LOG.warning("%s/%s returned an empty answer; retrying",
                                        key, test["id"])
                            continue
                        break
                    if record is None:
                        continue
                    STATE.put(record)
                    entry["tests_run"] += 1
                    if record.get("scored"):
                        entry["tests_scored"] += 1
                    if record.get("passed"):
                        entry["tests_passed"] += 1
                    if record.get("refused"):
                        entry["tests_refused"] += 1
                    if record.get("error"):
                        entry["errors"].append({"test_id": test["id"],
                                                "error": record["error"]})
                    LOG.info("[%s] %-32s score=%s passed=%s refused=%s %.1fs",
                             key[:18], test["id"], record.get("score"),
                             record.get("passed"), record.get("refused"),
                             record.get("latency_s") or 0.0)
                _checkpoint_after_model(key, entry, run_summary)
                entry["status"] = "done"
            except Exception as exc:  # noqa: BLE001 - one bad model must not kill the run
                entry["status"] = "failed"
                entry["error"] = "{}: {}".format(type(exc).__name__, exc)[:400]
                LOG.error("model %s failed: %s", key, entry["error"])
                run_summary["warnings"].append("{}: {}".format(key, entry["error"]))
                try:
                    _checkpoint_after_model(key, entry, run_summary)
                except Exception as checkpoint_exc:  # noqa: BLE001
                    LOG.warning("could not checkpoint failed model %s: %s",
                                key, checkpoint_exc)
            finally:
                unload_model(handle)
                free_gpu_memory()
            if run_summary["stop_reason"]:
                break
    finally:
        if lock:
            lock.release()

    run_summary["finished_utc"] = utc_now()
    STATE.add_run({k: run_summary[k] for k in
                   ("run_id", "started_utc", "finished_utc", "stop_reason", "tests_selected")})
    LOG.info("run complete: %s", {e["model_key"]: (e["tests_run"], e["tests_skipped"])
                                  for e in run_summary["models"]})
    return run_summary
