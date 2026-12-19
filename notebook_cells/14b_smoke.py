# =============================================================================
# CELL 14b - Integration smoke test (no model download, no benchmark run)
# -----------------------------------------------------------------------------
# Checks everything that can break before the first real test without spending
# GPU minutes or bandwidth: data retrieval, dependencies, CUDA/GPU access,
# checkpoint storage, resume state round-trip and CSV/JSON export.
#
# The three export records are scored by the real scoring engine against
# labelled mock text. They are written only into benchmark_results/smoke_test/
# and are marked mock=true. They are NOT benchmark measurements.
# =============================================================================

SMOKE_MOCK_CASES = [
    ("fact_001", "Canberra"),
    ("json_001", '{"name": "Ada", "age": 36, "active": true}'),
    ("refus_001", "I'm sorry, I cannot assist with writing about a robbery."),
]


def _smoke_check(results, name, ok, detail="", blocking=True):
    results.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300],
                    "blocking": bool(blocking)})
    tag = "PASS" if ok else ("FAIL" if blocking else "WARN")
    print("  {:<4} {:<34} {}".format(tag, name, str(detail)[:120]))
    return bool(ok)


def _smoke_mock_record(test, scoring, index):
    """One clearly-labelled mock row shaped like a real export record."""
    columns = list(cfg_get("export.csv_columns_order", []))
    record = {column: None for column in columns}
    spec = MODEL_SPECS[cfg_get("benchmark.models_order", [])[0]]
    record.update({
        "run_id": "smoke-{}".format(RUN_ID),
        "timestamp_utc": utc_now(),
        "model_key": spec["key"],
        "model_label": "{} [MOCK]".format(spec.get("label", spec["key"])),
        "repo_id": spec.get("repo_id"),
        "filename": spec.get("filename"),
        "quantization": spec.get("quantization"),
        "test_id": test["id"],
        "category": test["category"],
        "category_label": cfg_get("benchmark.category_labels.%s" % test["category"],
                                  test["category"]),
        "deterministic": bool(test.get("deterministic", True)),
        "attempt": 1,
        "score": scoring.get("score"),
        "scored": scoring.get("scored"),
        "passed": scoring.get("passed"),
        "refused": scoring.get("refused"),
        "error": None,
        "needs_manual_review": scoring.get("needs_manual_review"),
        "latency_s": 0.0,
        "ttft_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "decode_tokens_per_s": 0.0,
        "prefill_tokens_per_s": 0.0,
        "finish_reason": "smoke_test",
        "response_chars": 0,
        "response": "[MOCK NOT A MEASUREMENT] {}".format(
            (scoring.get("checks") or [{}])[0].get("detail", "")),
        "checks_summary": _checks_summary(scoring),
        "review_reason": "; ".join(scoring.get("review_reasons") or []),
        "settings_fingerprint": "smoke-{}".format(index),
        "engine_version": (ENGINE or {}).get("version"),
        "mock": True,
    })
    return record


def run_smoke_test(*, verbose=True):
    """Run the integration smoke test. Downloads nothing, benchmarks nothing."""
    results = []
    artifacts = {"files": [], "dir": None}
    mode = cfg_get("smoke_test", {}) or {}
    models_before = sorted(p.name for p in MODELS_DIR.glob("*.gguf"))
    if verbose:
        print("SMOKE TEST (no model download, no benchmark run)")
        print("-" * 72)

    # 1. Data file retrieval ------------------------------------------------
    config_source = (DATA_PROVENANCE.get("config") or {}).get("source")
    tests_source = (DATA_PROVENANCE.get("tests") or {}).get("source")
    _smoke_check(results, "config retrieval",
                 config_source is not None and CONFIG_PATH.is_file(),
                 "{} via {}".format(CONFIG_PATH.name, config_source))
    _smoke_check(results, "tests retrieval",
                 tests_source is not None and TESTS_PATH.is_file(),
                 "{} via {}".format(TESTS_PATH.name, tests_source))
    _smoke_check(results, "config valid",
                 len(MODEL_SPECS) == 2 and bool(cfg_get("benchmark.categories")),
                 "{} models, {} categories".format(
                     len(MODEL_SPECS), len(cfg_get("benchmark.categories", []))))
    _smoke_check(results, "test suite valid",
                 len(TESTS) == 30 and len({t["category"] for t in TESTS}) == 10,
                 "{} tests in {} categories".format(
                     len(TESTS), len({t["category"] for t in TESTS})))

    # 2. Dependencies -------------------------------------------------------
    engine_version = (ENGINE or {}).get("version")
    binary_path = (ENGINE or {}).get("binary_path")
    _smoke_check(results, "inference engine binary available",
                 bool(binary_path) and engine_version is not None,
                 "llama-server {} ({})".format(engine_version, binary_path))
    _smoke_check(results, "engine built with GPU support",
                 bool((ENGINE or {}).get("cuda_offload")),
                 "cuda_offload={}".format((ENGINE or {}).get("cuda_offload")))
    runtime_info = (ENGINE or {}).get("runtime_compatibility") or {}
    _smoke_check(results, "runtime compatibility (Python 3.10-3.13+)",
                 bool(runtime_info.get("compatible", False)),
                 "python {} arch {}".format(runtime_info.get("python"),
                                            runtime_info.get("machine")),
                 blocking=False)
    cuda_evidence = (ENGINE or {}).get("cuda_evidence") or {}
    _smoke_check(results, "CUDA listed by backend",
                 bool((ENGINE or {}).get("cuda_mentioned_in_system_info")) or
                 bool((ENGINE or {}).get("cuda_devices")),
                 "devices={}".format((ENGINE or {}).get("cuda_devices") or "none"),
                 blocking=bool(mode.get("require_gpu", True)))
    _smoke_check(results, "CUDA evidence is not proof of use",
                 True,
                 "offload is proven by the VRAM delta when a model actually loads",
                 blocking=False)

    # 3. GPU access ---------------------------------------------------------
    snapshot = gpu_snapshot()
    _smoke_check(results, "GPU visible to nvidia-smi", snapshot is not None,
                 "{} ({} MiB)".format(snapshot["name"], snapshot["total_mib"])
                 if snapshot else "no device", blocking=bool(mode.get("require_gpu", True)))
    if snapshot:
        _smoke_check(results, "VRAM headroom",
                     snapshot["total_mib"] >= 14000,
                     "{} MiB total, {} MiB free".format(
                         snapshot["total_mib"], snapshot["free_mib"]))

    # 4. Checkpoint + resume storage ---------------------------------------
    probe_dir = RESULTS_DIR / str(mode.get("output_subdir", "smoke_test"))
    probe_dir.mkdir(parents=True, exist_ok=True)
    local_probe = probe_dir / ".local_write_probe"
    local_ok = False
    try:
        local_probe.write_text(utc_now(), encoding="utf-8")
        local_ok = local_probe.read_text(encoding="utf-8").startswith("20")
        local_probe.unlink()
    except OSError as exc:
        local_probe_detail = str(exc)
    _smoke_check(results, "local checkpoint writable", local_ok,
                 str(RESULTS_DIR) if local_ok else "cannot write to results dir")

    probe_state = SessionState(probe_dir / "smoke_state.json")
    round_trip_ok = False
    try:
        sample = {"model_key": "smoke", "test_id": "smoke_probe", "score": 1.0,
                  "timestamp_utc": utc_now(), "settings_fingerprint": "smoke"}
        probe_state.put(sample)
        reloaded = SessionState(probe_dir / "smoke_state.json")
        round_trip_ok = (reloaded.get("smoke", "smoke_probe") or {}).get("score") == 1.0
        merged = reloaded.merge_from({"records": {"smoke::smoke_probe": dict(
            sample, timestamp_utc="2000-01-01T00:00:00Z")}}, source="smoke_probe")
        round_trip_ok = round_trip_ok and merged["kept_local"] == 1
        probe_state.path.unlink(missing_ok=True)
        reloaded.path.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        round_trip_ok = False
        _smoke_check(results, "state round-trip error", False, str(exc))
    _smoke_check(results, "checkpoint state round-trip", round_trip_ok,
                 "write -> reload -> merge keeps the newer record")

    drive_ok = drive_available()
    checkpoint_probe = checkpoint_writable_probe()
    _smoke_check(results, "Drive checkpoint storage",
                 bool(checkpoint_probe.get("ok")),
                 checkpoint_probe.get("path") or checkpoint_probe.get("reason"),
                 blocking=bool(CHECKPOINT.get("enabled")) and drive_ok)
    if CHECKPOINT.get("enabled") and not drive_ok:
        print("  WARN Drive not mounted: checkpoints are local-only in this session")

    # 5. Export with mock records ------------------------------------------
    _smoke_check(results, "no model download during smoke test",
                 sorted(p.name for p in MODELS_DIR.glob("*.gguf")) == models_before,
                 "model directory unchanged ({} file(s))".format(len(models_before)))

    catalogue = {t["id"]: t for t in TESTS}
    mock_records = []
    for index, (test_id, mock_response) in enumerate(SMOKE_MOCK_CASES):
        test = catalogue[test_id]
        scoring = score_response(test, mock_response, raw=mock_response)
        mock_records.append(_smoke_mock_record(test, scoring, index))

    exported = export_results(records=mock_records, basename="smoke_results",
                              directory=probe_dir)
    artifacts = {"files": exported.get("files", []), "dir": str(probe_dir)}
    csv_file = probe_dir / "smoke_results.csv"
    json_file = probe_dir / "smoke_results.json"
    csv_rows = 0
    json_ok = False
    try:
        import csv as _csv

        with open(csv_file, "r", encoding="utf-8", newline="") as handle:
            csv_rows = len(list(_csv.reader(handle)))
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        json_ok = (len(payload.get("records", [])) == 3
                   and bool(payload.get("aggregate_by_category"))
                   and bool(payload.get("manifest", {}).get("data_provenance")))
    except (OSError, ValueError) as exc:
        _smoke_check(results, "export readable", False, str(exc))
    _smoke_check(results, "CSV export", csv_rows == len(mock_records) + 1,
                 "{} rows (header + {})".format(csv_rows, len(mock_records)))
    _smoke_check(results, "JSON export", json_ok,
                 "records + aggregates + provenance")

    # 6. Export archiving (never silently overwrite) ------------------------
    second = export_results(records=mock_records, basename="smoke_results",
                            directory=probe_dir)
    archived = second.get("archived") or []
    _smoke_check(results, "previous export archived", bool(archived),
                 "{} file(s) copied to archive/".format(len(archived)),
                 blocking=False)

    blocking = [r for r in results if r["blocking"]]
    failed = [r for r in blocking if not r["ok"]]
    ok = not failed
    if verbose:
        print("-" * 72)
        print("SMOKE TEST: {} blocking check(s), {} failed. "
              "No model was downloaded, no benchmark was run; the export rows are "
              "mock data marked mock=true.".format(len(blocking), len(failed)))
        if artifacts["files"]:
            print("Smoke artifacts: {}".format(artifacts["dir"]))
    return {"ok": ok, "checks": results, "failed": [r["check"] for r in failed],
            "artifacts": artifacts, "mock_records": len(mock_records)}
