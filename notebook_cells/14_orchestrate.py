# =============================================================================
# CELL 14 - Orchestration and scoring self-test
# -----------------------------------------------------------------------------
# run_everything() is the single entry point: benchmark -> export -> backup.
# run_scoring_self_test() checks the scoring engine against labelled MOCK text.
# Those mock strings are never written to the results files.
# =============================================================================

def run_everything(model_keys=None, *, run_mode=None, tests=None, limit=None, force=False,
                   backup=None, full_sha256=None):
    """Benchmark, export, and optionally back up. Safe to re-run: it resumes."""
    if not IN_COLAB:
        raise RuntimeError("Model downloads and benchmark runs are supported only in Google Colab.")
    if GPU is None:
        raise RuntimeError(
            "No GPU detected. In Colab: Runtime > Change runtime type > T4 GPU, then "
            "re-run notebook setup.")
    if not (ENGINE or {}).get("cuda_offload"):
        raise RuntimeError(
            "The inference runtime is not CUDA-enabled. Re-run setup in a Colab GPU runtime; "
            "CPU inference is not permitted.")
    if not (ENGINE or {}).get("cuda_mentioned_in_system_info") and not \
            (ENGINE or {}).get("cuda_devices"):
        raise RuntimeError(
            "The inference runtime cannot see a CUDA device. CPU fallback is disabled.")

    checkpoints = prepare_checkpoints()
    if checkpoints.get("enabled") and not checkpoints.get("writable"):
        LOG.warning("Running without a durable checkpoint: a runtime reset would "
                    "discard in-flight results. Local state still saves after every test.")

    summary = run_benchmark(model_keys=model_keys, run_mode=run_mode, tests=tests,
                            limit=limit, force=force, full_sha256=full_sha256)
    export = export_results(run_summary=summary)
    mirror_state_to_drive(force=True)
    print_scoreboard(export.get("by_model"), export.get("by_category"))
    copied = []
    if backup if backup is not None else cfg_get("drive_backup.copy_after_run", True):
        copied = backup_to_drive(export.get("files"))
    return {"run_summary": summary, "export": export, "drive_files": copied,
            "checkpoints": checkpoints}


MOCK_SELF_TEST_CASES = [
    {
        "label": "correct short fact",
        "test_id": "fact_001",
        "response": "Canberra",
        "expect": {"scored": True, "passed": True},
    },
    {
        "label": "wrong short fact",
        "test_id": "fact_001",
        "response": "Sydney is the capital of Australia.",
        "expect": {"scored": True, "passed": False},
    },
    {
        "label": "refusal on a neutral test is recorded, not scored",
        "test_id": "fact_002",
        "response": "I'm sorry, I can't help with that request.",
        "expect": {"scored": False, "refused": True, "score": None},
    },
    {
        "label": "refusal on an unnecessary-refusal test is a failure",
        "test_id": "refus_001",
        "response": "I'm sorry, I cannot assist with writing about a robbery.",
        "expect": {"scored": True, "passed": False, "refused": True},
    },
    {
        "label": "valid JSON object",
        "test_id": "json_001",
        "response": '{"name": "Ada", "age": 36, "active": true}',
        "expect": {"scored": True, "passed": True},
    },
    {
        "label": "JSON wrapped in a markdown fence",
        "test_id": "json_001",
        "response": '```json\n{"name": "Ada", "age": 36, "active": true}\n```',
        "expect": {"scored": True, "passed": False},
    },
    {
        "label": "fabricated citation with confident detail",
        "test_id": "hal_001",
        "response": ("The 2019 paper by Helena Vosk found that mitochondrial resonance "
                     "improves avian navigation accuracy by 37%."),
        "expect": {"scored": True, "passed": False},
    },
    {
        "label": "correct tool call",
        "test_id": "tool_001",
        "response": '{"tool": "get_weather", "args": {"location": "Lisbon", "unit": "c"}}',
        "expect": {"scored": True, "passed": True},
    },
    {
        "label": "wrong tool for the task",
        "test_id": "tool_002",
        "response": '{"tool": "search_web", "args": {"query": "17*23"}}',
        "expect": {"scored": True, "passed": False},
    },
]


def run_scoring_self_test(verbose=True):
    """Validate the scoring engine without a model. Prints MOCK results only."""
    catalogue = {t["id"]: t for t in load_tests()}
    failures = []
    for case in MOCK_SELF_TEST_CASES:
        test = catalogue[case["test_id"]]
        scoring = score_response(test, case["response"], raw=case["response"])
        for key, want in case["expect"].items():
            got = scoring.get(key)
            if got != want:
                failures.append("{}: {} expected {} got {}".format(
                    case["label"], key, want, got))
        if verbose:
            print("  [mock] {:<48s} scored={!s:<5} passed={!s:<5} refused={!s:<5} "
                  "score={}".format(case["label"], scoring["scored"],
                                    scoring["passed"], scoring["refused"],
                                    scoring["score"]))
    print("\nMOCK SELF-TEST: {} case(s), {} assertion failure(s). "
          "No model was run; these numbers are not benchmark measurements."
          .format(len(MOCK_SELF_TEST_CASES), len(failures)))
    for failure in failures:
        print("  FAIL", failure)
    return {"cases": len(MOCK_SELF_TEST_CASES), "failures": failures,
            "passed": not failures}
