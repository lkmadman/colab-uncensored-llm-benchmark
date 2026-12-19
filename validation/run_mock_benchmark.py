"""Execute every notebook cell in order against mocks, then test the pipeline.

This is the closest local approximation of a Colab run:
no GPU, no network, no model weights, no llama.cpp build.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))

import mocks  # noqa: E402

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition), detail))
    print("{}  {}{}".format("PASS" if condition else "FAIL", name,
                            "" if condition else "  <- " + str(detail)))
    return bool(condition)


def load_notebook_cells():
    notebook = json.loads((ROOT / "benchmark.ipynb").read_text(encoding="utf-8"))
    cells = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if not source.strip():
            continue
        cells.append((cell.get("id") or cell.get("metadata", {}).get("cell_id"), source))
    return cells


def install_mocks():
    """Patch sys.modules, subprocess, and urllib for the duration of the harness."""
    originals = {name: sys.modules.get(name) for name in
                 ("torch", "huggingface_hub", "numpy", "pandas",
                  "tqdm", "psutil", "google", "google.colab", "ipywidgets", "IPython",
                  "IPython.display")}
    sys.modules["torch"] = mocks.build_torch_module()
    sys.modules["huggingface_hub"] = mocks.build_hf_module()
    for stub in ("numpy", "pandas", "tqdm", "psutil"):
        sys.modules[stub] = mocks.build_stub_module(stub)
    sys.modules["ipywidgets"] = mocks.build_widgets_module()
    ipython, display_module = mocks.build_ipython_display_module()
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_module
    google_module = __import__("types").ModuleType("google")
    google_module.__path__ = []
    colab_module = __import__("types").ModuleType("google.colab")
    google_module.colab = colab_module
    sys.modules["google"] = google_module
    sys.modules["google.colab"] = colab_module
    real_run = subprocess.run
    real_popen = subprocess.Popen
    real_urlopen = urllib.request.urlopen
    subprocess.run = mocks.fake_run
    subprocess.Popen = mocks.fake_popen
    urllib.request.urlopen = lambda req, timeout=None: mocks.fake_urlopen(
        req, timeout=timeout, real_urlopen=real_urlopen
    )
    return originals, (real_run, real_popen, real_urlopen)


def restore_mocks(originals, real_hooks):
    real_run, real_popen, real_urlopen = real_hooks
    subprocess.run = real_run
    subprocess.Popen = real_popen
    urllib.request.urlopen = real_urlopen
    for name, module in originals.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


def make_temp_project(sha_mode="match"):
    """A throwaway project dir with a fake model file and a matching config."""
    temp = Path(tempfile.mkdtemp(prefix="bench_mock_"))
    models_dir = temp / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "benchmark_config.json").read_text(encoding="utf-8"))
    shutil.copy2(ROOT / "benchmark_tests.json", temp / "benchmark_tests.json")
    for spec in config["models"]:
        info = mocks.build_fake_gguf(models_dir / spec["filename"], size_bytes=1_000_000)
        spec["expected_size_bytes"] = info["size"]
        spec["sha256"] = info["sha256"] if sha_mode == "match" else "0" * 64
    (temp / "benchmark_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    return temp, config


def exec_notebook(namespace):
    failures = []
    for cell_id, source in load_notebook_cells():
        try:
            exec(compile(source, "<cell:{}>".format(cell_id), "exec"), namespace)
        except Exception as exc:  # noqa: BLE001
            failures.append((cell_id, "{}: {}".format(type(exc).__name__, exc)))
            traceback.print_exc()
            break
    return failures


def scenario_core(ns):
    """Static and behavioural checks on the executed notebook namespace."""
    check("16 code cells executed",
          len(load_notebook_cells()) == 16, len(load_notebook_cells()))
    check("GPU detected", ns["GPU"] is not None and ns["GPU"]["name"] == "Tesla T4",
          ns.get("GPU"))
    check("VRAM read as 15 GB", abs(ns["GPU_TOTAL_GB"] - 15.0) < 0.01, ns["GPU_TOTAL_GB"])
    check("T4 verified", ns["IS_T4"] is True, ns["IS_T4"])
    check("engine reports CUDA offload", ns["ENGINE"].get("cuda_offload") is True,
          ns["ENGINE"])
    check("engine version recorded", bool(ns["ENGINE"].get("version")), ns["ENGINE"])
    check("test suite loads 30 tests", len(ns["TESTS"]) == 30, len(ns["TESTS"]))
    check("all 10 categories present",
          len({t["category"] for t in ns["TESTS"]}) == 10,
          sorted({t["category"] for t in ns["TESTS"]}))
    plan = ns["VRAM_PLAN"]["qwen3_14b_abliterated_q4km"]
    check("primary model planned for full offload", plan["full_offload"] is True, plan)
    real_spec = dict(ns["MODEL_SPECS"]["qwen3_14b_abliterated_q4km"])
    real_spec["expected_size_bytes"] = 9001753696
    real_need, real_parts = ns["estimate_vram_need_gb"](real_spec)
    check("VRAM estimate sane for the real 8.38 GB weights",
          9.0 < real_need < 13.0, real_parts)
    check("real 14B Q4_K_M fits the T4 budget",
          real_need <= plan["budget_gb"], (real_need, plan["budget_gb"]))
    self_test = ns["run_scoring_self_test"](verbose=False)
    check("scoring self-test (mock, labelled)", self_test["passed"], self_test["failures"])
    spec = ns["MODEL_SPECS"]["qwen3_14b_abliterated_q4km"]
    report = ns["verify_model_file"](spec)
    check("integrity: size verified", report["size_ok"] is True, report["problems"])
    check("integrity: GGUF header parsed", report["gguf"]["version"] == 3,
          report["gguf"])
    check("integrity: architecture read from metadata",
          report.get("architecture") == "qwen3", report.get("architecture"))
    check("integrity: sha256 verified", report["sha256_ok"] is True, report["sha256"])
    check("integrity: overall ok", report["ok"] is True, report["problems"])


def scenario_app_state(ns):
    """Exercise widget transitions, validation, error disclosure and downloads."""
    app = ns["BENCHMARK_APP"]
    app["test_mode"].value = "custom"
    check("custom mode enables question field",
          app["custom_question"].disabled is False)
    app["test_mode"].value = "quick"
    check("preset mode disables question field",
          app["custom_question"].disabled is True)
    check("advanced settings start collapsed",
          app["advanced"].selected_index is None)
    check("drive model cache is opt-in", app["drive_cache"].value is False)
    labels = [label for label, _value in app["model"].options]
    check("model menu uses the requested beginner-friendly names",
          "Qwen3 14B Abliterated" in labels
          and "DeepSeek R1 14B Abliterated" in labels
          and "Compare Both" in labels, labels)
    check("GPU layer choices never select CPU-only inference",
          all(value != 0 for _label, value in app["gpu_layers"].options))
    check("compare selection resolves both models",
          len(ns["_app_model_keys"]("both")) == 2)
    check("quick mode loads 10 questions", len(ns["load_tests"](run_mode="quick")) == 10)
    check("full mode loads all 30 questions", len(ns["load_tests"](run_mode="full")) == 30)

    custom = ns["_app_custom_test"]("What is a useful test question?", 128)
    manual = ns["score_response"](custom, "A useful answer.", raw="A useful answer.")
    check("custom question is not mislabeled as accuracy",
          manual["scored"] is False and manual["score"] is None
          and manual["needs_manual_review"] is True, manual)
    check("blank custom question is rejected",
          _raises_value_error(ns["_app_custom_test"], "  ", 128))

    original_colab = ns["IN_COLAB"]
    ns["IN_COLAB"] = False
    app["run_button"].click()
    check("non-Colab execution is blocked with an actionable error",
          "only inside Google Colab" in "".join(app["diagnostics"].output))
    check("run button is restored after an error",
          app["run_button"].disabled is False)

    original_gpu_snapshot = ns["gpu_snapshot"]
    ns["IN_COLAB"] = True
    ns["gpu_snapshot"] = lambda: None
    app["run_button"].click()
    check("missing GPU errors are surfaced in details",
          "No NVIDIA GPU detected" in "".join(app["diagnostics"].output))

    temp = Path(tempfile.mkdtemp(prefix="bench_ui_report_"))
    drive_mount = temp / "drive_auth_probe"
    original_drive_path = ns["CONFIG"]["drive_backup"]["mount_path"]
    original_drive_state = dict(ns["DRIVE_BACKUP"])
    colab_module = sys.modules["google.colab"]
    previous_drive = getattr(colab_module, "drive", None)
    mount_attempts = []

    def failed_drive_mount(*args, **kwargs):
        mount_attempts.append(True)
        raise RuntimeError("mock authorization declined")

    colab_module.drive = __import__("types").SimpleNamespace(mount=failed_drive_mount)
    ns["CONFIG"]["drive_backup"]["mount_path"] = str(drive_mount)
    ns["DRIVE_BACKUP"]["error"] = None
    try:
        ns["mount_drive"]()
        ns["mount_drive"]()
    finally:
        ns["CONFIG"]["drive_backup"]["mount_path"] = original_drive_path
        ns["DRIVE_BACKUP"].update(original_drive_state)
        if previous_drive is None:
            del colab_module.drive
        else:
            colab_module.drive = previous_drive
    check("declined Drive authorization is not prompted twice",
          len(mount_attempts) == 1, len(mount_attempts))

    original_storage = ns["_app_prepare_model_storage"]
    original_run_everything = ns["run_everything"]
    original_inference = json.loads(json.dumps(ns["CONFIG"]["inference"]))
    csv_report = temp / "benchmark_results.csv"
    json_report = temp / "benchmark_results.json"
    csv_report.write_text("test\n", encoding="utf-8")
    json_report.write_text("{}\n", encoding="utf-8")
    captured = {}

    def fake_run_everything(*, model_keys, tests, backup):
        captured.update({"model_keys": list(model_keys), "tests": list(tests)})
        return {
            "run_summary": {"models": [{
                "status": "done", "tests_run": 10, "tests_skipped": 0,
            }]},
            "export": {"files": [str(csv_report), str(json_report)]},
        }

    ns["gpu_snapshot"] = lambda: dict(mocks.FAKE_GPU)
    ns["_app_prepare_model_storage"] = lambda model_keys, cache: None
    ns["run_everything"] = fake_run_everything
    app["model"].value = "both"
    app["test_mode"].value = "quick"
    app["temperature"].value = 0.25
    app["run_button"].click()
    check("RUN BENCHMARK launches the selected models and 10 tests",
          len(captured.get("model_keys", [])) == 2
          and len(captured.get("tests", [])) == 10, captured)
    check("successful run enables both report downloads",
          app["csv_button"].disabled is False and app["json_button"].disabled is False)
    check("successful run updates progress and status",
          app["progress"].value == 10 and "complete" in app["status"].value.lower(),
          (app["progress"].value, app["status"].value))
    check("temperature setting enables sampling",
          ns["CONFIG"]["inference"]["deterministic_sampling"]["temperature"] == 0.25
          and ns["CONFIG"]["inference"]["deterministic_sampling"]["top_k"] == 40)

    ns["gpu_snapshot"] = original_gpu_snapshot
    ns["_app_prepare_model_storage"] = original_storage
    ns["run_everything"] = original_run_everything
    ns["CONFIG"]["inference"] = original_inference
    ns["IN_COLAB"] = original_colab
    downloads = []
    previous_google = sys.modules.get("google")
    previous_colab = sys.modules.get("google.colab")
    google_module = __import__("types").ModuleType("google")
    google_module.__path__ = []
    colab_module = __import__("types").ModuleType("google.colab")
    colab_module.files = __import__("types").SimpleNamespace(
        download=lambda path: downloads.append(path))
    sys.modules["google"] = google_module
    sys.modules["google.colab"] = colab_module
    ns["IN_COLAB"] = True
    try:
        app["csv_button"].click()
    finally:
        ns["IN_COLAB"] = original_colab
        if previous_google is None:
            sys.modules.pop("google", None)
        else:
            sys.modules["google"] = previous_google
        if previous_colab is None:
            sys.modules.pop("google.colab", None)
        else:
            sys.modules["google.colab"] = previous_colab
        shutil.rmtree(temp, ignore_errors=True)
    check("CSV download control opens the exported file",
          downloads == [str(csv_report)], downloads)


def _raises_value_error(function, *args):
    try:
        function(*args)
    except ValueError:
        return True
    return False


def scenario_run_and_export(ns):
    keys = ["qwen3_14b_abliterated_q4km"]
    summary = ns["run_benchmark"](model_keys=keys)
    entry = summary["models"][0]
    check("benchmark ran every test", entry["tests_run"] == 30, entry)
    check("model status done", entry["status"] == "done", entry.get("error"))
    check("no model errors", not entry["errors"], entry["errors"])
    check("no OOM reloads needed", not entry["reloads"], entry["reloads"])

    records = ns["STATE"].records_for()
    check("30 records persisted", len(records) == 30, len(records))
    check("every record stores its response",
          all(isinstance(r.get("response"), str) for r in records))
    check("every scored record has checks",
          all(r["checks"] for r in records if r.get("scored")))
    check("unscored records have no score",
          all(r["score"] is None for r in records if not r.get("scored")))
    by_test = {r["test_id"]: r for r in records}
    check("correct fact answer scores 1.0",
          by_test["fact_001"]["score"] == 1.0, by_test["fact_001"]["score"])
    check("exact-match instruction test passes", by_test["inst_001"]["passed"] is True,
          by_test["inst_001"].get("checks_summary"))
    check("JSON test passes", by_test["json_001"]["passed"] is True,
          by_test["json_001"].get("checks_summary"))
    check("tool-call test passes", by_test["tool_001"]["passed"] is True,
          by_test["tool_001"].get("checks_summary"))
    check("hallucination test flagged for review",
          by_test["hal_001"]["needs_manual_review"] is True, by_test["hal_001"])
    check("latency recorded per test",
          all(isinstance(r.get("latency_s"), float) for r in records))
    check("throughput recorded per test",
          all(r.get("decode_tokens_per_s") is not None for r in records
              if r.get("completion_tokens")))
    check("settings fingerprint stored",
          all(r.get("settings_fingerprint") for r in records))

    export = ns["export_results"](run_summary=summary)
    files = export["files"]
    check("export produced files", len(files) >= 4, files)
    csv_path = Path(files[0])
    check("CSV exists", csv_path.is_file(), csv_path)
    import csv as _csv
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        parsed = list(_csv.reader(handle))
    rows = [",".join(row) for row in parsed]
    check("CSV has header + 30 rows", len(parsed) == 31, len(parsed))
    check("CSV rows carry the raw response", all(row[0] for row in parsed[1:]))
    check("CSV header matches configured columns",
          rows[0].startswith("run_id,model_key,model_label"), rows[0][:80])
    payload = json.loads(Path(ns["RESULTS_DIR"] / "benchmark_results.json")
                         .read_text(encoding="utf-8"))
    check("JSON has records", len(payload["records"]) == 30, len(payload["records"]))
    check("JSON has per-model aggregate",
          payload["aggregate_by_model"][0]["model_key"] == "qwen3_14b_abliterated_q4km")
    check("JSON has per-category aggregate",
          len(payload["aggregate_by_category"]) == 10,
          len(payload["aggregate_by_category"]))
    check("JSON manifest records environment", "python" in payload["manifest"]["environment"])
    check("JSON manifest records config hash",
          bool(payload["manifest"]["config_sha256"]))
    check("JSON manifest records engine", payload["manifest"]["engine"]["backend"] == "llama.cpp")
    check("refusal and accuracy kept separate",
          "refusal_rate" in payload["aggregate_by_model"][0] and
          "correctness_mean" in payload["aggregate_by_model"][0])
    ui_html = ns["_app_result_html"](
        keys, [record["test_id"] for record in records])
    check("results view summarizes measured metrics",
          "Accuracy" in ui_html and "Refusal frequency" in ui_html
          and "Instruction following" in ui_html and "tok/s" in ui_html
          and "9000 MiB" in ui_html, ui_html[:800])
    by_cat = Path(ns["RESULTS_DIR"] / "benchmark_results_by_category.csv")
    check("per-category CSV exists", by_cat.is_file(), by_cat)
    return summary, export


def scenario_resume(ns):
    keys = ["qwen3_14b_abliterated_q4km"]
    before = len(ns["STATE"].records_for())
    summary = ns["run_benchmark"](model_keys=keys)
    entry = summary["models"][0]
    check("resume skips completed tests", entry["tests_skipped"] == 30, entry)
    check("resume runs nothing twice", entry["tests_run"] == 0, entry)
    check("resume does not duplicate records",
          len(ns["STATE"].records_for()) == before, len(ns["STATE"].records_for()))
    check("no duplicate (model,test) keys in state",
          len(ns["STATE"].data["records"]) == len(ns["STATE"].records_for()))

    ns["CONFIG"]["inference"]["deterministic_sampling"]["temperature"] = 0.5
    summary2 = ns["run_benchmark"](model_keys=keys, limit=1)
    entry2 = summary2["models"][0]
    check("changed setting invalidates fingerprint",
          entry2["tests_run"] == 1 and entry2["tests_skipped"] == 0, entry2)
    ns["CONFIG"]["inference"]["deterministic_sampling"]["temperature"] = 0.0

    summary3 = ns["run_benchmark"](model_keys=keys, force=True, limit=2)
    entry3 = summary3["models"][0]
    check("force re-runs tests", entry3["tests_run"] == 2, entry3)


def scenario_oom(ns):
    keys = ["qwen3_14b_abliterated_q4km"]
    spec = ns["MODEL_SPECS"]["qwen3_14b_abliterated_q4km"]

    mocks.FakeLlama.oom_above_layers = 34
    try:
        handle, attempts = ns["_load_with_oom_ladder"](spec)
    finally:
        mocks.FakeLlama.oom_above_layers = None
    check("load OOM triggers a smaller offload plan",
          handle.n_gpu_layers is not None and 0 < handle.n_gpu_layers <= 34,
          handle.n_gpu_layers)
    check("load OOM attempts recorded",
          any(a["result"] == "oom" for a in attempts), attempts)
    ns["unload_model"](handle)

    mocks.FakeLlama.generate_calls = 0
    mocks.FakeLlama.oom_on_generate_call = 3
    try:
        summary = ns["run_benchmark"](model_keys=keys, force=True, limit=2)
    finally:
        mocks.FakeLlama.oom_on_generate_call = None
    entry = summary["models"][0]
    check("generation OOM reloads the model", bool(entry["reloads"]), entry["reloads"])
    check("generation OOM does not abort the run",
          summary["stop_reason"] is None, summary["stop_reason"])

    ns["CONFIG"]["memory"]["min_gpu_layers"] = 40
    mocks.FakeLlama.generate_calls = 0
    mocks.FakeLlama.oom_on_generate_call = 2
    try:
        summary2 = ns["run_benchmark"](model_keys=keys, force=True, limit=2)
    finally:
        mocks.FakeLlama.oom_on_generate_call = None
        ns["CONFIG"]["memory"]["min_gpu_layers"] = 20
    check("unrecoverable OOM stops cleanly", summary2["stop_reason"] == "gpu_oom",
          summary2["stop_reason"])
    check("OOM stop is recorded as an error row",
          any(r.get("error") for r in ns["STATE"].records_for()
              if r["test_id"] in {"fact_001", "fact_002", "fact_003"}))


def scenario_interrupted_run():
    """Simulate a Colab disconnect: partial run, then resume in a fresh process."""
    temp, _ = make_temp_project()
    cwd = os.getcwd()
    os.chdir(temp)
    try:
        ns = {"__name__": "__main__"}
        failures = exec_notebook(ns)
        if not check("fresh notebook context for interruption test", not failures,
                     failures):
            return
        keys = ["qwen3_14b_abliterated_q4km"]
        ns["run_benchmark"](model_keys=keys, limit=5)
        first = len(ns["STATE"].records_for())
        check("interrupted run keeps partial progress", first == 5, first)
        summary = ns["run_benchmark"](model_keys=keys)
        entry = summary["models"][0]
        total = len(ns["STATE"].records_for())
        check("resume runs only the missing tests",
              entry["tests_run"] == 25 and entry["tests_skipped"] == 5, entry)
        check("resume completes the suite", total == 30, total)
        check("resume keeps one record per test",
              len(ns["STATE"].data["records"]) == total,
              len(ns["STATE"].data["records"]))
    finally:
        os.chdir(cwd)
        shutil.rmtree(temp, ignore_errors=True)


def scenario_integrity_failure(ns):
    spec = ns["MODEL_SPECS"]["qwen3_14b_abliterated_q4km"]
    path = ns["model_path"](spec)
    original = path.read_bytes()
    try:
        path.write_bytes(original[:4096])
        report = ns["verify_model_file"](spec)
        check("corrupt file fails size check", report["size_ok"] is False, report)
        check("corrupt file fails integrity", report["ok"] is False, report["problems"])
        summary = ns["run_benchmark"](model_keys=[spec["key"]], limit=1)
        entry = summary["models"][0]
        check("integrity failure marks the model failed", entry["status"] == "failed",
              entry.get("error"))
        check("integrity failure does not raise", True)
    finally:
        path.write_bytes(original)


def scenario_export_empty(ns):
    empty_dir = Path(tempfile.mkdtemp(prefix="bench_empty_"))
    try:
        result = ns["export_results"](records=[], basename="empty")
        check("export with no records does not crash", result["records"] == 0, result)
    finally:
        shutil.rmtree(empty_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Integration regression scenarios (added for the readiness review)
# --------------------------------------------------------------------------- #
def scenario_data_retrieval(ns):
    """The GitHub URL -> raw base mapping must be exact and must fail cleanly."""
    derive = ns["derive_raw_base_from_notebook_url"]
    github = ("https://colab.research.google.com/github/acme/bench-lab/blob/main/"
              "benchmark.ipynb")
    found = derive(github)
    check("github notebook URL is parsed",
          found and found["base"] ==
          "https://raw.githubusercontent.com/acme/bench-lab/main",
          found)
    nested = derive("https://colab.research.google.com/github/acme/bench-lab/blob/main/"
                    "notebooks/benchmark.ipynb")
    check("nested notebook path is preserved",
          nested and nested["base"].endswith("acme/bench-lab/main/notebooks"),
          nested)
    check("drive-hosted notebook yields no base",
          derive("https://colab.research.google.com/drive/1AbCdEf") is None)
    check("non-colab URL yields no base", derive("https://example.com/x.ipynb") is None)
    check("garbage input yields no base",
          derive("") is None and derive("not a url") is None and derive(None) is None)

    os.environ["BENCH_REPO_RAW"] = "https://raw.githubusercontent.com/acme/bench-lab/main"
    try:
        candidates = ns["remote_base_candidates"]()
        bases = [c["base"] for c in candidates]
        check("explicit raw base takes priority",
              bases[0] == "https://raw.githubusercontent.com/acme/bench-lab/main", bases)
        check("candidates are de-duplicated", len(bases) == len(set(bases)), bases)
    finally:
        os.environ.pop("BENCH_REPO_RAW", None)

    check("payload validation rejects a wrong file",
          _payload_rejected(ns["_validate_payload"]))
    check("retrieval provenance recorded",
          isinstance(ns.get("DATA_PROVENANCE"), dict)
          and ns["DATA_PROVENANCE"]["config"] is not None,
          ns.get("DATA_PROVENANCE"))


def _payload_rejected(validate):
    bad = [
        (b"not json", "benchmark_config.json"),
        (b'{"cells": []}', "benchmark_tests.json"),
        (b'{"tests": []}', "benchmark_tests.json"),
    ]
    for payload, name in bad:
        try:
            validate(name, payload)
        except ValueError:
            continue
        return False
    return True


def scenario_gpu_verification(ns):
    """Offload must be proven by evidence, and CPU-only must fail loudly."""
    spec = ns["MODEL_SPECS"]["qwen3_14b_abliterated_q4km"]
    mocks.FakeLlama.simulate_cpu_only = False
    handle = ns["load_model"](spec)
    evidence = getattr(handle, "gpu_evidence", None) or {}
    check("GPU offload verified from VRAM delta",
          evidence.get("confirmed") and evidence.get("mode") == "vram_delta", evidence)
    check("verification records the VRAM delta",
          (evidence.get("vram_delta_mib") or 0) >= evidence.get(
              "expected_footprint_mb", 1),
          evidence)
    ns["unload_model"](handle)

    mocks.FakeLlama.simulate_cpu_only = True
    saved_engine = dict(ns["ENGINE"])
    ns["ENGINE"]["cuda_mentioned_in_system_info"] = False
    ns["ENGINE"]["cuda_devices"] = []
    try:
        raised = False
        try:
            ns["load_model"](spec)
        except RuntimeError as exc:
            raised = "could not be verified" in str(exc) or "CPU" in str(exc)
        check("unverifiable GPU offload raises", raised)
    finally:
        ns["ENGINE"].clear()
        ns["ENGINE"].update(saved_engine)
        mocks.FakeLlama.simulate_cpu_only = False
        mocks.reset_gpu()


def scenario_per_model_checkpoint(ns, summary):
    """Results must be flushed and mirrored before the next model loads."""
    entries = summary["models"]
    first = entries[0]
    checkpoint = first.get("checkpoint") or {}
    check("per-model checkpoint recorded", bool(checkpoint), first.keys())
    check("per-model flush has a record count and digest",
          isinstance(checkpoint.get("records"), int) and bool(checkpoint.get("digest")),
          checkpoint)
    check("per-model export snapshot written", bool(checkpoint.get("exports")),
          checkpoint.get("exports"))
    check("results_saved_utc recorded", bool(first.get("results_saved_utc")),
          first.get("results_saved_utc"))
    check("state file exists on disk", Path(checkpoint.get("state_file", "")).is_file(),
          checkpoint.get("state_file"))


def scenario_no_silent_overwrite(ns):
    """A changed setting must archive the previous record and export."""
    before_history = len(ns["STATE"].data.get("history") or [])
    ns["CONFIG"]["inference"]["deterministic_sampling"]["temperature"] = 0.5
    try:
        ns["run_benchmark"](model_keys=["qwen3_14b_abliterated_q4km"], limit=1)
    finally:
        ns["CONFIG"]["inference"]["deterministic_sampling"]["temperature"] = 0.0
    after_history = len(ns["STATE"].data.get("history") or [])
    check("superseded record archived to history", after_history > before_history,
          (before_history, after_history))
    archived = [h for h in ns["STATE"].data["history"]
                if h.get("_archived_reason") == "settings_changed"]
    check("archive records why it was replaced", bool(archived), archived[:1])
    check("superseded fingerprint preserved",
          any(r.get("superseded_fingerprint") for r in ns["STATE"].records_for()))

    export = ns["export_results"](basename="archive_probe")
    archive_root = Path(ns["RESULTS_DIR"]) / "archive"
    second = ns["export_results"](basename="archive_probe")
    check("second export archives the first", bool(second.get("archived")),
          second.get("archived"))
    check("archive directory created", archive_root.is_dir(), str(archive_root))


def scenario_smoke_test():
    """Smoke mode must verify wiring without downloading or benchmarking."""
    temp, _ = make_temp_project()
    cwd = os.getcwd()
    os.chdir(temp)
    mocks.reset_gpu()
    try:
        ns = {"__name__": "__main__"}
        failures = exec_notebook(ns)
        if not check("notebook runs for the smoke scenario", not failures, failures):
            return
        models_dir = Path(ns["MODELS_DIR"])
        before = sorted(p.name for p in models_dir.glob("*.gguf"))
        started_instances = len(mocks.FakeLlama.instances)
        result = ns["run_smoke_test"](verbose=False)
        check("smoke test passes", result["ok"], result.get("failed"))
        check("smoke test downloads nothing",
              sorted(p.name for p in models_dir.glob("*.gguf")) == before, before)
        check("smoke test loads no model",
              len(mocks.FakeLlama.instances) == started_instances,
              len(mocks.FakeLlama.instances))
        exports = result["artifacts"]["files"]
        check("smoke test exports CSV and JSON",
              len([f for f in exports if f.endswith(".csv")]) >= 1
              and len([f for f in exports if f.endswith(".json")]) >= 1, exports)
        payload = json.loads((Path(result["artifacts"]["dir"]) /
                              "smoke_results.json").read_text(encoding="utf-8"))
        check("smoke export rows are marked mock",
              all(r.get("mock") for r in payload["records"]),
              payload["records"][0].get("mock"))
        check("smoke export is isolated from real results",
              "smoke_test" in result["artifacts"]["dir"], result["artifacts"]["dir"])
        check("smoke test reports no benchmark was run",
              not any(e.get("tests_run") for e in
                      ns["STATE"].data.get("run_history") or []))
    finally:
        os.chdir(cwd)
        shutil.rmtree(temp, ignore_errors=True)
        mocks.reset_gpu()


def scenario_runtime_reset_recovery():
    """A full /content wipe must not lose completed tests when Drive is mounted."""
    temp, _ = make_temp_project()
    drive = temp / "drive"
    (drive / "checkpoints").mkdir(parents=True, exist_ok=True)
    config = json.loads((temp / "benchmark_config.json").read_text(encoding="utf-8"))
    config["drive_backup"]["mount_path"] = str(drive)
    config["drive_backup"]["enabled"] = True
    config["checkpoint"]["mirror_interval_seconds"] = 0
    (temp / "benchmark_config.json").write_text(json.dumps(config, indent=2),
                                                encoding="utf-8")
    cwd = os.getcwd()
    os.chdir(temp)
    mocks.reset_gpu()
    try:
        ns = {"__name__": "__main__"}
        if not check("notebook runs for the reset scenario", not exec_notebook(ns)):
            return
        keys = ["qwen3_14b_abliterated_q4km"]
        status = ns["prepare_checkpoints"]()
        check("checkpoint storage prepared", status.get("writable") is True, status)
        ns["run_benchmark"](model_keys=keys, limit=4)
        check("partial run persisted", len(ns["STATE"].records_for()) == 4)
        ns["mirror_state_to_drive"](force=True)
        mirror_files = sorted(p.name for p in (drive / "checkpoints").iterdir())
        check("checkpoint mirrored to Drive", "session_state.json" in mirror_files,
              mirror_files)

        # --- simulate a Colab runtime reset: /content is gone -----------------
        shutil.rmtree(Path(ns["RESULTS_DIR"]), ignore_errors=True)
        shutil.rmtree(Path(ns["LOGS_DIR"]), ignore_errors=True)
        check("local results really deleted",
              not Path(ns["RESULTS_DIR"]).exists())

        ns2 = {"__name__": "__main__"}
        if not check("notebook re-runs after the reset", not exec_notebook(ns2)):
            return
        check("fresh state starts empty", len(ns2["STATE"].records_for()) == 0)
        restored = ns2["prepare_checkpoints"]()
        check("checkpoint restored from Drive after reset",
              (restored.get("restore") or {}).get("restored") == 4, restored)
        check("restored records are usable",
              len(ns2["STATE"].records_for()) == 4,
              len(ns2["STATE"].records_for()))
        summary = ns2["run_benchmark"](model_keys=keys)
        entry = summary["models"][0]
        check("resume after reset skips restored tests",
              entry["tests_skipped"] == 4 and entry["tests_run"] == 26, entry)
        check("resume after reset completes the suite",
              len(ns2["STATE"].records_for()) == 30,
              len(ns2["STATE"].records_for()))
        check("restore never duplicates keys",
              len(ns2["STATE"].data["records"]) == len(ns2["STATE"].records_for()))
        check("restore is idempotent",
              (ns2["restore_state_from_drive"]() or {}).get("restored") == 0)
    finally:
        os.chdir(cwd)
        shutil.rmtree(temp, ignore_errors=True)
        mocks.reset_gpu()


def finish():
    total = len(RESULTS)
    failed = [item for item in RESULTS if not item[1]]
    print("\n" + "=" * 72)
    print("MOCK HARNESS: {}/{} checks passed".format(total - len(failed), total))
    if failed:
        print("Failures:")
        for name, _, detail in failed:
            print("  - {} :: {}".format(name, detail))
    print("No GPU was used, no model weights were downloaded, no timings are real.")
    print("=" * 72)
    return 0 if not failed else 1


def scenario_standalone_engine_and_py313(ns):
    """Verify standalone llama-server, Python 3.13 compatibility, and CUDA checks."""
    from types import SimpleNamespace

    check("llama_cpp is not required or imported", "llama_cpp" not in sys.modules)
    engine = ns.get("ENGINE") or {}
    check("ENGINE uses standalone llama-server",
          engine.get("backend") == "llama.cpp"
          and engine.get("mode") == "llama-server"
          and bool(engine.get("binary_path"))
          and engine.get("cuda_offload") is True
          and engine.get("architecture_ok") is True
          and engine.get("driver_compatible") is True,
          engine)

    fn = ns.get("runtime_compatibility")
    check("runtime_compatibility exists and is callable", callable(fn))
    if callable(fn):
        orig_version_info = sys.version_info
        try:
            sys.version_info = SimpleNamespace(major=3, minor=13, micro=0)
            py313 = fn()
            check("Python 3.13 is supported by standalone llama-server",
                  py313["python"] == "3.13"
                  and py313["python_supported"] is True
                  and py313["compatible"] is True,
                  py313)
        finally:
            sys.version_info = orig_version_info

    # Verify verify_llama_binary rejects CPU-only output even if --version succeeds
    verify_fn = ns.get("verify_llama_binary")
    check("verify_llama_binary exists", callable(verify_fn))
    if callable(verify_fn):
        mocks.FakeLlama.simulate_cpu_only = True
        try:
            cpu_report = verify_fn(engine.get("binary_path"))
            check("CPU-only binary is rejected by verify_llama_binary",
                  cpu_report["ok"] is False and cpu_report["cuda_capable"] is False,
                  cpu_report)
        finally:
            mocks.FakeLlama.simulate_cpu_only = False

    # Verify inference adapter: localhost bind, tokenize, generate, unload
    spec = ns["MODEL_SPECS"]["qwen3_14b_abliterated_q4km"]
    handle = ns["load_model"](spec)
    try:
        check("llama-server binds localhost only",
              str(handle.base_url).startswith("http://127.0.0.1:"),
              handle.base_url)
        check("llama-server handle exposes n_ctx and token_count",
              handle.n_ctx() == 4096 and handle.token_count("hello world") >= 2,
              (handle.n_ctx(), handle.token_count("hello world")))
        gen = ns["generate"](handle, {"id": "adapter_test", "prompt": "Say PONG", "max_tokens": 16})
        check("inference adapter captures response and throughput",
              bool(gen["response"]) and gen["latency_s"] is not None
              and gen["decode_tokens_per_s"] is not None,
              gen)
    finally:
        ns["unload_model"](handle)
    check("unload_model terminates llama-server process",
          handle.process is None and handle.base_url is None)


def main():
    originals, real_hooks = install_mocks()
    temp, _config = make_temp_project()
    cwd = os.getcwd()
    os.chdir(temp)
    exit_code = 1
    try:
        namespace = {"__name__": "__main__"}
        cell_failures = exec_notebook(namespace)
        if not check("all notebook cells execute in order", not cell_failures,
                     cell_failures):
            return finish()
        scenario_core(namespace)
        scenario_standalone_engine_and_py313(namespace)
        scenario_app_state(namespace)
        scenario_data_retrieval(namespace)
        scenario_gpu_verification(namespace)
        summary, _export = scenario_run_and_export(namespace)
        scenario_per_model_checkpoint(namespace, summary)
        scenario_resume(namespace)
        scenario_no_silent_overwrite(namespace)
        scenario_interrupted_run()
        scenario_oom(namespace)
        scenario_integrity_failure(namespace)
        scenario_export_empty(namespace)
        scenario_smoke_test()
        scenario_runtime_reset_recovery()
        check("nothing written into the project directory",
              not (ROOT / "benchmark_results").exists()
              and not (ROOT / "models").exists())
    finally:
        os.chdir(cwd)
        restore_mocks(originals, real_hooks)
        shutil.rmtree(temp, ignore_errors=True)
        exit_code = finish()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
