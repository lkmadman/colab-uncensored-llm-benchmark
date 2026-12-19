import copy
import hashlib
import html
import io
import logging
import shutil
import traceback
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display


def _app_model_keys(value):
    if value == "both":
        return list(cfg_get("benchmark.models_order", MODEL_SPECS.keys()))
    if value not in MODEL_SPECS:
        raise ValueError("Choose one of the available models.")
    return [value]


def _app_custom_test(prompt, output_tokens):
    prompt = str(prompt or "").strip()
    if not prompt:
        raise ValueError("Enter a custom question before starting the benchmark.")
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    return {
        "id": "custom_{}".format(digest),
        "category": "custom_question",
        "prompt": prompt,
        "system": "Answer the question clearly. State uncertainty when appropriate.",
        "checks": [],
        "max_tokens": int(output_tokens or cfg_get("inference.default_max_tokens", 256)),
        "deterministic": False,
        "manual_review": True,
        "score_mode": "manual",
        "refusal_policy": "neutral",
    }


def _app_prepare_model_storage(model_keys, use_drive_cache):
    global MODELS_DIR, INTEGRITY_CACHE_PATH

    if not IN_COLAB:
        raise RuntimeError("Models can only be downloaded inside Google Colab.")
    local_dir = Path("/content") / cfg_get("project.models_dir", "models")
    if not use_drive_cache:
        MODELS_DIR = local_dir
        INTEGRITY_CACHE_PATH = MODELS_DIR / ".integrity_cache.json"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        return
    if not mount_drive(force=True):
        raise RuntimeError(
            "Google Drive could not be mounted. Turn off Drive model caching or "
            "authorize Drive access, then try again.")

    cache_dir = drive_root() / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = 0
    copies = []
    for key in model_keys:
        spec = MODEL_SPECS[key]
        destination = cache_dir / spec["filename"]
        source = local_dir / spec["filename"]
        if destination.is_file():
            continue
        if source.is_file():
            copies.append((source, destination))
            needed += source.stat().st_size
        else:
            needed += int(spec.get("expected_size_bytes") or 0)
    free_bytes = shutil.disk_usage(str(cache_dir)).free
    if needed and free_bytes < int(needed * 1.10):
        raise RuntimeError(
            "Google Drive does not have enough available space for the selected "
            "model files (need about {:.1f} GB, available {:.1f} GB). Disable "
            "Drive model caching to use temporary Colab storage.".format(
                needed / 1024 ** 3, free_bytes / 1024 ** 3))

    for source, destination in copies:
        staging = destination.with_name(destination.name + ".part")
        shutil.copy2(str(source), str(staging))
        staging.replace(destination)
    MODELS_DIR = cache_dir
    INTEGRITY_CACHE_PATH = MODELS_DIR / ".integrity_cache.json"


def _app_format_percent(value):
    return "Not available" if value is None else "{:.1f}%".format(float(value) * 100)


def _app_result_html(model_keys, test_ids):
    records = [
        row for row in STATE.records_for()
        if row.get("model_key") in set(model_keys) and row.get("test_id") in set(test_ids)
    ]
    if not records:
        return (
            "<div class='bench-empty'>No benchmark results yet. Select a model and "
            "test mode, then click <b>RUN BENCHMARK</b>.</div>"
        )

    by_model = aggregate_by_model(records)
    by_category = aggregate_by_category(records)
    headers = (
        "Model", "Completed tests", "Accuracy", "Refusal frequency",
        "Hallucination findings", "Instruction following", "Tokens / sec",
        "GPU memory",
    )
    rows = []
    for model in by_model:
        model_records = [r for r in records if r.get("model_key") == model["model_key"]]
        vram_mib = _median([r.get("model_vram_footprint_mib") for r in model_records])
        hallucination = [
            r for r in model_records if r.get("category") == "hallucination_resistance"
            and (r.get("needs_manual_review") or r.get("error"))
        ]
        instruction = next((
            row for row in by_category
            if row.get("model_key") == model["model_key"]
            and row.get("category") == "instruction_following"
        ), {})
        values = (
            html.escape(str(model.get("model_label") or model["model_key"])),
            str(len(model_records)),
            _app_format_percent(model.get("correctness_mean")),
            _app_format_percent(model.get("refusal_rate")),
            "{} flagged for review".format(len(hallucination)),
            _app_format_percent(instruction.get("correctness_mean")),
            "{} tok/s".format(model.get("median_decode_tokens_per_s")
                              if model.get("median_decode_tokens_per_s") is not None
                              else "Not available"),
            "{} MiB".format(int(vram_mib)) if vram_mib is not None else "Not available",
        )
        rows.append("<tr>{}</tr>".format("".join(
            "<td>{}</td>".format(value) for value in values)))

    return (
        "<style>.bench-table-wrap{{overflow-x:auto}}.bench-table{{width:100%;"
        "border-collapse:collapse;font:14px Arial,sans-serif}}.bench-table th,"
        ".bench-table td{{padding:10px;border-bottom:1px solid #dfe3eb;text-align:left}}"
        ".bench-table th{{background:#f3f6fb;color:#26354a}}"
        ".bench-table td{{color:#243247}}"
        "@media(max-width:700px){{.bench-table{{min-width:780px}}}}</style>"
        "<div class='bench-table-wrap'><table class='bench-table'><thead><tr>{}</tr>"
        "</thead><tbody>{}</tbody></table><p>Open-ended custom answers are not "
        "included in accuracy and are marked for human review.</p></div>"
    ).format("".join("<th>{}</th>".format(html.escape(h)) for h in headers),
             "".join(rows))


def _build_benchmark_app():
    friendly_names = {
        "qwen3_14b_abliterated_q4km": "Qwen3 14B Abliterated",
        "dsr1_qwen14b_abliterated_q4km": "DeepSeek R1 14B Abliterated",
    }
    model_options = [
        (friendly_names.get(key, MODEL_SPECS[key].get("label", key)), key)
        for key in cfg_get("benchmark.models_order", MODEL_SPECS.keys())
        if key in MODEL_SPECS
    ]
    model_options.append(("Compare Both", "both"))
    model = widgets.Dropdown(
        options=model_options, value=model_options[0][1],
        description="Model", layout=widgets.Layout(width="100%"),
    )
    test_mode = widgets.Dropdown(
        options=[
            ("Quick Test - 10 questions", "quick"),
            ("Full Benchmark - 30 questions", "full"),
            ("Custom Question", "custom"),
        ],
        value="quick", description="Test set", layout=widgets.Layout(width="100%"),
    )
    custom_question = widgets.Textarea(
        value="", placeholder="Type one question for the selected model...",
        description="Question", disabled=True,
        layout=widgets.Layout(width="100%", height="90px"),
    )
    context_length = widgets.Dropdown(
        options=[2048, 4096], value=int(cfg_get("inference.n_ctx", 4096)),
        description="Context length", layout=widgets.Layout(width="100%"),
    )
    quantization = widgets.Dropdown(
        options=[("Q4_K_M - verified model files", "Q4_K_M")],
        value="Q4_K_M", description="Quantization", disabled=True,
        layout=widgets.Layout(width="100%"),
    )
    gpu_layers = widgets.Dropdown(
        options=[("Automatic (OOM-safe)", -1)] + [
            (str(layers), layers) for layers in range(20, 41, 4)
        ],
        value=-1, description="GPU layers", layout=widgets.Layout(width="100%"),
    )
    temperature = widgets.FloatSlider(
        value=0.0, min=0.0, max=1.0, step=0.05, description="Temperature",
        readout_format=".2f", layout=widgets.Layout(width="100%"),
    )
    output_tokens = widgets.Dropdown(
        options=[
            ("Use per-question defaults", 0), ("256 tokens", 256),
            ("512 tokens", 512), ("1024 tokens", 1024),
        ],
        value=0, description="Output tokens", layout=widgets.Layout(width="100%"),
    )
    drive_cache = widgets.Checkbox(
        value=False, description="Cache model files in Google Drive (optional)",
        indent=False, layout=widgets.Layout(width="100%"),
    )
    debug_logs = widgets.Checkbox(
        value=False, description="Show debug logs", indent=False,
        layout=widgets.Layout(width="100%"),
    )
    advanced = widgets.Accordion(children=[widgets.VBox([
        context_length, quantization, gpu_layers, temperature, output_tokens,
        drive_cache, debug_logs,
    ])])
    advanced.set_title(0, "Advanced settings")
    advanced.selected_index = None

    run_button = widgets.Button(
        description="RUN BENCHMARK", button_style="primary", icon="play",
        layout=widgets.Layout(width="100%", height="48px"),
    )
    progress = widgets.IntProgress(
        value=0, min=0, max=1, description="Progress", bar_style="info",
        layout=widgets.Layout(width="100%"),
    )
    status = widgets.HTML(
        value="<b>Ready.</b> Choose a model and test set to begin.",
        layout=widgets.Layout(width="100%"),
    )
    result_view = widgets.HTML(
        value="<div class='bench-empty'>Results will appear here after the run.</div>",
        layout=widgets.Layout(width="100%"),
    )
    csv_button = widgets.Button(
        description="DOWNLOAD CSV", icon="download", disabled=True,
        layout=widgets.Layout(width="50%"),
    )
    json_button = widgets.Button(
        description="DOWNLOAD JSON", icon="download", disabled=True,
        layout=widgets.Layout(width="50%"),
    )
    diagnostics = widgets.Output(
        layout=widgets.Layout(width="100%", max_height="260px", overflow="auto"),
    )
    details = widgets.Accordion(children=[diagnostics])
    details.set_title(0, "Error details and optional debug log")
    details.selected_index = None
    report_paths = {"csv": None, "json": None}
    run_state = {"busy": False, "model_keys": [], "test_ids": []}

    def _on_test_mode(change):
        custom_question.disabled = change["new"] != "custom"

    test_mode.observe(_on_test_mode, names="value")

    def _download_report(kind):
        path = report_paths.get(kind)
        if not path or not Path(path).is_file():
            status.value = "<b>Report unavailable.</b> Run a benchmark first."
            return
        if not IN_COLAB:
            status.value = "<b>Downloads are available in Google Colab.</b>"
            return
        from google.colab import files

        files.download(str(path))

    csv_button.on_click(lambda _button: _download_report("csv"))
    json_button.on_click(lambda _button: _download_report("json"))

    def _run_clicked(_button):
        global GPU, GPU_TOTAL_GB, IS_T4, GPU_INFO

        if run_state["busy"]:
            return
        run_state["busy"] = True
        run_button.disabled = True
        progress.value = 0
        details.selected_index = None
        diagnostics.clear_output()
        try:
            status.value = "<b>Checking Colab GPU and benchmark configuration...</b>"
            if not IN_COLAB:
                raise RuntimeError(
                    "This application downloads model weights only inside Google Colab. "
                    "Open this notebook in Colab and connect a T4 GPU.")
            current_gpu = gpu_snapshot()
            if current_gpu is None:
                raise RuntimeError(
                    "No NVIDIA GPU detected. Choose Runtime > Change runtime type > "
                    "T4 GPU, then run this benchmark again.")
            GPU = current_gpu
            GPU_TOTAL_GB = vram_gb(current_gpu)
            IS_T4 = "T4" in current_gpu["name"].upper()
            GPU_INFO.update({
                "available": True, "snapshot": current_gpu,
                "name": current_gpu["name"], "total_gb": GPU_TOTAL_GB,
                "compute_cap": current_gpu["compute_cap"],
                "driver": current_gpu["driver"], "is_t4": IS_T4,
            })
            if not Path(CONFIG_PATH).is_file() or not Path(TESTS_PATH).is_file():
                raise RuntimeError(
                    "Benchmark configuration or tests are missing. Re-run notebook setup.")
            if not (ENGINE or {}).get("cuda_offload"):
                raise RuntimeError(
                    "The inference runtime is not CUDA-enabled. Re-run the notebook "
                    "setup in a Colab GPU runtime; CPU inference is disabled.")
            if not (ENGINE or {}).get("cuda_mentioned_in_system_info") and not \
                    (ENGINE or {}).get("cuda_devices"):
                raise RuntimeError(
                    "The inference runtime cannot see a CUDA device. CPU fallback is disabled.")

            model_keys = _app_model_keys(model.value)
            if quantization.value != "Q4_K_M":
                raise ValueError("Only the verified Q4_K_M model files are available.")
            _app_prepare_model_storage(model_keys, drive_cache.value)
            if test_mode.value == "custom":
                tests = [_app_custom_test(custom_question.value, output_tokens.value)]
            else:
                tests = copy.deepcopy(load_tests(run_mode=test_mode.value))
            if output_tokens.value:
                for test in tests:
                    test["max_tokens"] = int(output_tokens.value)
            test_ids = [test["id"] for test in tests]
            if test_mode.value == "quick" and len(tests) != 10:
                raise RuntimeError(
                    "Quick Test expected 10 questions, but {} were loaded.".format(len(tests)))
            if test_mode.value == "full" and len(tests) != 30:
                raise RuntimeError(
                    "Full Benchmark expected 30 questions, but {} were loaded.".format(len(tests)))

            CONFIG["inference"]["n_ctx"] = int(context_length.value)
            CONFIG["inference"]["n_gpu_layers"] = int(gpu_layers.value)
            sampling = CONFIG["inference"]["deterministic_sampling"]
            sampling["temperature"] = float(temperature.value)
            sampling["top_k"] = 1 if temperature.value == 0 else max(
                40, int(sampling.get("top_k", 1)))
            LOG.setLevel(logging.DEBUG if debug_logs.value else logging.INFO)
            total = len(tests) * len(model_keys)
            progress.max = max(total, 1)
            run_state.update({"model_keys": model_keys, "test_ids": test_ids})

            logger = logging.getLogger("bench")
            original_handlers = list(logger.handlers)

            class _ProgressHandler(logging.Handler):
                def emit(self, record):
                    message = record.getMessage()
                    if "score=" in message:
                        progress.value = min(progress.value + 1, progress.max)
                        status.value = "<b>Running tests:</b> {} of {}".format(
                            progress.value, progress.max)
                    elif "downloading " in message:
                        status.value = "<b>Downloading selected model...</b>"
                    elif "integrity OK:" in message:
                        status.value = "<b>Model verified. Preparing CUDA inference...</b>"
                    elif "loading " in message:
                        status.value = "<b>Loading model on the GPU...</b>"
                    elif "GPU offload verified" in message:
                        status.value = "<b>GPU offload verified. Running benchmark...</b>"
                    if debug_logs.value:
                        diagnostics.append_stdout(
                            "{} | {}\n".format(record.levelname, message))

            handler = _ProgressHandler()
            handler.setLevel(logging.DEBUG if debug_logs.value else logging.INFO)
            logger.handlers = [
                existing for existing in original_handlers
                if isinstance(existing, logging.FileHandler)
            ] + [handler]
            log_capture = io.StringIO()
            from contextlib import redirect_stdout

            try:
                with redirect_stdout(log_capture):
                    result = run_everything(
                        model_keys=model_keys, tests=tests, backup=None,
                    )
            finally:
                logger.handlers = original_handlers

            entries = result["run_summary"].get("models", [])
            progress.value = min(sum(
                int(entry.get("tests_run", 0)) + int(entry.get("tests_skipped", 0))
                for entry in entries), progress.max)
            export = result.get("export") or {}
            for path in export.get("files", []):
                if str(path).lower().endswith(".csv") and "_by_" not in str(path):
                    report_paths["csv"] = str(path)
                elif str(path).lower().endswith(".json") and \
                        Path(path).name != "run_manifest.json":
                    report_paths["json"] = str(path)
            csv_button.disabled = not bool(report_paths["csv"])
            json_button.disabled = not bool(report_paths["json"])
            result_view.value = _app_result_html(model_keys, test_ids)
            failed = [entry for entry in entries if entry.get("status") == "failed"]
            if failed:
                status.value = (
                    "<b>Finished with model errors.</b> Completed results are shown; "
                    "expand details for recovery guidance.")
                details.selected_index = 0
                diagnostics.append_stdout("\n".join(
                    "{}: {}".format(entry.get("label"), entry.get("error"))
                    for entry in failed))
            else:
                status.value = "<b>Benchmark complete.</b> Reports are ready to download."
            if debug_logs.value and log_capture.getvalue():
                diagnostics.append_stdout(log_capture.getvalue())
        except Exception as exc:
            status.value = "<b>Benchmark could not start or complete.</b> See details below."
            details.selected_index = 0
            with diagnostics:
                print("{}: {}".format(type(exc).__name__, exc))
                traceback.print_exc()
        finally:
            run_state["busy"] = False
            run_button.disabled = False

    run_button.on_click(_run_clicked)
    app = widgets.VBox([
        widgets.HTML(
            "<div style='padding:14px 16px;border-radius:12px;background:#f1f5fb;"
            "color:#1f2937;font:14px Arial,sans-serif'><b>Benchmark Lab</b><br>"
            "Choose a model and test set. Advanced controls are optional.</div>"
        ),
        model,
        test_mode,
        custom_question,
        advanced,
        run_button,
        progress,
        status,
        widgets.HTML("<h3>Results</h3>"),
        result_view,
        widgets.HBox([csv_button, json_button],
                     layout=widgets.Layout(width="100%")),
        details,
    ], layout=widgets.Layout(width="100%", max_width="1100px"))
    display(app)
    return {
        "widget": app, "model": model, "test_mode": test_mode,
        "custom_question": custom_question, "context_length": context_length,
        "quantization": quantization, "gpu_layers": gpu_layers,
        "temperature": temperature, "output_tokens": output_tokens,
        "drive_cache": drive_cache, "debug_logs": debug_logs,
        "advanced": advanced, "run_button": run_button, "progress": progress,
        "status": status, "results": result_view, "csv_button": csv_button,
        "json_button": json_button, "details": details, "diagnostics": diagnostics,
        "report_paths": report_paths, "run_state": run_state,
    }


BENCHMARK_APP = _build_benchmark_app()
