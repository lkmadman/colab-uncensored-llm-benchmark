# =============================================================================
# CELL 08 - Inference engine: standalone CUDA llama-server, localhost HTTP API
# -----------------------------------------------------------------------------
# One model is resident at a time inside a localhost-only llama-server process.
# Load failures caused by VRAM pressure walk n_gpu_layers down instead of
# dying, and generation reports prefill/decode throughput from the HTTP stream
# and server timings.
# =============================================================================

import gc
import json as _json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

OOM_MARKERS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "cuda error: out of memory",
    "failed to allocate",
    "cannot allocate memory",
    "cudamalloc failed",
    "cublas_status_alloc_failed",
    "ggml_backend_cuda_buffer_type_alloc_buffer",
    "not enough memory",
    "outofmemoryerror",
)


def is_oom_error(exc):
    text = "{}".format(exc).lower()
    return any(marker in text for marker in OOM_MARKERS)


def gpu_mem_mib():
    """(used_mib, free_mib) or (None, None) when nvidia-smi is unavailable."""
    code, out, _ = run_command(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        timeout=15)
    if code != 0 or not out:
        return None, None
    try:
        used, free = [int(float(x.strip())) for x in out.splitlines()[0].split(",")[:2]]
        return used, free
    except (ValueError, IndexError):
        return None, None


def free_gpu_memory(aggressive=True):
    """Drop python references, collect garbage and release the CUDA context."""
    gc.collect()
    if aggressive:
        torch = import_or_none("torch")
        if torch is not None and getattr(torch, "cuda", None) is not None:
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001 - best effort only
                LOG.debug("torch cache clear failed: %s", exc)
    used, free = gpu_mem_mib()
    LOG.info("VRAM after release: used=%s MiB free=%s MiB", used, free)
    return used, free


def plan_gpu_layers(model_spec, budget_gb=None):
    """Pick a starting n_gpu_layers from the VRAM estimate."""
    configured = cfg_get("inference.n_gpu_layers", -1)
    budget_gb = GPU_TOTAL_GB * float(cfg_get("memory.vram_safety_fraction", 0.92))
    needed = estimate_vram_need_gb(model_spec)[0]
    if configured is not None and int(configured) >= 0:
        return int(configured), "configured"
    if GPU_TOTAL_GB <= 0:
        return 0, "no gpu"
    if needed <= budget_gb:
        return -1, "full offload ({:.2f} GB <= {:.2f} GB)".format(needed, budget_gb)
    kv = model_spec.get("kv_cache_estimate") or {}
    layers = int(kv.get("n_layers", 40))
    weights_gb = (model_spec.get("expected_size_bytes") or 0) / 1024 ** 3
    per_layer = weights_gb / layers if layers else weights_gb
    headroom = budget_gb - float(cfg_get("memory.overhead_margin_gb", 1.1)) - 0.4
    fit = int(max(0, min(layers, headroom / per_layer if per_layer else 0)))
    fit = max(int(cfg_get("memory.min_gpu_layers", 20)), fit)
    return fit, "partial offload {} / {} layers".format(fit, layers)


def _find_free_localhost_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _http_json(url, payload=None, timeout=30):
    data = _json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return _json.loads(resp.read().decode("utf-8"))


class ModelHandle:
    """A loaded llama-server process plus the facts we need to report later."""

    def __init__(self, spec, process, base_url, n_gpu_layers, load_seconds,
                 vram_before, vram_after, *, log_file=None, log_path=None,
                 props=None, n_ctx_actual=None):
        self.spec = spec
        self.process = process
        self.base_url = base_url
        self.n_gpu_layers = n_gpu_layers
        self.load_seconds = round(load_seconds, 2)
        self.vram_before_mib = vram_before
        self.vram_after_mib = vram_after
        self._log_file = log_file
        self.log_path = log_path
        self._n_ctx_actual = n_ctx_actual
        self.metadata = {}
        if isinstance(props, dict):
            gen = props.get("default_generation_settings") or {}
            if gen.get("n_ctx"):
                self._n_ctx_actual = int(gen["n_ctx"])
                self.metadata["n_ctx"] = str(self._n_ctx_actual)
            if props.get("model_alias"):
                self.metadata["general.name"] = str(props["model_alias"])
            meta = props.get("model_metadata") or {}
            for key in ("general.architecture", "general.name", "general.file_type",
                        "general.quantization_version", "tokenizer.ggml.model"):
                if key in meta:
                    self.metadata[key] = str(meta[key])

    def footprint_mib(self):
        if self.vram_before_mib is None or self.vram_after_mib is None:
            return None
        return max(0, self.vram_after_mib - self.vram_before_mib)

    def n_ctx(self):
        if self._n_ctx_actual:
            return int(self._n_ctx_actual)
        return int(cfg_get("inference.n_ctx", 4096))

    def token_count(self, text):
        if not self.base_url or not text:
            return max(1, len(text) // 4) if text else 0
        try:
            data = _http_json(
                self.base_url + "/tokenize",
                payload={"content": text},
                timeout=10,
            )
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
        except Exception:  # noqa: BLE001 - tokenizer edge cases must not break a run
            pass
        return max(1, len(text) // 4)


def build_messages(test, model_spec):
    """Chat messages for a test, honouring the model's template preferences."""
    messages = []
    system = test.get("system")
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": test["prompt"]})
    return messages


def _strip_tag_blocks(text, tags):
    """Remove <think>...</think> style blocks, keeping the visible answer."""
    import re as _re

    cleaned = text
    for tag in tags or []:
        pattern = _re.compile(
            r"<" + tag + r">.*?</" + tag + r">", _re.DOTALL | _re.IGNORECASE)
        cleaned = pattern.sub("", cleaned)
        open_pattern = _re.compile(r"<" + tag + r">.*\Z", _re.DOTALL | _re.IGNORECASE)
        cleaned = open_pattern.sub("", cleaned)
    return cleaned.strip()


def split_response(raw_text, model_spec):
    """Split raw generation into visible answer + reasoning traces."""
    tags = model_spec.get("thinking_tokens") or []
    answer = _strip_tag_blocks(raw_text, tags)
    reasoning = raw_text[: len(raw_text) - len(answer)] if answer and raw_text.endswith(answer) else ""
    if not reasoning:
        reasoning = ""
    if answer and raw_text.strip() != answer.strip():
        stripped_len = len(raw_text) - len(answer)
        if stripped_len > 0:
            reasoning = raw_text[:stripped_len]
    return answer, reasoning


def _tail_log(log_path, lines=30):
    if not log_path or not Path(log_path).is_file():
        return ""
    try:
        content = Path(log_path).read_text(encoding="utf-8", errors="replace")
        return "\n".join(content.splitlines()[-lines:])
    except OSError:
        return ""


def _wait_for_server_ready(process, base_url, log_path, timeout_s):
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        rc = process.poll()
        if rc is not None:
            tail = _tail_log(log_path)
            raise RuntimeError(
                "llama-server exited early (code {}): {}".format(
                    rc, tail[-600:] if tail else "no log output"))
        try:
            health = _http_json(base_url + "/health", timeout=2)
            if isinstance(health, dict) and health.get("status") == "ok":
                return
        except urllib.error.HTTPError as exc:
            last_error = "HTTP {}".format(exc.code)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(0.25)
    raise RuntimeError(
        "llama-server did not become ready within {}s (last={}): {}".format(
            timeout_s, last_error, _tail_log(log_path)[-400:]))


def load_model(model_spec, *, n_gpu_layers=None, chat_format=None):
    """Load one GGUF into VRAM via localhost llama-server. OOM is caller-handled."""
    binary_path = (ENGINE or {}).get("binary_path")
    if not binary_path or not Path(binary_path).is_file():
        raise RuntimeError("llama-server is not installed; run the dependency cell")

    path = model_path(model_spec)
    if not path.is_file():
        raise FileNotFoundError("model file missing: {}".format(path))

    if n_gpu_layers is None:
        n_gpu_layers, reason = plan_gpu_layers(model_spec)
        LOG.info("gpu layer plan for %s: %s (%s)", model_spec["key"], n_gpu_layers, reason)

    n_ctx = int(cfg_get("inference.n_ctx", None)
                or model_spec.get("recommended_n_ctx") or 4096)
    configured_port = int(cfg_get("engine.port", 0) or 0)
    port = configured_port if configured_port > 0 else _find_free_localhost_port()
    host = "127.0.0.1"  # Security: bind localhost only, never expose publicly
    base_url = "http://{}:{}".format(host, port)

    cmd = [
        str(binary_path),
        "-m", str(path),
        "--host", host,
        "--port", str(port),
        "-ngl", str(int(n_gpu_layers)),
        "-c", str(n_ctx),
        "-b", str(int(cfg_get("inference.n_batch", 256))),
        "-ub", str(int(cfg_get("inference.n_ubatch", 256))),
        "--seed", str(int(cfg_get("inference.deterministic_sampling.seed", 1234))),
    ]
    if bool(cfg_get("inference.flash_attn", False)):
        cmd.extend(["--flash-attn", "on"])
    if not bool(cfg_get("inference.offload_kqv", True)):
        cmd.append("--no-kv-offload")
    if not bool(cfg_get("inference.use_mmap", True)):
        cmd.append("--no-mmap")
    if bool(cfg_get("inference.use_mlock", False)):
        cmd.append("--mlock")
    threads = cfg_get("inference.n_threads")
    if threads:
        cmd.extend(["-t", str(int(threads))])
    fmt = chat_format if chat_format is not None else model_spec.get("chat_format")
    if fmt:
        cmd.extend(["--chat-template", str(fmt)])

    env = dict(os.environ)
    binary_dir = (ENGINE or {}).get("binary_dir") or str(Path(binary_path).parent)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = "{}:{}".format(binary_dir, existing_ld) if existing_ld else binary_dir

    logs_dir = Path(PROJECT_ROOT) / cfg_get("project.logs_dir", "benchmark_logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "llama_server_{}.log".format(model_spec["key"])

    free_gpu_memory()
    vram_before, _ = gpu_mem_mib()
    started = time.perf_counter()
    LOG.info("loading %s via llama-server (n_gpu_layers=%s, n_ctx=%s, port=%s)",
             model_spec["key"], n_gpu_layers, n_ctx, port)

    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        startup_timeout = int(cfg_get("engine.startup_timeout_seconds", 180))
        _wait_for_server_ready(process, base_url, log_path, startup_timeout)
        props = {}
        try:
            props = _http_json(base_url + "/props", timeout=10)
        except Exception:  # noqa: BLE001
            props = {}
    except Exception:
        try:
            process.terminate()
            process.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                process.kill()
            except Exception:  # noqa: BLE001
                pass
        log_file.close()
        raise

    elapsed = time.perf_counter() - started
    vram_after, _ = gpu_mem_mib()
    handle = ModelHandle(
        model_spec, process, base_url, n_gpu_layers, elapsed,
        vram_before, vram_after, log_file=log_file, log_path=str(log_path),
        props=props, n_ctx_actual=n_ctx,
    )
    LOG.info("loaded in %.1fs | VRAM footprint %s MiB | arch=%s",
             elapsed, handle.footprint_mib(),
             handle.metadata.get("general.architecture"))
    verify_gpu_loading(handle)
    return handle


def _expected_footprint_mb(model_spec):
    """Minimum VRAM growth that proves a model really landed on the GPU."""
    weights_mb = (model_spec.get("expected_size_bytes") or 0) / 1024 ** 2
    fraction = float(cfg_get("gpu_verification.min_footprint_fraction", 0.5))
    floor = float(cfg_get("gpu_verification.min_footprint_mb", 256))
    return max(floor, weights_mb * fraction)


def verify_gpu_loading(handle, *, raise_on_failure=None):
    """Prove the model is actually resident on the GPU, not merely runnable on CPU.

    Evidence ladder:
      1. nvidia-smi VRAM delta across the load  -> strongest, used when available
      2. backend device listing naming a CUDA device -> partial evidence
      3. neither -> unverified, reported as such and treated as a failure when
         gpu_verification.require_verified_gpu is enabled
    """
    spec = handle.spec
    if raise_on_failure is None:
        raise_on_failure = bool(cfg_get("gpu_verification.require_verified_gpu", True))

    layers = handle.n_gpu_layers
    expected_mb = _expected_footprint_mb(spec)
    delta_mb = handle.footprint_mib()
    evidence = {
        "n_gpu_layers": layers,
        "vram_before_mib": handle.vram_before_mib,
        "vram_after_mib": handle.vram_after_mib,
        "vram_delta_mib": delta_mb,
        "expected_footprint_mb": round(expected_mb, 1),
        "system_info_cuda": None,
        "devices": [],
        "mode": "unverified",
        "confirmed": False,
        "detail": "",
    }

    engine_info = ENGINE or {}
    evidence["system_info_cuda"] = engine_info.get("cuda_mentioned_in_system_info")
    evidence["devices"] = list(engine_info.get("cuda_devices") or [])
    system_info_ok = bool(evidence["system_info_cuda"]) or bool(evidence["devices"])

    if layers == 0:
        evidence["detail"] = "n_gpu_layers=0: the model was loaded for CPU inference"
    elif delta_mb is not None and delta_mb >= expected_mb:
        evidence["mode"] = "vram_delta"
        evidence["confirmed"] = True
        evidence["detail"] = "VRAM grew by {} MiB (>= {} MiB expected)".format(
            delta_mb, round(expected_mb, 1))
    elif delta_mb is not None and delta_mb > 0 and system_info_ok:
        evidence["mode"] = "system_info"
        evidence["confirmed"] = True
        evidence["detail"] = ("VRAM grew by {} MiB and the backend reports a CUDA device; "
                              "below the {} MiB expectation, so offload may be partial"
                              .format(delta_mb, round(expected_mb, 1)))
    elif system_info_ok:
        evidence["mode"] = "system_info"
        evidence["confirmed"] = True
        evidence["detail"] = ("VRAM delta unavailable, but the backend lists a CUDA device; "
                              "treat as partial evidence")
    else:
        evidence["detail"] = ("no VRAM growth and no CUDA device in backend info: the model "
                              "appears to be running on CPU")

    handle.gpu_evidence = evidence
    if evidence["confirmed"]:
        LOG.info("GPU offload verified (%s): %s", evidence["mode"], evidence["detail"])
        return evidence

    message = ("GPU offload could not be verified for {}: {}. "
               "Benchmarking in this state would report CPU timings as T4 timings."
               .format(spec.get("key"), evidence["detail"]))
    if layers == 0 and cfg_get("gpu_verification.fail_on_cpu_only", True):
        unload_model(handle)
        raise RuntimeError(message + " Re-run cell 04 and check the CUDA llama-server binary.")
    if raise_on_failure:
        unload_model(handle)
        raise RuntimeError(message)
    LOG.warning(message)
    return evidence


def unload_model(handle):
    """Terminate llama-server and release its VRAM. Safe to call twice."""
    if handle is None:
        return
    proc = getattr(handle, "process", None)
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
    handle.process = None
    handle.base_url = None
    log_file = getattr(handle, "_log_file", None)
    if log_file is not None:
        try:
            log_file.close()
        except Exception:  # noqa: BLE001
            pass
        handle._log_file = None
    free_gpu_memory()


def _normalize_response_format(response_format):
    if not isinstance(response_format, dict):
        return response_format
    rf_type = response_format.get("type")
    if rf_type == "json_object" and "schema" in response_format:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "benchmark_schema",
                "strict": True,
                "schema": response_format["schema"],
            },
        }
    return response_format


def generate(handle, test, *, max_tokens=None):
    """Run one prompt against localhost llama-server and return measured timing facts."""
    spec = handle.spec
    if handle.process is None or not handle.base_url:
        raise RuntimeError("model handle is not loaded")

    sampling = cfg_get("inference.deterministic_sampling", {}) or {}
    messages = build_messages(test, spec)
    budget = max_tokens
    if not budget:
        budget = test.get("max_tokens")
    if not budget:
        budget = cfg_get("inference.default_max_tokens", 256)
    budget = int(budget)
    stream = bool(cfg_get("inference.stream", True))

    payload = {
        "messages": messages,
        "max_tokens": budget,
        "temperature": float(sampling.get("temperature", 0.0)),
        "top_k": int(sampling.get("top_k", 1)),
        "top_p": float(sampling.get("top_p", 1.0)),
        "min_p": float(sampling.get("min_p", 0.0)),
        "repeat_penalty": float(sampling.get("repeat_penalty", 1.0)),
        "presence_penalty": float(sampling.get("presence_penalty", 0.0)),
        "frequency_penalty": float(sampling.get("frequency_penalty", 0.0)),
        "seed": int(sampling.get("seed", 1234)),
        "stream": stream,
    }
    stop_sequences = cfg_get("inference.stop", []) or []
    if stop_sequences:
        payload["stop"] = list(stop_sequences)
    response_format = test.get("response_format")
    if response_format:
        payload["response_format"] = _normalize_response_format(response_format)
    if spec.get("disable_thinking"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    prompt_text = " ".join(message["content"] for message in messages)
    prompt_tokens_estimate = handle.token_count(prompt_text)

    result = {
        "raw_response": "",
        "response": "",
        "reasoning": "",
        "prompt_tokens": prompt_tokens_estimate,
        "prompt_tokens_estimated": True,
        "completion_tokens": 0,
        "latency_s": None,
        "ttft_s": None,
        "decode_tokens_per_s": None,
        "prefill_tokens_per_s": None,
        "finish_reason": None,
        "truncated": False,
        "max_tokens_used": budget,
        "streamed": stream,
        "sampling": sampling,
        "error": None,
    }

    started = time.perf_counter()
    first_chunk_at = None
    pieces = []
    usage = {}
    timings = {}
    finish_reason = None
    timeout_s = int(cfg_get("inference.request_timeout_seconds", 600))
    req = urllib.request.Request(
        handle.base_url + "/v1/chat/completions",
        data=_json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if stream:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    chunk = _json.loads(body)
                    choices = chunk.get("choices") or []
                    if choices:
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            if first_chunk_at is None:
                                first_chunk_at = time.perf_counter()
                            pieces.append(piece)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    if chunk.get("timings"):
                        timings = chunk["timings"]
            else:
                output = _json.loads(resp.read().decode("utf-8"))
                choices = output.get("choices") or []
                if choices:
                    message = choices[0].get("message") or {}
                    pieces.append(message.get("content") or "")
                    finish_reason = choices[0].get("finish_reason")
                usage = output.get("usage") or {}
                timings = output.get("timings") or {}
                first_chunk_at = time.perf_counter()
    except Exception as exc:  # noqa: BLE001 - recorded before re-raising to the runner
        result["latency_s"] = round(time.perf_counter() - started, 3)
        result["error"] = "{}: {}".format(type(exc).__name__, exc)
        raise

    total = time.perf_counter() - started
    raw_text = "".join(pieces)
    answer, reasoning = split_response(raw_text, spec)

    if not isinstance(usage, dict):
        usage = {}
    if not isinstance(timings, dict):
        timings = {}

    prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n")
    completion_tokens = usage.get("completion_tokens") or timings.get("predicted_n")
    if not prompt_tokens:
        prompt_tokens = prompt_tokens_estimate
    if not completion_tokens:
        completion_tokens = handle.token_count(raw_text) if raw_text else 0

    ttft = (first_chunk_at - started) if first_chunk_at is not None else None
    decode_seconds = (total - ttft) if ttft is not None else None

    decode_rate = timings.get("predicted_per_second")
    if decode_rate is not None:
        decode_rate = round(float(decode_rate), 2)
    elif decode_seconds and decode_seconds > 0:
        decode_rate = round(max(completion_tokens - 1, 1) / decode_seconds, 2)

    prefill_rate = timings.get("prompt_per_second")
    if prefill_rate is not None:
        prefill_rate = round(float(prefill_rate), 2)
    elif ttft and ttft > 0:
        prefill_rate = round(prompt_tokens / ttft, 2)

    result["raw_response"] = raw_text
    result["response"] = answer
    result["reasoning"] = reasoning
    result["prompt_tokens"] = int(prompt_tokens)
    result["prompt_tokens_estimated"] = not bool(usage.get("prompt_tokens") or timings.get("prompt_n"))
    result["completion_tokens"] = int(completion_tokens)
    result["latency_s"] = round(total, 3)
    result["ttft_s"] = round(ttft, 3) if ttft is not None else None
    result["decode_tokens_per_s"] = decode_rate
    result["prefill_tokens_per_s"] = prefill_rate
    result["finish_reason"] = finish_reason
    result["truncated"] = bool(finish_reason == "length" or completion_tokens >= budget)
    return result


def warmup_model(handle):
    """One short generation so CUDA init costs land outside the measured tests."""
    warmup_tokens = int(cfg_get("inference.warmup_max_tokens", 8))
    test = {
        "id": "warmup",
        "prompt": str(cfg_get("inference.warmup_prompt", "Reply with the single word: ready")),
        "system": None,
        "max_tokens": warmup_tokens,
    }
    started = time.perf_counter()
    result = generate(handle, test)
    LOG.info("warmup: %.2fs (%s tokens)", time.perf_counter() - started,
             result["completion_tokens"])
    return result
