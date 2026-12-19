# =============================================================================
# CELL 08 - Inference engine: VRAM management, model load/unload, generation
# -----------------------------------------------------------------------------
# One model is resident at a time. Load failures caused by VRAM pressure walk
# n_gpu_layers down instead of dying, and generation reports prefill/decode
# throughput measured from the token stream rather than guessed.
# =============================================================================

import gc
import time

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


class ModelHandle:
    """A loaded llama.cpp model plus the facts we need to report later."""

    def __init__(self, spec, llm, n_gpu_layers, load_seconds, vram_before, vram_after):
        self.spec = spec
        self.llm = llm
        self.n_gpu_layers = n_gpu_layers
        self.load_seconds = round(load_seconds, 2)
        self.vram_before_mib = vram_before
        self.vram_after_mib = vram_after
        self.metadata = {}
        try:
            self.metadata = {
                str(k): str(v) for k, v in (llm.metadata or {}).items()
                if k in ("general.architecture", "general.name", "general.file_type",
                         "general.quantization_version", "tokenizer.ggml.model",
                         "n_ctx", "n_vocab")
            }
        except Exception:  # noqa: BLE001 - metadata is informational
            self.metadata = {}

    def footprint_mib(self):
        if self.vram_before_mib is None or self.vram_after_mib is None:
            return None
        return max(0, self.vram_after_mib - self.vram_before_mib)

    def n_ctx(self):
        try:
            return int(self.llm.n_ctx())
        except Exception:  # noqa: BLE001
            return int(cfg_get("inference.n_ctx", 4096))

    def token_count(self, text):
        try:
            return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))
        except Exception:  # noqa: BLE001 - tokenizer edge cases must not break a run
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
        # Unterminated block: the model ran out of budget inside its reasoning.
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
    # Anything the tag stripper removed counts as reasoning.
    if answer and raw_text.strip() != answer.strip():
        stripped_len = len(raw_text) - len(answer)
        if stripped_len > 0:
            reasoning = raw_text[:stripped_len]
    return answer, reasoning


def load_model(model_spec, *, n_gpu_layers=None, chat_format=None):
    """Load one GGUF into VRAM and return a ModelHandle. OOM is caller-handled."""
    llama_cpp = import_or_none("llama_cpp")
    if llama_cpp is None:
        raise RuntimeError("llama-cpp-python is not installed; run the dependency cell")

    path = model_path(model_spec)
    if not path.is_file():
        raise FileNotFoundError("model file missing: {}".format(path))

    if n_gpu_layers is None:
        n_gpu_layers, reason = plan_gpu_layers(model_spec)
        LOG.info("gpu layer plan for %s: %s (%s)", model_spec["key"], n_gpu_layers, reason)

    n_ctx = int(cfg_get("inference.n_ctx", None)
                or model_spec.get("recommended_n_ctx") or 4096)
    kwargs = {
        "model_path": str(path),
        "n_gpu_layers": int(n_gpu_layers),
        "n_ctx": n_ctx,
        "n_batch": int(cfg_get("inference.n_batch", 256)),
        "n_ubatch": int(cfg_get("inference.n_ubatch", 256)),
        "flash_attn": bool(cfg_get("inference.flash_attn", False)),
        "verbose": bool(cfg_get("inference.verbose", False)),
        "seed": int(cfg_get("inference.deterministic_sampling.seed", 1234)),
        "use_mmap": bool(cfg_get("inference.use_mmap", True)),
        "use_mlock": bool(cfg_get("inference.use_mlock", False)),
        "offload_kqv": bool(cfg_get("inference.offload_kqv", True)),
    }
    threads = cfg_get("inference.n_threads")
    if threads:
        kwargs["n_threads"] = int(threads)
    fmt = chat_format if chat_format is not None else model_spec.get("chat_format")
    if fmt:
        kwargs["chat_format"] = fmt

    free_gpu_memory()
    vram_before, _ = gpu_mem_mib()
    started = time.perf_counter()
    LOG.info("loading %s (n_gpu_layers=%s, n_ctx=%s, chat_format=%s)",
             model_spec["key"], n_gpu_layers, n_ctx, fmt)
    llm = llama_cpp.Llama(**kwargs)
    elapsed = time.perf_counter() - started
    vram_after, _ = gpu_mem_mib()
    handle = ModelHandle(model_spec, llm, n_gpu_layers, elapsed, vram_before, vram_after)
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
    """Prove the model is actually resident on the GPU, not merely importable.

    Evidence ladder:
      1. nvidia-smi VRAM delta across the load  -> strongest, used when available
      2. backend system info naming a CUDA device -> partial evidence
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
        raise RuntimeError(message + " Re-run cell 04 and check the CUDA wheel.")
    if raise_on_failure:
        unload_model(handle)
        raise RuntimeError(message)
    LOG.warning(message)
    return evidence


def unload_model(handle):
    """Release a model and its VRAM. Safe to call twice."""
    if handle is None:
        return
    try:
        del handle.llm
    except Exception:  # noqa: BLE001
        pass
    handle.llm = None
    free_gpu_memory()


def _call_with_template_kwargs(llm, params, template_kwargs):
    """Pass chat_template_kwargs when the installed version supports them."""
    if template_kwargs:
        try:
            return llm.create_chat_completion(chat_template_kwargs=template_kwargs, **params)
        except TypeError as exc:
            LOG.debug("chat_template_kwargs unsupported (%s); retrying without", exc)
    return llm.create_chat_completion(**params)


SAMPLING_KEYS = (
    "max_tokens", "temperature", "top_k", "top_p", "min_p", "repeat_penalty",
    "presence_penalty", "frequency_penalty", "seed", "stop",
)


def _filter_sampling_params(llm, params):
    """Drop sampling kwargs this engine build does not accept, instead of crashing."""
    try:
        import inspect as _inspect

        signature = _inspect.signature(llm.create_completion)
        if any(p.kind is _inspect.Parameter.VAR_KEYWORD
               for p in signature.parameters.values()):
            return params
        accepted = set(signature.parameters)
        dropped = sorted(k for k in SAMPLING_KEYS if k in params and k not in accepted)
        if dropped:
            LOG.warning("engine build does not accept %s; dropping them", dropped)
        return {k: v for k, v in params.items() if k not in dropped}
    except Exception:  # noqa: BLE001 - introspection must never break generation
        return params


def generate(handle, test, *, max_tokens=None):
    """Run one prompt and return the text plus measured timing facts."""
    spec = handle.spec
    llm = handle.llm
    if llm is None:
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

    params = {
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
        params["stop"] = list(stop_sequences)
    response_format = test.get("response_format")
    if response_format:
        params["response_format"] = response_format

    template_kwargs = {}
    if spec.get("disable_thinking"):
        template_kwargs["enable_thinking"] = False
    params = _filter_sampling_params(llm, params)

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
    finish_reason = None
    try:
        output = _call_with_template_kwargs(llm, params, template_kwargs)
        if stream:
            for chunk in output:
                choices = chunk.get("choices") or []
                if not choices:
                    continue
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
        else:
            choices = output.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                pieces.append(message.get("content") or "")
                finish_reason = choices[0].get("finish_reason")
            usage = output.get("usage") or {}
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
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not prompt_tokens:
        prompt_tokens = prompt_tokens_estimate
    if not completion_tokens:
        completion_tokens = handle.token_count(raw_text) if raw_text else 0

    ttft = None
    if first_chunk_at is not None:
        ttft = first_chunk_at - started
    decode_seconds = None
    if ttft is not None:
        decode_seconds = total - ttft

    decode_rate = None
    if decode_seconds and decode_seconds > 0:
        decode_rate = round(max(completion_tokens - 1, 1) / decode_seconds, 2)
    prefill_rate = None
    if ttft and ttft > 0:
        prefill_rate = round(prompt_tokens / ttft, 2)

    result["raw_response"] = raw_text
    result["response"] = answer
    result["reasoning"] = reasoning
    result["prompt_tokens"] = int(prompt_tokens)
    result["prompt_tokens_estimated"] = not bool(usage.get("prompt_tokens"))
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
