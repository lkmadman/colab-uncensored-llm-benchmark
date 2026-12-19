# =============================================================================
# CELL 03 - GPU and VRAM verification
# -----------------------------------------------------------------------------
# Reads the real device through nvidia-smi, confirms the T4 target, and checks
# whether each configured model can be fully offloaded. Nothing is downloaded.
# =============================================================================

NVIDIA_SMI = (
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version,compute_cap",
    "--format=csv,noheader,nounits",
)


def gpu_snapshot():
    """Return a dict describing GPU 0, or None when no NVIDIA driver is present."""
    code, out, err = run_command(list(NVIDIA_SMI), timeout=20)
    if code != 0 or not out:
        return None
    first = out.splitlines()[0]
    fields = [part.strip() for part in first.split(",")]
    if len(fields) < 7:
        return None
    return {
        "index": int(fields[0]),
        "name": fields[1],
        "total_mib": int(float(fields[2])),
        "used_mib": int(float(fields[3])),
        "free_mib": int(float(fields[4])),
        "driver": fields[5],
        "compute_cap": fields[6],
    }


def vram_gb(snapshot):
    return round(snapshot["total_mib"] / 1024.0, 2)


GPU = gpu_snapshot()
GPU_INFO = {"available": GPU is not None, "snapshot": GPU}

if GPU is None:
    LOG.error("No NVIDIA GPU detected. On Colab choose: Runtime > Change runtime type > T4 GPU.")
    GPU_TOTAL_GB = 0.0
    IS_T4 = False
else:
    GPU_TOTAL_GB = vram_gb(GPU)
    IS_T4 = "T4" in GPU["name"].upper()
    GPU_INFO.update(
        {
            "name": GPU["name"],
            "total_gb": GPU_TOTAL_GB,
            "compute_cap": GPU["compute_cap"],
            "driver": GPU["driver"],
            "is_t4": IS_T4,
        }
    )
    LOG.info("GPU: %s | %.2f GB total | %.2f GB free | driver %s | sm_%s",
             GPU["name"], GPU_TOTAL_GB, GPU["free_mib"] / 1024.0,
             GPU["driver"], GPU["compute_cap"].replace(".", ""))
    if not IS_T4:
        LOG.warning("Target hardware is a Tesla T4. Results stay valid but are not "
                    "directly comparable to T4 numbers.")
    if GPU_TOTAL_GB < cfg_get("memory.usable_vram_gb", 15.0) * 0.9:
        LOG.warning("Detected VRAM (%.2f GB) is below the 15 GB target; a 14B Q4_K_M "
                    "model may need partial CPU offload.", GPU_TOTAL_GB)


# --------------------------------------------------------------------------- #
# VRAM feasibility planning (used again by the inference cell)
# --------------------------------------------------------------------------- #
def estimate_vram_need_gb(model_spec, n_ctx=None):
    """Estimate VRAM for a full offload: weights + KV cache + compute overhead."""
    n_ctx = int(n_ctx or cfg_get("inference.n_ctx", 4096))
    size_bytes = model_spec.get("expected_size_bytes") or 0
    weights_gb = size_bytes / 1024 ** 3

    kv = model_spec.get("kv_cache_estimate") or {}
    layers = int(kv.get("n_layers", 40))
    kv_heads = int(kv.get("n_kv_heads", 8))
    head_dim = int(kv.get("head_dim", 128))
    # 2 tensors (K and V) * kv_heads * head_dim * 2 bytes (f16) per token per layer
    kv_gb = (2 * layers * kv_heads * head_dim * 2 * n_ctx) / 1024 ** 3
    overhead_gb = float(cfg_get("memory.overhead_margin_gb", 1.1))
    return round(weights_gb + kv_gb + overhead_gb, 2), {
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "overhead_gb": overhead_gb,
    }


VRAM_PLAN = {}
for _key, _spec in MODEL_SPECS.items():
    _need, _breakdown = estimate_vram_need_gb(_spec)
    _budget = GPU_TOTAL_GB * float(cfg_get("memory.vram_safety_fraction", 0.92))
    _fits = GPU_TOTAL_GB > 0 and _need <= _budget
    VRAM_PLAN[_key] = {
        "needed_gb": _need,
        "budget_gb": round(_budget, 2),
        "full_offload": bool(_fits),
        **_breakdown,
    }
    LOG.info("VRAM plan %-32s need=%5.2fGB budget=%5.2fGB full_offload=%s",
             _key, _need, _budget, _fits)

if GPU is not None and not any(p["full_offload"] for p in VRAM_PLAN.values()):
    LOG.warning("No configured model fits fully in VRAM; the loader will reduce "
                "n_gpu_layers automatically and throughput will drop.")
