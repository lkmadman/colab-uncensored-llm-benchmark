# =============================================================================
# CELL 06 - Model download with resume and caching
# -----------------------------------------------------------------------------
# Uses huggingface_hub's single-file downloader, which keeps *.incomplete parts
# and continues them, verifies the LFS etag, and returns instantly when the file
# already exists. Models are fetched one at a time, never in parallel, because
# Colab disk and T4 memory are the bottleneck.
# =============================================================================

import inspect
import time

HF_CALL_KWARGS = (
    "repo_id", "filename", "local_dir", "token", "revision", "force_download",
    "resume_download", "cache_dir", "local_files_only", "etag_timeout", "subfolder",
)


def _supported_kwargs(func, wanted):
    """Keep only keyword arguments this huggingface_hub version still accepts."""
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return dict(wanted)
    params = signature.parameters
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_any:
        return dict(wanted)
    return {k: v for k, v in wanted.items() if k in params}


def hf_download_file(repo_id, filename, local_dir, revision=None):
    hub = import_or_none("huggingface_hub")
    if hub is None:
        raise RuntimeError("huggingface_hub is not installed")
    wanted = {
        "repo_id": repo_id,
        "filename": filename,
        "local_dir": str(local_dir),
        "resume_download": True,
        "force_download": False,
        "etag_timeout": 60,
        "revision": revision,
    }
    wanted = {k: v for k, v in wanted.items() if v is not None}
    kwargs = _supported_kwargs(hub.hf_hub_download, wanted)
    return hub.hf_hub_download(**kwargs)


def model_path(model_spec):
    return MODELS_DIR / model_spec["filename"]


def _file_size(path):
    try:
        return path.stat().st_size
    except OSError:
        return 0


def free_disk_gb(path):
    return disk_free_gb(path)


def download_model(model_spec, *, force=False, max_retries=None):
    """Ensure the GGUF file is on local disk. Returns a report dict."""
    if not globals().get("IN_COLAB", False):
        raise RuntimeError(
            "Model downloads are restricted to Google Colab. Connect a Colab GPU "
            "runtime before starting a benchmark.")
    target = model_path(model_spec)
    expected = int(model_spec.get("expected_size_bytes") or 0)
    max_retries = int(max_retries if max_retries is not None
                      else cfg_get("download.max_retries", 4))
    backoff = float(cfg_get("download.retry_backoff_seconds", 15))

    if not force and target.is_file():
        size = _file_size(target)
        if expected and size == expected:
            LOG.info("cached: %s (%.2f GB) - no download", target.name, size / 1024 ** 3)
            return {"status": "cached", "path": str(target), "bytes": size,
                    "downloaded": False}
        LOG.warning("cached file size mismatch for %s (%s vs %s bytes); "
                    "attempting resume", target.name, size, expected)

    if expected:
        needed_gb = (expected * 1.15) / 1024 ** 3
        available = free_disk_gb(MODELS_DIR)
        if available is not None and available < needed_gb:
            raise RuntimeError(
                "Not enough disk in {}: need ~{:.1f} GB, have {:.1f} GB. Delete stale "
                "models or switch to a runtime with more disk.".format(
                    MODELS_DIR, needed_gb, available))

    last_error = None
    for attempt in range(1, max_retries + 1):
        started = time.time()
        try:
            LOG.info("downloading %s from %s (attempt %s/%s)",
                     model_spec["filename"], model_spec["repo_id"], attempt, max_retries)
            path = Path(hf_download_file(model_spec["repo_id"], model_spec["filename"],
                                         MODELS_DIR))
            elapsed = time.time() - started
            size = _file_size(path)
            LOG.info("downloaded %s in %.1fs (%.2f GB)", path.name, elapsed, size / 1024 ** 3)
            return {"status": "downloaded", "path": str(path), "bytes": size,
                    "downloaded": True, "seconds": round(elapsed, 1)}
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - network/auth/disk all retryable here
            last_error = exc
            wait = backoff * attempt
            LOG.warning("download attempt %s failed: %s (retry in %.0fs)",
                        attempt, str(exc)[:300], wait)
            if attempt < max_retries:
                time.sleep(wait)

    raise RuntimeError("Download failed after {} attempts: {}".format(max_retries, last_error))


def model_already_verified(model_spec):
    """True when the file exists and matches a cached integrity result.

    This is the no-unnecessary-work gate: a verified model is never re-downloaded
    and never re-hashed, even across notebook restarts.
    """
    path = model_path(model_spec)
    if not path.is_file():
        return False
    expected_size = int(model_spec.get("expected_size_bytes") or 0)
    try:
        stat = path.stat()
    except OSError:
        return False
    if expected_size and stat.st_size != expected_size:
        return False
    cache = read_json_safe(INTEGRITY_CACHE_PATH, {}) or {}
    entry = cache.get(model_spec["filename"]) or {}
    if not entry:
        return False
    if entry.get("size") != stat.st_size or entry.get("mtime") != int(stat.st_mtime):
        return False
    expected_sha = (model_spec.get("sha256") or "").lower()
    return (not expected_sha) or entry.get("sha256") == expected_sha


def ensure_models_available(model_keys=None, *, verify=True):
    """Download (one at a time) and optionally verify the requested models."""
    keys = list(model_keys or MODEL_SPECS.keys())
    reports = {}
    for key in keys:
        spec = MODEL_SPECS[key]
        report = download_model(spec)
        if verify:
            report["integrity"] = verify_model_file(spec, from_download=report)
            if not report["integrity"]["ok"]:
                LOG.error("integrity check failed for %s: %s", key,
                          report["integrity"]["problems"])
        reports[key] = report
    return reports
